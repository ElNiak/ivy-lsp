"""A live re-index drops the records its file's direct includers hold.

The compile results of the file and of its direct includers go before the
parse. The direct includers' file cache entries go after it, and not when the
file is read unchanged: unless an earlier pass is still owed, the language
server skips the includer pass of such a file, and that pass is what writes
them again.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from types import SimpleNamespace

import pytest

from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer

pytestmark = pytest.mark.unit


class _FallbackParser:
    """A parser whose every parse fails, so symbols come from the lexer scan.

    ``during`` holds what to run while a file is being parsed, once per file.
    """

    def __init__(self) -> None:
        self.busy: set[str] = set()
        self.during: dict[str, Callable[[], object]] = {}

    def parse(self, _source: str, filepath: str) -> SimpleNamespace:
        if filepath in self.busy:
            raise TimeoutError("busy")
        self.during.pop(filepath, lambda: None)()
        return SimpleNamespace(success=False, ast=None, errors=[])


class _RecordingManager(CompilerManager):
    """The real manager, keeping the name of each file it is told to drop."""

    def __init__(self) -> None:
        super().__init__(register_jobs=False)
        self.dropped: list[str] = []

    def invalidate(self, filepath: str) -> None:
        self.dropped.append(filepath)
        super().invalidate(filepath)


@pytest.fixture
def workspace(tmp_path):
    """Index ``a``, ``b`` including ``a``, ``c`` including ``b``, and ``other``.

    Every file has been re-indexed once, so each has a cached parse and its
    content is what the index last read.
    """
    root = os.path.realpath(tmp_path)
    texts = {
        "a": "type a_t\n",
        "b": "include a\ntype b_t\n",
        "c": "include b\ntype c_t\n",
        "other": "type other_t\n",
    }
    paths = {name: os.path.join(root, f"{name}.ivy") for name in texts}
    for name, text in texts.items():
        with open(paths[name], "w") as handle:
            handle.write("#lang ivy1.7\n" + text)
    parser = _FallbackParser()
    indexer = WorkspaceIndexer(root, parser, IncludeResolver(root))
    for path in paths.values():
        _own_step(indexer, path)
    for path in paths.values():
        indexer.reindex_includers(path, indexer.next_reindex_generation(path))
    return SimpleNamespace(indexer=indexer, parser=parser, **paths)


def _own_step(indexer: WorkspaceIndexer, path: str):
    return indexer.reindex_own_file(path, indexer.next_reindex_generation(path))


def _edit(path: str) -> None:
    with open(path, "a") as handle:
        handle.write("type added_t\n")


def _cached(ws: SimpleNamespace) -> dict[str, bool]:
    return {
        name: ws.indexer.get_cached_file(getattr(ws, name)) is not None
        for name in ("a", "b", "c", "other")
    }


def test_a_changed_file_takes_its_direct_includers_out_of_the_file_cache(workspace):
    """The file keeps its new entry, and an indirect includer keeps its own."""
    assert all(_cached(workspace).values())
    _edit(workspace.a)

    _own_step(workspace.indexer, workspace.a)

    assert _cached(workspace) == {"a": True, "b": False, "c": True, "other": True}
    assert workspace.indexer.lookup_symbol("b_t"), "its rows stay"


def test_the_includer_pass_puts_the_entries_back(workspace):
    """The window closes when the includer pass has written the file."""
    _edit(workspace.a)
    generation = workspace.indexer.next_reindex_generation(workspace.a)
    workspace.indexer.reindex_own_file(workspace.a, generation)
    assert not _cached(workspace)["b"]

    workspace.indexer.reindex_includers(workspace.a, generation)

    assert all(_cached(workspace).values())


def test_a_file_read_unchanged_leaves_its_includers_cached(workspace):
    """The server skips an unchanged file's includer pass, so nothing may go."""
    assert _own_step(workspace.indexer, workspace.a).unchanged

    assert all(_cached(workspace).values())


def test_a_superseded_step_drops_no_cache_entry(workspace):
    """A step overtaken before it starts leaves every entry in place."""
    older = workspace.indexer.next_reindex_generation(workspace.a)
    workspace.indexer.next_reindex_generation(workspace.a)
    _edit(workspace.a)

    assert workspace.indexer.reindex_own_file(workspace.a, older).superseded

    assert _cached(workspace)["b"]


def test_a_step_superseded_during_its_parse_drops_no_cache_entry(workspace):
    """The step asks again after the parse, before it drops anything."""
    indexer = workspace.indexer
    _edit(workspace.a)
    workspace.parser.during[workspace.a] = lambda: indexer.next_reindex_generation(
        workspace.a
    )

    assert _own_step(indexer, workspace.a).superseded

    assert _cached(workspace)["b"]


def test_a_step_whose_file_another_pass_read_later_drops_the_includers(workspace):
    """The later read's content is not compared, so it may be a change."""
    indexer = workspace.indexer
    generation = indexer.next_reindex_generation(workspace.a)
    workspace.parser.during[workspace.b] = lambda: indexer.reindex_includers(
        workspace.a, generation
    )

    result = _own_step(indexer, workspace.b)

    assert result.written == () and not result.unchanged
    assert _cached(workspace) == {"a": True, "b": True, "c": False, "other": True}


def test_a_step_that_loses_the_parser_lock_drops_no_cache_entry(workspace):
    """The entries go after the parse, so a parse that never ran costs none."""
    _edit(workspace.a)
    workspace.parser.busy.add(workspace.a)

    with pytest.raises(TimeoutError):
        _own_step(workspace.indexer, workspace.a)

    assert _cached(workspace)["b"]


def test_a_reindex_drops_the_compiles_of_the_file_and_its_direct_includers(workspace):
    """An indirect includer keeps its compile record."""
    manager = _RecordingManager()
    by_the_parse: list[str] = []
    workspace.parser.during[workspace.a] = lambda: by_the_parse.extend(manager.dropped)
    try:
        workspace.indexer.set_analysis_pipeline(
            SimpleNamespace(_compiler_manager=manager)
        )
        _own_step(workspace.indexer, workspace.a)
    finally:
        manager.shutdown()

    assert manager.dropped == [workspace.a, workspace.b]
    assert by_the_parse == manager.dropped, "they go before the parse"


def test_a_changed_file_clears_the_scoped_requirements_read_through_it(
    workspace, monkeypatch
):
    """The requirement graph is told of the change, not of an unchanged read."""
    graph = workspace.indexer.requirement_graph
    told: list[str] = []
    monkeypatch.setattr(graph, "invalidate_file", told.append)

    _own_step(workspace.indexer, workspace.a)
    assert told == []
    _edit(workspace.a)
    _own_step(workspace.indexer, workspace.a)

    assert told == [workspace.a]
