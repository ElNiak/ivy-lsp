"""A scope recompute leaves exactly the test scopes it produced.

A Language Server's incremental paths (a save's live re-index, a file gone from
disk, a file arriving) must leave the test scopes, the file-to-tests map and the
include graph as a fresh index over the same files would. A deleted test, a
demoted test or harness, and a file the test's includes no longer reach in the
include graph all drop; a live re-index replaces the file's include edges with
the ones its text now names. Recomputes run one at a time, a reader never misses
a scope that exists before and after a swap, and a walk of the include graph
never meets a set half rewritten.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterator, List, Tuple

import pytest

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.core.indexer import scope_manager
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.parsing.symbols import IncludeGraph
from ivy_lsp.core.parsing.tiered_extractor import tier1_available
from ivy_lsp.core.workspace.detection import WorkspaceLayer
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.offline_index_loader import populate_from_offline_index
from ivy_lsp.mcp.model_builder import merge_stored_requirement_graphs
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.two_protocols import (
    STDLIB,
    TWO_PROTOCOL_FILES,
    build_indexes,
    loaded_context,
    server_resolver,
    use_stdlib,
    write_ivy_files,
)

pytestmark = pytest.mark.unit

WAIT = 10.0
# How long the second recompute is given to finish while the first is paused.
GRACE = 2.0

_TYPES = """type proto_t
action ping(x:proto_t)
before ping {
    require x = x; # [rfc9000:4.1]
}
"""
_OTHER = "type proto_other_t\n"
_HARNESS = "action proto_check\nexport proto_check\n"
_TEST = (
    "include proto_types\ninclude proto_other\naction proto_send\nexport proto_send\n"
)
_TEST_NO_EXPORT = "include proto_types\ninclude proto_other\naction proto_send\n"
_TEST_NO_OTHER = "include proto_types\naction proto_send\nexport proto_send\n"
_TEST_TWO_EXPORTS = _TEST + "action proto_recv\nexport proto_recv\n"


@pytest.fixture(autouse=True)
def _fresh_config() -> Iterator[None]:
    reset_config()
    yield
    reset_config()


def _write(path: Path, body: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#lang ivy1.7\n\n" + body)
    return str(path)


class _Workspace:
    """One layer: a test including two stack files, and a harness beside them.

    The resolver is staged and layered, so ``include`` names resolve as a
    server resolves them. Each change is followed as the server follows it.
    """

    def __init__(self, root: Path) -> None:
        self.ws = root / "ws"
        layer = self.ws / "protocol-testing" / "proto"
        self.types = _write(layer / "proto_stack" / "proto_types.ivy", _TYPES)
        self.other = _write(layer / "proto_stack" / "proto_other.ivy", _OTHER)
        self.harness = _write(layer / "proto_stack" / "proto_harness.ivy", _HARNESS)
        self.test = _write(layer / "proto_tests" / "proto_test.ivy", _TEST)
        self.std = root / "std"
        self.std.mkdir()
        (self.std / "collections.ivy").write_text("#lang ivy1.7\n")
        self._resolvers: List[IncludeResolver] = []
        self.resolver = self._resolver()
        self.indexer = self._indexed(self.resolver)

    @property
    def files(self) -> Tuple[str, ...]:
        return (self.types, self.other, self.harness, self.test)

    def _resolver(self) -> IncludeResolver:
        resolver = IncludeResolver(
            str(self.ws),
            ivy_include_path=str(self.std),
            workspace_layers=[
                WorkspaceLayer(
                    id="proto", include_paths=["protocol-testing/proto"], priority=1
                )
            ],
        )
        resolver.create_staging_directory()
        resolver.build_layered_staging()
        self._resolvers.append(resolver)
        return resolver

    def _indexed(self, resolver: IncludeResolver) -> WorkspaceIndexer:
        indexer = WorkspaceIndexer(str(self.ws), FallbackOnlyParser(), resolver)
        indexer.index_workspace()
        return indexer

    def fresh(self) -> WorkspaceIndexer:
        """A fresh index over the files on disk now: the oracle."""
        return self._indexed(self._resolver())

    def edit(self, path: str, body: str) -> None:
        """Write *path* and re-index it live, as a save does."""
        Path(path).write_text("#lang ivy1.7\n\n" + body)
        generation = self.indexer.next_reindex_generation(path)
        self.indexer.reindex_file_with_dependents(path, generation)

    def delete(self, path: str) -> None:
        """Remove *path* and follow it as a server does at its next look."""
        os.remove(path)
        assert self.resolver.refresh_if_moved().removed == frozenset({path})
        includers = self.indexer.forget_files([path])
        generation = self.indexer.next_reindex_generation(path)
        self.indexer.reindex_named(path, includers, generation)

    def arrive(self, path: str, body: str) -> None:
        """Write *path* back and follow its arrival as a server does."""
        _write(Path(path), body)
        assert path in self.resolver.refresh_if_moved().added
        generation = self.indexer.next_reindex_generation(path)
        self.indexer.reindex_own_file(path, generation)
        self.indexer.reindex_named(
            path, self.indexer.includers_by_name(path), generation
        )

    def cleanup(self) -> None:
        for resolver in self._resolvers:
            resolver.cleanup_staging()


@pytest.fixture
def ws(tmp_path: Path) -> Iterator[_Workspace]:
    workspace = _Workspace(Path(os.path.realpath(tmp_path)))
    graph = workspace.indexer.requirement_graph
    assert sorted(graph.list_test_files()) == sorted(
        [workspace.harness, workspace.test]
    )
    assert graph.get_tests_for_file(workspace.other) == {workspace.test}
    assert workspace.indexer.include_graph.to_edges()[workspace.test] == sorted(
        [workspace.types, workspace.other]
    )
    yield workspace
    workspace.cleanup()


def _state(ws: _Workspace, indexer: WorkspaceIndexer) -> Tuple[Any, Any, Any]:
    """The scopes, the file-to-tests map and the include edges, empties dropped."""
    graph = indexer.requirement_graph
    scopes = dict(graph.iter_test_scopes())
    file_to_tests = {
        f: graph.get_tests_for_file(f) for f in ws.files if graph.get_tests_for_file(f)
    }
    edges = {f: tuple(t) for f, t in indexer.include_graph.to_edges().items() if t}
    return scopes, file_to_tests, edges


def _assert_as_a_fresh_index(ws: _Workspace) -> None:
    assert _state(ws, ws.indexer) == _state(ws, ws.fresh())


async def _scope_reply(ws: _Workspace, path: str) -> Dict[str, Any]:
    """The ``ivy_analysis(mode="scope")`` reply on *path*, from the live graph."""
    from ivy_lsp.mcp.server import McpServerState, create_mcp_app

    ctx = McpServerState(root=str(ws.ws)).build_tool_context()
    graph = ws.indexer.requirement_graph

    async def _graph(timeout: float = 0.0) -> Any:
        return graph

    ctx.get_req_graph_or_none = _graph
    result = await create_mcp_app(ctx).call_tool(
        "ivy_analysis",
        {"mode": "scope", "relative_path": os.path.relpath(path, ws.ws)},
    )
    return json.loads(extract_text(result))


class TestEachRecomputeLeavesWhatAFreshIndexGives:
    def test_a_deleted_test(self, ws: _Workspace) -> None:
        ws.delete(ws.test)

        _assert_as_a_fresh_index(ws)
        assert ws.indexer.requirement_graph.get_tests_for_file(ws.types) == set()

    def test_a_demoted_test(self, ws: _Workspace) -> None:
        ws.edit(ws.test, _TEST_NO_EXPORT)

        _assert_as_a_fresh_index(ws)
        assert ws.indexer.requirement_graph.list_test_files() == [ws.harness]

    @pytest.mark.asyncio
    async def test_a_harness_whose_export_lines_are_deleted(
        self, ws: _Workspace
    ) -> None:
        ws.edit(ws.harness, "action proto_check\n")

        _assert_as_a_fresh_index(ws)
        reply = await _scope_reply(ws, ws.harness)
        assert reply["test_scope"] is None
        assert reply["endpoint_mirrors"] == []

    def test_a_removed_include_line(self, ws: _Workspace) -> None:
        ws.edit(ws.test, _TEST_NO_OTHER)

        _assert_as_a_fresh_index(ws)
        assert ws.indexer.include_graph.to_edges()[ws.test] == [ws.types]
        assert ws.indexer.get_scope_files_for_file(ws.other) == {ws.other}

    def test_an_included_file_deleted(self, ws: _Workspace) -> None:
        ws.delete(ws.other)

        _assert_as_a_fresh_index(ws)
        assert ws.indexer.requirement_graph.get_tests_for_file(ws.other) == set()


class TestRecomputesRunOneAtATime:
    def test_two_interleaved_recomputes_leave_what_a_fresh_index_gives(
        self, ws: _Workspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A recompute that read the rows first must not swap in last.

        A pauses in its scope loop, after it has read the export rows; the test
        then gains an export and a live re-index runs B; A goes on once B has
        finished, or has waited for A, and the end state must hold B's export.
        """
        graph = ws.indexer.requirement_graph
        a_paused = threading.Event()
        release_a = threading.Event()
        b_rewired = threading.Event()
        real_scope_kind = scope_manager.scope_kind
        real_rewire = graph.rewire

        def scope_kind(*args: Any, **kwargs: Any) -> Any:
            if (
                threading.current_thread().name == "recompute-A"
                and not a_paused.is_set()
            ):
                a_paused.set()
                assert release_a.wait(WAIT)
            return real_scope_kind(*args, **kwargs)

        def rewire(*args: Any, **kwargs: Any) -> Any:
            result = real_rewire(*args, **kwargs)
            if threading.current_thread().name == "recompute-B":
                b_rewired.set()
            return result

        monkeypatch.setattr(scope_manager, "scope_kind", scope_kind)
        monkeypatch.setattr(graph, "rewire", rewire)
        generation = ws.indexer.next_reindex_generation(ws.other)
        a = threading.Thread(
            target=ws.indexer.reindex_own_file,
            args=(ws.other, generation),
            name="recompute-A",
            daemon=True,
        )
        b = threading.Thread(
            target=ws.edit,
            args=(ws.test, _TEST_TWO_EXPORTS),
            name="recompute-B",
            daemon=True,
        )

        a.start()
        assert a_paused.wait(WAIT), "A never reached its scope loop"
        b.start()
        assert b_rewired.wait(WAIT), "B never reached its recompute"
        b.join(GRACE)
        release_a.set()
        a.join(WAIT)
        b.join(WAIT)

        assert not a.is_alive() and not b.is_alive()
        _assert_as_a_fresh_index(ws)
        scope = graph.get_test_scope(ws.test)
        assert scope is not None and "proto_recv" in scope.exported_actions


class TestTheActiveTest:
    def test_it_reads_none_while_its_file_is_gone_and_its_scope_once_back(
        self, ws: _Workspace
    ) -> None:
        graph = ws.indexer.requirement_graph
        graph.set_active_test(ws.test)
        before = graph.get_active_scope()
        assert before is not None and before.test_file == ws.test

        ws.delete(ws.test)
        assert graph.get_active_scope() is None

        ws.arrive(ws.test, _TEST)
        assert graph.get_active_scope() == before


class TestADroppedTestsCachedAnswersGo:
    def test_its_scoped_requirements_and_its_files_symbols(
        self, ws: _Workspace
    ) -> None:
        graph = ws.indexer.requirement_graph
        assert graph.get_scoped_requirements(ws.test, include_imported=True)
        held = {s.file_path for s in ws.indexer.get_symbols_in_scope(ws.types)}
        assert ws.other in held

        ws.delete(ws.test)

        assert graph.get_scoped_requirements(ws.test, include_imported=True) == []
        alone = {s.file_path for s in ws.indexer.get_symbols_in_scope(ws.types)}
        assert alone == {ws.types}


# -- Stored graphs --------------------------------------------------------------


@pytest.fixture
def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Two protocols' stored indexes, each with a test that holds ``q_dep``."""
    root = tmp_path.resolve() / "workspace"
    write_ivy_files(
        root,
        {
            **TWO_PROTOCOL_FILES,
            "protocol-testing/q/q_tests/q_test.ivy": "include q_dep\n",
        },
    )
    use_stdlib(monkeypatch, root / STDLIB)
    build_indexes(root, "q", "p")
    return root


def _scopes(indexer: WorkspaceIndexer) -> Dict[str, Tuple[str, FrozenSet[str]]]:
    return {
        os.path.realpath(path): (
            scope.kind,
            frozenset(os.path.realpath(f) for f in scope.include_closure),
        )
        for path, scope in indexer.requirement_graph.iter_test_scopes()
    }


def _protocol_file(root: Path, protocol: str, relative: str) -> str:
    return os.path.join(str(root), "protocol-testing", protocol, relative)


class TestStoredGraphs:
    def test_a_stored_start_leaves_the_scopes_a_fresh_index_gives(
        self, built: Path
    ) -> None:
        context = loaded_context(built)
        merge = merge_stored_requirement_graphs(
            context.protocol_indexes, str(built), tier1_available
        )
        assert merge.graph is not None, merge.skipped
        # A scope the stored files no longer give: the stored graph was built
        # when this stack file was a harness.
        stray = _protocol_file(built, "p", "p_stack/p_types.ivy")
        merge.graph.register_test_scope(
            TestScope(
                test_file=stray,
                include_closure=frozenset({stray}),
                exported_actions=frozenset({"p_gone"}),
                imported_actions=frozenset(),
                tester_role="unknown",
                kind="harness",
            )
        )
        resolvers = [server_resolver(built), server_resolver(built)]
        stored = WorkspaceIndexer(str(built), FallbackOnlyParser(), resolvers[0])
        populate_from_offline_index(context, stored, requirement_graph=merge.graph)
        fresh = WorkspaceIndexer(str(built), FallbackOnlyParser(), resolvers[1])
        fresh.index_workspace()
        try:
            assert _scopes(stored) == _scopes(fresh)
            assert os.path.realpath(stray) not in _scopes(stored)
        finally:
            for resolver in resolvers:
                resolver.cleanup_staging()

    def test_a_merge_of_two_stored_graphs_names_each_scopes_tests(
        self, built: Path
    ) -> None:
        """The MCP process's merge runs no recompute and keeps every stored scope."""
        merge = merge_stored_requirement_graphs(
            loaded_context(built).protocol_indexes, str(built), tier1_available
        )
        assert merge.graph is not None, merge.skipped
        q_dep = _protocol_file(built, "q", "q_dep.ivy")

        tests = merge.graph.get_tests_for_file(q_dep)

        # q_dep.ivy has an export line of its own outside the test placement,
        # so it is a verification harness and holds itself.
        assert {os.path.realpath(t) for t in tests} == {
            os.path.realpath(_protocol_file(built, "p", "p_tests/p_cross_test.ivy")),
            os.path.realpath(_protocol_file(built, "q", "q_tests/q_test.ivy")),
            os.path.realpath(q_dep),
        }


# -- Readers during a swap or a rebind --------------------------------------------


def _scope(test_file: str, closure: FrozenSet[str]) -> TestScope:
    return TestScope(
        test_file=test_file,
        include_closure=closure,
        exported_actions=frozenset({"a"}),
        imported_actions=frozenset(),
        tester_role="client",
        kind="entry_point",
    )


class TestReadersDuringASwap:
    @pytest.fixture(autouse=True)
    def _switch_often(self) -> Iterator[None]:
        """Hand the interpreter between threads far more often than every 5 ms.

        A swap or a rebind takes a fraction of a millisecond, so at the default
        interval a reader rarely runs inside one; this makes it run there.
        """
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        yield
        sys.setswitchinterval(interval)

    def test_a_reader_never_misses_a_scope_that_stays(self) -> None:
        graph = ScopedRequirementModel()
        kept = "/w/kept_test.ivy"
        # The kept scope comes last, so a swap that emptied the table and
        # refilled it in place would leave it missing for the whole refill.
        everything = [
            _scope(t, frozenset({t, "/w/m.ivy"}))
            for t in (f"/w/t{i}_test.ivy" for i in range(400))
        ]
        everything.append(_scope(kept, frozenset({kept, "/w/m.ivy"})))
        fewer = everything[:200] + everything[-1:]
        graph.replace_test_scopes(everything)
        missed: List[str] = []
        stop = threading.Event()

        def read() -> None:
            while not stop.is_set():
                if graph.get_test_scope(kept) is None:
                    missed.append("scope")
                if kept not in graph.get_tests_for_file("/w/m.ivy"):
                    missed.append("file")

        reader = threading.Thread(target=read, daemon=True, name="scope-reader")
        reader.start()
        for i in range(200):
            graph.replace_test_scopes(everything if i % 2 else fewer)
        stop.set()
        reader.join(WAIT)

        assert not reader.is_alive()
        assert missed == []

    def test_a_walk_during_a_rebind_never_raises_and_keeps_every_kept_edge(
        self,
    ) -> None:
        graph = IncludeGraph()
        root = "/w/root.ivy"
        kept = [f"/w/k{i}.ivy" for i in range(2000)]
        for target in kept:
            graph.add_edge(root, target)
        problems: List[str] = []
        stop = threading.Event()

        def walk() -> None:
            while not stop.is_set():
                try:
                    if not set(kept) <= graph.get_transitive_includes(root):
                        problems.append("a kept edge was missing")
                    if root not in graph.get_included_by(kept[-1]):
                        problems.append("a kept reverse edge was missing")
                except RuntimeError as exc:  # a set changed size mid-walk
                    problems.append(repr(exc))

        walker = threading.Thread(target=walk, daemon=True, name="include-walker")
        walker.start()
        for i in range(300):
            extra = [f"/w/x{i}.ivy"] if i % 2 else []
            graph.replace_includes(root, kept + extra)
        stop.set()
        walker.join(WAIT)

        assert not walker.is_alive()
        assert problems == []
        assert graph.get_transitive_includes(root) == set(kept) | {"/w/x299.ivy"}
        assert graph.get_included_by("/w/x298.ivy") == set()
