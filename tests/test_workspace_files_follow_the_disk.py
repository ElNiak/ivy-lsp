"""A Language Server's workspace files follow the disk.

The resolver puts down, at every walk of the workspace's files, each folder it
read and that folder's modification time. A look at those folders (a stat each,
no walk) says whether a file was added, removed or renamed since; only then is
the list read again, as a Re-index reads it. The look runs at every MCP tool
call and every document event, never inside ``resolve()``.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from typing import List
from unittest.mock import MagicMock

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.indexer import include_resolver as include_resolver_module
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.workspace.detection import WorkspaceLayer
from ivy_lsp.lsp.ui import monitoring
from ivy_lsp.mcp import tools as tools_mod
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState
from ivy_lsp.mcp.tools import analysis as analysis_tools
from tests.helpers.null_parser import NullParserAdapter
from tests.helpers.pull_diagnostics import diagnostics_handlers, diagnostics_server


def _write(path: Path, body: str = "type t\n") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#lang ivy1.7\n\n" + body)
    return str(path)


class _Layered:
    """A one-layer workspace on disk with a staged, layered resolver."""

    def __init__(self, root: Path, exclude_paths: List[str] | None = None) -> None:
        self.ws = root / "ws"
        self.layer = self.ws / "protocol-testing" / "proto"
        self.types = _write(self.layer / "proto_stack" / "proto_types.ivy")
        self.test = _write(
            self.layer / "proto_tests" / "proto_test.ivy", "include proto_types\n"
        )
        std = root / "std"
        std.mkdir()
        (std / "collections.ivy").write_text("#lang ivy1.7\n")
        self.resolver = IncludeResolver(
            str(self.ws),
            ivy_include_path=str(std),
            exclude_paths=exclude_paths,
            workspace_layers=[
                WorkspaceLayer(
                    id="proto", include_paths=["protocol-testing/proto"], priority=1
                )
            ],
        )
        self.resolver.create_staging_directory()
        self.resolver.build_layered_staging()


@pytest.fixture
def layered(tmp_path):
    ws = _Layered(Path(os.path.realpath(tmp_path)))
    yield ws
    ws.resolver.cleanup_staging()


def _count_walks(monkeypatch, root: Path) -> List[str]:
    """Count the walks of folders under *root*, one per ``os.walk`` call."""
    walks: List[str] = []
    real_walk = os.walk

    def counting_walk(top, *args, **kwargs):
        if str(top).startswith(str(root)):
            walks.append(str(top))
        return real_walk(top, *args, **kwargs)

    monkeypatch.setattr(include_resolver_module.os, "walk", counting_walk)
    return walks


class TestAFoldersTimeMovesWithItsEntries:
    """The premise the check stands on, measured on this filesystem."""

    def _mtime(self, folder: Path) -> int:
        return os.stat(folder).st_mtime_ns

    def test_adding_removing_and_renaming_a_file_each_move_its_folder(self, tmp_path):
        folder = tmp_path / "f"
        folder.mkdir()
        seen = [self._mtime(folder)]
        (folder / "a.ivy").write_text("x")
        seen.append(self._mtime(folder))
        os.rename(folder / "a.ivy", folder / "b.ivy")
        seen.append(self._mtime(folder))
        os.remove(folder / "b.ivy")
        seen.append(self._mtime(folder))

        assert len(set(seen)) == 4, seen

    def test_writing_a_files_text_leaves_its_folder_alone(self, tmp_path):
        folder = tmp_path / "f"
        folder.mkdir()
        (folder / "a.ivy").write_text("x")
        before = self._mtime(folder)
        (folder / "a.ivy").write_text("y")

        assert self._mtime(folder) == before


class TestTheCheck:
    def test_with_nothing_moved_it_walks_nothing(self, layered, monkeypatch):
        walks = _count_walks(monkeypatch, layered.ws)

        assert layered.resolver.folders_moved() is False
        assert layered.resolver.refresh_if_moved() is None
        assert walks == []

    def test_a_file_created_with_no_event_is_listed_at_the_next_check(self, layered):
        new = _write(layered.layer / "proto_stack" / "proto_new.ivy")
        assert new not in layered.resolver.find_all_ivy_files()

        assert layered.resolver.folders_moved() is True
        refresh = layered.resolver.refresh_if_moved()

        assert refresh is not None
        assert refresh.added == frozenset({new})
        assert new in layered.resolver.find_all_ivy_files()
        assert layered.resolver.resolve("proto_new", layered.test) == new
        assert layered.resolver.folders_moved() is False

    def test_a_file_in_a_new_folder_is_listed(self, layered):
        new = _write(layered.layer / "proto_extra" / "deep" / "proto_deep.ivy")

        refresh = layered.resolver.refresh_if_moved()

        assert refresh is not None and refresh.added == frozenset({new})

    def test_a_removed_file_leaves_the_list(self, layered):
        os.remove(layered.types)

        refresh = layered.resolver.refresh_if_moved()

        assert refresh is not None and refresh.removed == frozenset({layered.types})
        assert layered.types not in layered.resolver.find_all_ivy_files()

    def test_a_file_under_an_excluded_folder_moves_nothing(self, layered, monkeypatch):
        (layered.layer / "build").mkdir()
        assert layered.resolver.refresh_if_moved() is not None
        walks = _count_walks(monkeypatch, layered.ws)
        _write(layered.layer / "build" / "out.ivy")

        assert layered.resolver.refresh_if_moved() is None
        assert walks == []

    def test_resolving_an_include_never_looks_at_the_folders(
        self, layered, monkeypatch
    ):
        def refuse(*_args, **_kwargs):
            raise AssertionError("resolve() looked at the folders")

        monkeypatch.setattr(layered.resolver, "folders_moved", refuse)
        monkeypatch.setattr(layered.resolver, "refresh_if_moved", refuse)

        assert layered.resolver.resolve("proto_types", layered.test) == layered.types

    def test_a_folder_changed_while_the_walk_ran_is_read_again(
        self, layered, monkeypatch
    ):
        """A file added after the walk listed its folder is not lost.

        It lands before the walk reads the folder's time, so that time is newer
        than the walk's start.
        """
        late = str(layered.layer / "proto_stack" / "proto_late.ivy")
        real_walk = os.walk

        def walk_then_add(top, *args, **kwargs):
            for entry in real_walk(top, *args, **kwargs):
                # The folder is listed; the file lands before the walk reads
                # the folder's time.
                if entry[0].endswith("proto_stack") and not os.path.exists(late):
                    _write(Path(late))
                yield entry

        os.remove(layered.types)
        monkeypatch.setattr(include_resolver_module.os, "walk", walk_then_add)
        refresh = layered.resolver.refresh_if_moved()
        monkeypatch.undo()
        assert refresh is not None
        assert late not in layered.resolver.find_all_ivy_files()

        assert layered.resolver.folders_moved() is True
        again = layered.resolver.refresh_if_moved()

        assert again is not None and again.added == frozenset({late})


class TestAFlatWorkspace:
    def test_a_staged_flat_workspace_is_checked_too(self, tmp_path):
        ws = Path(os.path.realpath(tmp_path)) / "ws"
        _write(ws / "a.ivy")
        resolver = IncludeResolver(str(ws))
        resolver.create_staging_directory()
        try:
            assert resolver.folders_moved() is False
            new = _write(ws / "sub" / "b.ivy")

            refresh = resolver.refresh_if_moved()

            assert refresh is not None and refresh.added == frozenset({new})
            assert new in resolver.find_all_ivy_files()
        finally:
            resolver.cleanup_staging()

    def test_an_unstaged_flat_workspace_lists_the_disk_without_a_check(self, tmp_path):
        ws = Path(os.path.realpath(tmp_path)) / "ws"
        _write(ws / "a.ivy")
        resolver = IncludeResolver(str(ws))
        new = _write(ws / "b.ivy")

        assert resolver.folders_moved() is False
        assert new in resolver.find_all_ivy_files()


class TestWhatKeepsAFileOutOfTheWalk:
    def test_a_folder_pruned_by_name(self, layered):
        path = str(layered.layer / "build" / "x.ivy")

        assert layered.resolver.excluded_by(path) == os.path.join(
            "protocol-testing", "proto", "build"
        )

    def test_an_excluded_path(self, tmp_path):
        ws = _Layered(
            Path(os.path.realpath(tmp_path)),
            exclude_paths=[os.path.join("protocol-testing", "proto", "old")],
        )
        try:
            path = str(ws.layer / "old" / "x.ivy")

            assert ws.resolver.excluded_by(path) == os.path.join(
                "protocol-testing", "proto", "old"
            )
        finally:
            ws.resolver.cleanup_staging()

    def test_a_path_outside_every_layer_is_excluded_by_nothing(self, layered):
        assert layered.resolver.excluded_by(str(layered.ws / "scratch.ivy")) is None

    def test_a_listed_file_is_excluded_by_nothing(self, layered):
        assert layered.resolver.excluded_by(layered.types) is None


_GUARDED = """type proto_old_t
action ping(x:proto_old_t)
before ping {
    require x = x; # [rfc9000:4.1]
}
"""

_NEW = """type proto_new_t
action pong(x:proto_new_t)
before pong {
    require x = x; # [rfc9000:8.1]
}
"""


@pytest.fixture
def indexed(tmp_path):
    """A layered workspace whose test includes a module with a requirement."""
    ws = _Layered(Path(os.path.realpath(tmp_path)))
    ws.old = _write(ws.layer / "proto_stack" / "proto_old.ivy", _GUARDED)
    Path(ws.test).write_text(
        "#lang ivy1.7\n\ninclude proto_types\ninclude proto_old\ninclude proto_new\n"
    )
    ws.resolver.refresh_from_disk()
    ws.indexer = WorkspaceIndexer(str(ws.ws), FallbackOnlyParser(), ws.resolver)
    ws.indexer.index_workspace()
    yield ws
    ws.resolver.cleanup_staging()


class TestTheIndexForgetsAGoneFile:
    def test_its_rows_records_and_edges_go_and_its_includers_are_named(self, indexed):
        indexer, old = indexed.indexer, indexed.old
        assert any(
            r.file == old for r in indexer.requirement_graph.requirements.values()
        )
        assert indexer.lookup_symbol("proto_old_t")
        assert indexer.get_cached_file(old) is not None
        assert old in indexer._file_export_imports
        assert indexed.test in indexer.include_graph.get_included_by(old)
        os.remove(old)
        assert indexed.resolver.refresh_if_moved().removed == frozenset({old})

        includers = indexer.forget_files([old])

        assert includers == [indexed.test]
        assert not any(
            r.file == old for r in indexer.requirement_graph.requirements.values()
        )
        assert indexer.lookup_symbol("proto_old_t") == []
        assert indexer.get_cached_file(old) is None
        assert old not in indexer._file_export_imports
        edges = indexer.include_graph.to_edges()
        assert old not in edges
        assert all(old not in targets for targets in edges.values())

    def test_nothing_gone_forgets_nothing(self, indexed):
        assert indexed.indexer.forget_files([]) == []
        assert indexed.indexer.lookup_symbol("proto_old_t")


class TestAnArrivedFilesIncluders:
    def test_a_file_that_already_named_it_is_found_by_name(self, indexed):
        new = _write(
            indexed.layer / "proto_stack" / "proto_new.ivy", "type proto_new_t\n"
        )
        indexed.resolver.refresh_if_moved()
        assert indexed.indexer.include_graph.get_included_by(new) == set()

        assert indexed.indexer.includers_by_name(new) == [indexed.test]

    def test_a_same_named_file_its_includers_do_not_resolve_to_has_none(self, indexed):
        new = _write(indexed.layer / "proto_stack" / "proto_new.ivy")
        elsewhere = _write(indexed.ws / "protocol-testing" / "other" / "proto_new.ivy")
        indexed.resolver.refresh_if_moved()

        assert indexed.indexer.includers_by_name(elsewhere) == []
        assert indexed.indexer.includers_by_name(new) == [indexed.test]

    def test_re_indexing_the_named_files_gives_them_their_edge(self, indexed):
        new = _write(
            indexed.layer / "proto_stack" / "proto_new.ivy", "type proto_new_t\n"
        )
        indexed.resolver.refresh_if_moved()
        indexer = indexed.indexer
        generation = indexer.next_reindex_generation(new)
        indexer.reindex_own_file(new, generation)

        result = indexer.reindex_named(new, indexer.includers_by_name(new), generation)

        assert result.written == (indexed.test,)
        assert indexed.test in indexer.include_graph.get_included_by(new)
        assert indexer.lookup_symbol("proto_new_t")


# ---------------------------------------------------------------------------
# A Language Server follows a refresh: arrivals analysed, gone files forgotten
# ---------------------------------------------------------------------------


@pytest.fixture
def served(indexed):
    """A Language Server over :func:`indexed`, its document handlers registered."""
    model = SemanticModel()
    server = diagnostics_server()
    server.indexer = indexed.indexer
    server.semantic_model = model
    server.analysis_pipeline = AnalysisPipeline(
        model=model,
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )
    server.compiler_manager = None
    # Before initialize: no loop is recorded, and a caller hands its own.
    server.event_loop = None
    published: List[lsp.PublishDiagnosticsParams] = []
    server.text_document_publish_diagnostics.side_effect = published.append
    handlers, _ = diagnostics_handlers(server)
    return SimpleNamespace(
        ws=indexed, server=server, handlers=handlers, model=model, published=published
    )


async def _settle() -> None:
    """Wait for every task the follow-up started, whatever became of it."""
    for _ in range(50):
        background = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        if not background:
            return
        await asyncio.gather(*background, return_exceptions=True)


def _text_of(served, path: str) -> None:
    """Make every document the server hands out hold *path*'s disk text."""
    served.server.workspace.get_text_document.return_value.source = Path(
        path
    ).read_text()


def _params(path: str) -> MagicMock:
    params = MagicMock()
    params.text_document.uri = Path(path).as_uri()
    return params


async def _open_doc(served, path: str) -> None:
    await served.handlers[lsp.TEXT_DOCUMENT_DID_OPEN](_params(path))
    await _settle()


class TestAnUnopenedFileThatArrives:
    @pytest.mark.asyncio
    async def test_it_is_indexed_analysed_and_its_includers_follow(self, served):
        ws = served.ws
        new = _write(ws.layer / "proto_stack" / "proto_new.ivy", _NEW)
        refresh = ws.resolver.refresh_if_moved()

        monitoring.follow_disk_refresh(
            served.server, refresh, loop=asyncio.get_running_loop()
        )
        await _settle()

        assert ws.indexer.lookup_symbol("proto_new_t")
        assert served.model.get_nodes_in_file(new)
        assert served.server.analysis_pipeline.is_file_analyzed(new)
        assert ws.test in ws.indexer.include_graph.get_included_by(new)
        # No document shows the new file, so nothing is published for it.
        assert all(p.uri != Path(new).as_uri() for p in served.published)

    def test_a_document_events_own_file_is_left_to_the_event(self, served):
        handed: list = []
        served.server.reindex_after_disk_refresh = lambda *args: handed.append(args)
        new = _write(served.ws.layer / "proto_stack" / "proto_new.ivy")
        refresh = served.ws.resolver.refresh_if_moved()

        monitoring.follow_disk_refresh(served.server, refresh, own=new)

        assert [added for added, _removed, _includers, _loop in handed] == [[]]


class TestAGoneFile:
    @pytest.mark.asyncio
    async def test_it_is_forgotten_cleared_and_its_includers_follow(self, served):
        ws = served.ws
        served.server.analysis_pipeline.run_tier1(Path(ws.old).read_text(), ws.old)
        assert served.model.get_nodes_in_file(ws.old)
        test_text = Path(ws.test).read_text()
        # A full index puts no re-indexed content on record.
        assert not ws.indexer.matches_indexed_content(ws.test, test_text)
        os.remove(ws.old)
        refresh = ws.resolver.refresh_if_moved()

        monitoring.follow_disk_refresh(
            served.server, refresh, loop=asyncio.get_running_loop()
        )
        await _settle()

        assert served.model.get_nodes_in_file(ws.old) == []
        assert ws.indexer.lookup_symbol("proto_old_t") == []
        assert not served.server.analysis_pipeline.is_file_analyzed(ws.old)
        assert (Path(ws.old).as_uri(), []) in [
            (p.uri, p.diagnostics) for p in served.published
        ]
        # The includer was re-indexed: its content is now on record.
        assert ws.indexer.matches_indexed_content(ws.test, test_text)


class TestADocumentEventLooksFirst:
    @pytest.mark.asyncio
    async def test_an_open_of_a_new_file_resolves_its_include_of_another_folder(
        self, served
    ):
        ws = served.ws
        new = _write(
            ws.layer / "proto_tests" / "proto_new_test.ivy", "include proto_types\n"
        )
        _text_of(served, new)

        await _open_doc(served, new)

        assert new in ws.resolver.find_all_ivy_files()
        assert ws.types in ws.indexer.include_graph.to_edges().get(new, [])

    @pytest.mark.asyncio
    async def test_an_open_of_a_new_module_re_indexes_its_includers_by_name(
        self, served
    ):
        ws = served.ws
        new = _write(ws.layer / "proto_stack" / "proto_new.ivy", "type proto_new_t\n")
        _text_of(served, new)

        await _open_doc(served, new)

        assert ws.test in ws.indexer.include_graph.get_included_by(new)

    @pytest.mark.asyncio
    async def test_a_save_resolves_an_include_of_a_file_made_with_no_event(
        self, served
    ):
        ws = served.ws
        extra = _write(ws.layer / "proto_stack" / "proto_extra.ivy")
        Path(ws.test).write_text(
            "#lang ivy1.7\n\ninclude proto_types\ninclude proto_extra\n"
        )
        _text_of(served, ws.test)

        await served.handlers[lsp.TEXT_DOCUMENT_DID_SAVE](_params(ws.test))
        await _settle()

        assert extra in ws.indexer.include_graph.to_edges().get(ws.test, [])

    @pytest.mark.asyncio
    async def test_with_nothing_moved_an_event_walks_nothing(self, served, monkeypatch):
        walks = _count_walks(monkeypatch, served.ws.ws)
        _text_of(served, served.ws.types)

        await _open_doc(served, served.ws.types)

        assert walks == []


# ---------------------------------------------------------------------------
# A tool call looks first, on each route, in the process that runs the tool
# ---------------------------------------------------------------------------


class TestTheSidecarLooks:
    def test_a_file_made_with_no_event_is_listed_and_handed_to_the_server(
        self, indexed
    ):
        server = MagicMock()
        server.indexer = indexed.indexer
        handed: list = []
        server.reindex_after_disk_refresh = lambda *args: handed.append(args)
        server.event_loop = None
        ctx = ToolContext.from_lsp_server(server)
        assert "proto_new" not in ctx.get_basename_cache()
        new = _write(indexed.layer / "proto_stack" / "proto_new.ivy")

        ctx.follow_workspace_files()

        assert new in ctx.find_ivy_files(str(indexed.ws))
        assert [added for added, _removed, _includers, _loop in handed] == [[new]]
        assert "proto_new" in ctx.get_basename_cache()


class TestTheStdioProcessLooks:
    def test_a_change_drops_the_walk_and_keeps_the_model(self, layered, monkeypatch):
        state = McpServerState(root=str(layered.ws), resolver=layered.resolver)
        root = str(layered.ws)
        state.find_ivy_files_cached(root)
        dropped: list = []
        monkeypatch.setattr(
            state._model_builder, "invalidate", lambda: dropped.append("model")
        )
        monkeypatch.setattr(
            state._graph_builder, "invalidate", lambda: dropped.append("graph")
        )
        new = os.path.relpath(
            _write(layered.layer / "proto_stack" / "proto_new.ivy"), root
        )
        # The cached walk is what the stdio process counts until it is dropped.
        assert new not in state.find_ivy_files_cached(root)

        state.build_tool_context().follow_workspace_files()

        assert new in state.find_ivy_files_cached(root)
        assert dropped == []

    def test_with_nothing_moved_the_walk_is_kept(self, layered):
        state = McpServerState(root=str(layered.ws), resolver=layered.resolver)
        cached = state.find_ivy_files_cached(str(layered.ws))

        state.follow_workspace_files()

        assert state.find_ivy_files_cached(str(layered.ws)) is cached


def _tool_context(follow) -> SimpleNamespace:
    """A tool context whose only behaviour is its look at the folders."""
    return SimpleNamespace(
        follow_workspace_files=follow, build_context_metadata=lambda: {}
    )


class TestTheToolCallWrapperLooks:
    @pytest.mark.asyncio
    async def test_a_tool_run_here_looks_before_its_body(self):
        order: list = []
        ctx = _tool_context(lambda: order.append("look"))

        async def ivy_workspace():
            order.append("body")
            return {"success": True}

        await tools_mod.safe_tool(ctx=ctx)(ivy_workspace)()

        assert order == ["look", "body"]

    @pytest.mark.asyncio
    async def test_a_delegated_tool_does_not_look(self, monkeypatch):
        looked: list = []
        ctx = _tool_context(lambda: looked.append(1))

        async def delegated(*_args, **_kwargs):
            return {"delegated": True}

        monkeypatch.setattr(tools_mod, "_try_sidecar_delegation", delegated)

        async def ivy_workspace():
            return {"success": True}

        result = await tools_mod.safe_tool(ctx=ctx)(ivy_workspace)()

        assert result == {"delegated": True}
        assert looked == []

    @pytest.mark.asyncio
    async def test_a_failed_look_is_logged_and_the_call_goes_on(self, caplog):
        def broken():
            raise OSError("folder gone")

        async def ivy_workspace():
            return {"success": True}

        wrapped = tools_mod.safe_tool(ctx=_tool_context(broken))
        await wrapped(ivy_workspace)()

        assert any(
            "look at the workspace's folders before a tool call failed"
            in r.getMessage()
            for r in caplog.records
        )


# ---------------------------------------------------------------------------
# ivy_index's refresh after a build is a refresh from disk, followed up as a look
# ---------------------------------------------------------------------------


class TestIvyIndexsRefresh:
    def test_the_staging_root_keeps_its_path_and_follows_the_disk(self, layered):
        ctx = ToolContext(root=str(layered.ws))
        ctx.include_resolver = layered.resolver
        root = layered.resolver.to_config_dict()["staging_dir"]
        new = _write(layered.layer / "proto_stack" / "proto_new.ivy")
        os.remove(layered.types)

        analysis_tools.refresh_workspace_files_after_build(ctx)

        assert layered.resolver.to_config_dict()["staging_dir"] == root
        assert os.path.isdir(root)
        files = layered.resolver.find_all_ivy_files()
        assert new in files
        assert layered.types not in files

    def test_a_language_server_forgets_and_follows_what_it_found(self, indexed):
        server = MagicMock()
        server.indexer = indexed.indexer
        server.semantic_model = SemanticModel()
        server.compiler_manager = None
        server.analysis_pipeline = None
        server.event_loop = None
        handed: list = []
        server.reindex_after_disk_refresh = lambda *args: handed.append(args)
        ctx = ToolContext.from_lsp_server(server)
        new = _write(indexed.layer / "proto_stack" / "proto_new.ivy")
        os.remove(indexed.old)

        analysis_tools.refresh_workspace_files_after_build(ctx)

        assert indexed.indexer.lookup_symbol("proto_old_t") == []
        [(added, removed, includers, _loop)] = handed
        assert added == [new]
        assert removed == [indexed.old]
        assert includers == [indexed.test]


# ---------------------------------------------------------------------------
# A coverage reading of a file that is no workspace file names why it refuses
# ---------------------------------------------------------------------------


async def _read_on(ws: _Layered, relative_path: str):
    from ivy_lsp.mcp.tools._helpers import read_scope

    async def no_graph(timeout: float = 0.0):
        return None

    ctx = ToolContext(root=str(ws.ws))
    ctx.include_resolver = ws.resolver
    ctx.find_ivy_files = lambda _root=None: ws.resolver.find_all_ivy_files()
    ctx.get_req_graph_or_none = no_graph
    return await read_scope(relative_path, ctx=ctx, tool="ivy_coverage")


def _refusal_detail(refused) -> str:
    assert isinstance(refused, dict), refused
    assert (refused["outcome"]["status"], refused["outcome"]["reason"]) == (
        "ERROR",
        "no_files_matched",
    )
    return refused["outcome"]["detail"]


class TestAFileThatIsNoWorkspaceFile:
    @pytest.mark.asyncio
    async def test_one_outside_every_layer(self, layered):
        _write(layered.ws / "scratch.ivy")

        detail = _refusal_detail(await _read_on(layered, "scratch.ivy"))

        assert detail == (
            "scratch.ivy is no workspace file: it lies outside every layer's "
            "include paths, so a coverage reading of it would pass vacuously."
        )

    @pytest.mark.asyncio
    async def test_one_under_a_folder_pruned_by_name(self, layered):
        rel = "protocol-testing/proto/build/x.ivy"
        _write(layered.ws / rel)

        detail = _refusal_detail(await _read_on(layered, rel))

        assert detail == (
            f"{rel} is no workspace file: it lies under the excluded path "
            "protocol-testing/proto/build, so a coverage reading of it would "
            "pass vacuously."
        )

    @pytest.mark.asyncio
    async def test_one_under_an_excluded_path(self, tmp_path):
        ws = _Layered(
            Path(os.path.realpath(tmp_path)),
            exclude_paths=[os.path.join("protocol-testing", "proto", "old")],
        )
        try:
            rel = "protocol-testing/proto/old/x.ivy"
            _write(ws.ws / rel)

            detail = _refusal_detail(await _read_on(ws, rel))

            assert (
                "it lies under the excluded path protocol-testing/proto/old" in detail
            )
        finally:
            ws.resolver.cleanup_staging()

    @pytest.mark.asyncio
    async def test_a_workspace_file_is_read_as_itself(self, layered):
        read = await _read_on(layered, os.path.relpath(layered.types, layered.ws))

        assert read.reading["read_as"] == "file"
        assert read.workspace_files == (layered.types,)
