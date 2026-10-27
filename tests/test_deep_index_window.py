"""While a Language Server's deep index runs, a search and the readings of the test scopes wait.

A run of the deep index re-reads every test entry point and verification harness with Ivy's
parser and builds the test scopes again once all are read. Its window is open from the run's
start until its thread ends, however it ends: its end, an exception, a refused process pool or
a stop. While the window is open, ``ivy_search``, ``ivy_analysis``' scope mode, ``ivy_coverage``'s
reading of a test scope and ``ivy_model_info``'s redirect answer that they are still computing,
naming the run's count of files re-read; ``ivy_diagnostics`` keeps its coverage hints and says
how many of the files they can depend on the run has not read yet. A run that ended with files
unread is named on those replies afterwards, under ``deep_index_ended_early``. A Re-index
starts a new run with a fresh progress record: the graph reads ``building`` while its scan runs,
an old run still going neither closes the new window nor writes into its record, and stops at
its next file. Only a Language Server's sidecar has a window; the stdio MCP process has none.

The helpers under test are imported inside each test that calls them, so a run on code that
lacks them fails test by test.
"""

from __future__ import annotations

# Imported before any test stands in for threading.Thread: the module subclasses
# it, and the parallel deep index imports it on first use.
import concurrent.futures.process  # noqa: F401
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState
from tests.helpers.mcp_helpers import extract_text
from tests.test_coverage_scope_reading import (
    FRAME,
    HELD,
    QUIC,
    STACK,
    _app_with_graph,
    _graph_holding,
    _held_graph,
    _mode,
    _scope,
    quic_workspace,
)

pytestmark = pytest.mark.unit

# Imported fixtures register under the names they are bound to here.
_FIXTURES = (quic_workspace,)

_REAL_THREAD = threading.Thread
_HARNESS = f"{QUIC}/quic_stack/quic_harness.ivy"


def _window(files, *, open_=True, attempted=(), reread=0, of=None):
    """A deep-index window over *files* (absolute paths)."""
    from ivy_lsp.core.indexer.workspace_indexer import DeepIndexWindow

    run_files = frozenset(str(f) for f in files)
    return DeepIndexWindow(
        run=1,
        open=open_,
        files=run_files,
        attempted=frozenset(str(f) for f in attempted),
        reread=reread,
        of=len(run_files) if of is None else of,
    )


def _assert_still_computing(payload: dict, tool: str) -> None:
    assert payload.get("success") is False, payload
    assert payload["outcome"]["tool"] == tool
    assert payload["outcome"]["status"] == oc.INCOMPLETE
    assert payload["outcome"]["reason"] == "still_computing"
    oc.validate(payload["outcome"])


# --- the run's window, on the indexer -----------------------------------------------------------


class _DeepIndexThreads:
    """Stand in for ``threading.Thread``: a deep-index thread is kept, not started.

    Every other thread is a real one, started as asked.
    """

    def __init__(self) -> None:
        self.kept: list = []

    def __call__(self, *args, **kwargs):
        if kwargs.get("name") == "ivy-deep-index":
            self.kept.append((kwargs["target"], tuple(kwargs.get("args", ()))))
            return SimpleNamespace(start=lambda: None)
        return _REAL_THREAD(*args, **kwargs)

    def run(self, index: int = 0) -> None:
        target, args = self.kept[index]
        target(*args)


@pytest.fixture
def threads():
    kept = _DeepIndexThreads()
    with patch("threading.Thread", kept):
        yield kept


def _harnesses(root, count: int) -> list:
    """*count* verification harnesses under *root*: files with export lines of their own."""
    paths = []
    for i in range(count):
        path = root / f"h{i}.ivy"
        path.write_text("#lang ivy1.7\n\naction a\n\nexport a\n")
        paths.append(str(path))
    return paths


def _failing_parser() -> MagicMock:
    parser = MagicMock()
    parser.parse.return_value = MagicMock(success=False, ast=None, errors=[])
    return parser


def _indexer(root, parser=None) -> WorkspaceIndexer:
    return WorkspaceIndexer(
        str(root), parser or _failing_parser(), IncludeResolver(str(root))
    )


def _sidecar_server(indexer) -> MagicMock:
    from tests.test_analysis_record_reader import _pipeline

    server = MagicMock()
    server._workspace_context = None
    server._initializing = False
    server._indexer = indexer
    server.analysis_pipeline = _pipeline()
    return server


class TestTheWindow:
    def test_a_run_is_open_from_its_start_and_reads_its_files(self, tmp_path, threads):
        paths = _harnesses(tmp_path, 2)
        indexer = _indexer(tmp_path)

        indexer.index_workspace()

        window = indexer.deep_index_window()
        assert window.open is True
        assert window.files == frozenset(paths)
        assert (window.reread, window.of) == (0, 2)
        threads.run()
        window = indexer.deep_index_window()
        assert window.open is False
        assert window.ended_early is False
        assert window.attempted == frozenset(paths)

    def test_a_run_that_raises_closes_its_window(self, tmp_path, threads):
        _harnesses(tmp_path, 2)
        parser = MagicMock()
        parser.parse.return_value = MagicMock(success=True, ast=MagicMock(), errors=[])
        indexer = _indexer(tmp_path, parser)
        indexer.index_workspace()
        assert indexer.get_deep_index_progress()["running"] is True

        # A parsed file whose symbols cannot be built raises out of the run.
        with patch(
            "ivy_lsp.core.parsing.ast_to_symbols.ast_to_symbols",
            side_effect=RuntimeError("boom"),
        ):
            threads.run()

        assert indexer.get_deep_index_progress()["running"] is False
        window = indexer.deep_index_window()
        assert window.open is False
        assert window.ended_early is True
        assert (window.reread, window.of) == (0, 2)

    def test_a_stop_before_the_start_closes_its_window(self, tmp_path, threads):
        _harnesses(tmp_path, 2)
        indexer = _indexer(tmp_path)
        indexer.index_workspace()
        indexer.request_stop()

        threads.run()

        assert indexer.get_deep_index_progress()["running"] is False
        assert indexer.deep_index_window().open is False

    def test_a_refused_pool_closes_the_window_and_the_phase_reads_idle(
        self, tmp_path, threads, monkeypatch
    ):
        """A pool that returns nothing ends the run: the record no longer reads indexing."""
        from ivy_lsp.core.indexer.parallel_indexer import ParallelDeepIndexer

        monkeypatch.setenv("IVY_LSP_PARSE_WORKERS", "2")
        reset_config()
        try:
            paths = _harnesses(tmp_path, 4)
            indexer = _indexer(tmp_path)
            indexer.index_workspace()
            with patch.object(ParallelDeepIndexer, "parse_files", return_value={}):
                threads.run()
        finally:
            monkeypatch.delenv("IVY_LSP_PARSE_WORKERS")
            reset_config()

        record = ToolContext.from_lsp_server(
            _sidecar_server(indexer)
        ).read_analysis_record(paths, 1)

        assert record["phase"] == "idle"
        window = indexer.deep_index_window()
        assert window.open is False
        assert (window.reread, window.of) == (0, 4)
        assert window.ended_early is True

    def test_a_server_with_no_ivy_parser_has_no_window(self, tmp_path, threads):
        from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser

        _harnesses(tmp_path, 2)
        indexer = _indexer(tmp_path, FallbackOnlyParser())

        indexer.index_workspace()

        assert threads.kept == []
        assert indexer.deep_index_window() is None


class TestAReindex:
    def test_a_reindex_reads_its_own_run(self, tmp_path, threads):
        _harnesses(tmp_path, 2)
        indexer = _indexer(tmp_path)
        indexer.index_workspace()
        threads.run(0)
        assert indexer.get_deep_index_progress()["completed_test_files"] == 2

        indexer.index_workspace()

        progress = indexer.get_deep_index_progress()
        assert progress["completed_test_files"] == 0
        assert progress["running"] is True
        assert not any(
            status.deep_parse_attempted for status in progress["file_statuses"].values()
        )
        window = indexer.deep_index_window()
        assert (window.open, window.reread, window.attempted) == (True, 0, frozenset())

    def test_an_old_run_neither_closes_nor_writes_into_the_new_window(
        self, tmp_path, threads
    ):
        _harnesses(tmp_path, 2)
        entered, release = threading.Event(), threading.Event()

        def parse(source, path):
            entered.set()
            release.wait(10)
            return MagicMock(success=False, ast=None, errors=[])

        parser = MagicMock()
        parser.parse.side_effect = parse
        indexer = _indexer(tmp_path, parser)
        indexer.index_workspace()
        old = _REAL_THREAD(target=threads.run, args=(0,), daemon=True)
        old.start()
        assert entered.wait(10)

        indexer.index_workspace()  # the Re-index; its own run's thread is kept
        release.set()
        old.join(10)

        assert not old.is_alive()
        progress = indexer.get_deep_index_progress()
        assert progress["running"] is True
        assert progress["completed_test_files"] == 0
        assert parser.parse.call_count == 1, "the old run went on past its next file"
        assert indexer.deep_index_window().open is True

    def test_a_sidecar_graph_status_reads_building_while_a_reindex_scans(self):
        from ivy_lsp.lsp.ui.status import IndexingState

        server = MagicMock()
        server._initializing = False
        server.state_tracker.indexing_state = IndexingState.INDEXING
        ctx = ToolContext.from_lsp_server(server)

        assert ctx.get_req_graph_status() == {"state": "building"}
        server.state_tracker.indexing_state = IndexingState.IDLE
        assert ctx.get_req_graph_status() == {"state": "ready"}


class TestTheRoutes:
    def test_the_sidecar_reads_its_servers_window(self, tmp_path, threads):
        _harnesses(tmp_path, 1)
        indexer = _indexer(tmp_path)
        indexer.index_workspace()
        ctx = ToolContext.from_lsp_server(_sidecar_server(indexer))

        assert ctx.get_deep_index_window().open is True
        threads.run()
        assert ctx.get_deep_index_window().open is False

    def test_the_stdio_route_has_no_window(self, tmp_path):
        ctx = McpServerState(root=str(tmp_path)).build_tool_context()

        assert ctx.get_deep_index_window() is None


# --- the readers that wait for it ---------------------------------------------------------------


def _counting_graph(ctx, graph) -> list:
    """Hand *ctx* *graph* through the two-step; return the list of reads made."""
    reads: list = []

    async def _graph(timeout: float = 0.0):
        reads.append(timeout)
        return graph

    ctx.get_req_graph_or_none = _graph
    return reads


class TestASearch:
    @pytest.mark.asyncio
    async def test_a_search_inside_the_window_is_still_computing(self, tmp_path):
        from tests.test_ivy_search import _register_and_capture

        ctx = McpServerState(root=str(tmp_path)).build_tool_context()
        reads = _counting_graph(ctx, _graph_holding())
        ctx.get_deep_index_window = lambda: _window(
            [tmp_path / "a.ivy", tmp_path / "b.ivy"], reread=1
        )

        result = await _register_and_capture(ctx)(q="hold timer")

        _assert_still_computing(result, "ivy_search")
        assert "results" not in result
        assert result["message"].startswith(
            "The deep index is still re-reading the test entry points and "
            "verification harnesses (1 of 2 re-read)."
        ), result["message"]
        assert "No search was performed" in result["message"]
        assert reads == [], "the graph was read inside the window"

    @pytest.mark.asyncio
    async def test_a_search_after_an_early_end_answers_and_says_so(self, tmp_path):
        from tests.test_ivy_search import _register_and_capture

        ctx = McpServerState(root=str(tmp_path)).build_tool_context()
        _counting_graph(ctx, _graph_holding())
        ctx.get_deep_index_window = lambda: _window(
            [tmp_path / "a.ivy", tmp_path / "b.ivy"], open_=False, reread=1
        )

        result = await _register_and_capture(ctx)(q="hold timer")

        assert "results" in result
        assert result["deep_index_ended_early"] == {"reread": 1, "of": 2}

    @pytest.mark.asyncio
    async def test_a_search_after_a_whole_run_carries_no_note(self, tmp_path):
        from tests.test_ivy_search import _register_and_capture

        ctx = McpServerState(root=str(tmp_path)).build_tool_context()
        _counting_graph(ctx, _graph_holding())
        ctx.get_deep_index_window = lambda: _window(
            [tmp_path / "a.ivy"], open_=False, reread=1
        )

        result = await _register_and_capture(ctx)(q="hold timer")

        assert "results" in result
        assert "deep_index_ended_early" not in result


class TestTheScopeMode:
    @pytest.mark.asyncio
    async def test_a_scope_reading_inside_the_window_is_still_computing(self, tmp_path):
        from tests.test_analysis_scope_reply import _context, _rel
        from tests.test_analysis_scope_reply import _scope as _scope_mode
        from tests.test_analysis_scope_reply import _workspace

        root, graph = _workspace(tmp_path)
        ctx = _context(root, graph)
        ctx.get_deep_index_window = lambda: _window([root / _rel("zzz_base")])

        data = await _scope_mode(ctx, _rel("stack_two"))

        _assert_still_computing(data, "ivy_analysis")
        assert "endpoint_mirrors" not in data
        assert "The deep index is still re-reading" in data["message"]
        assert "No test scope was looked up" in data["message"]

    @pytest.mark.asyncio
    async def test_a_scope_reading_after_an_early_end_says_so(self, tmp_path):
        from tests.test_analysis_scope_reply import _context, _rel
        from tests.test_analysis_scope_reply import _scope as _scope_mode
        from tests.test_analysis_scope_reply import _workspace

        root, graph = _workspace(tmp_path)
        ctx = _context(root, graph)
        ctx.get_deep_index_window = lambda: _window(
            [root / _rel("zzz_base"), root / _rel("lone_test")],
            open_=False,
            reread=1,
        )

        data = await _scope_mode(ctx, _rel("stack_two"))

        assert data["endpoint_mirror_count"] == 2
        assert data["deep_index_ended_early"] == {"reread": 1, "of": 2}


def _with_harness(root):
    """The held test's graph, plus a verification harness that is not placed as a test."""
    (root / _HARNESS).write_text("#lang ivy1.7\n\naction h\n\nexport h\n")
    return _graph_holding(
        _scope(root, HELD, [HELD, FRAME]),
        _scope(root, _HARNESS, [_HARNESS], kind="harness"),
    )


class TestCoverage:
    @pytest.mark.asyncio
    async def test_a_test_entry_point_inside_the_window_is_still_computing(
        self, quic_workspace
    ):
        app, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        ctx.get_deep_index_window = lambda: _window([quic_workspace / HELD])

        data = await _mode(app, "stats", HELD)

        _assert_still_computing(data, "ivy_coverage")
        assert "scope_reading" not in data
        assert "which is placed and named as a test" in data["message"]

    @pytest.mark.asyncio
    async def test_a_harness_inside_the_window_is_refused_not_read_as_one_file(
        self, quic_workspace
    ):
        app, ctx = _app_with_graph(quic_workspace, _with_harness(quic_workspace))
        ctx.get_deep_index_window = lambda: _window(
            [quic_workspace / HELD, quic_workspace / _HARNESS]
        )

        data = await _mode(app, "stats", _HARNESS)

        _assert_still_computing(data, "ivy_coverage")
        assert "scope_reading" not in data
        assert "which the deep index is re-reading" in data["message"]
        assert _HARNESS in data["message"]

    @pytest.mark.asyncio
    async def test_a_stack_file_and_a_folder_inside_the_window_still_answer(
        self, quic_workspace
    ):
        app, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        ctx.get_deep_index_window = lambda: _window([quic_workspace / HELD])

        one_file = await _mode(app, "stats", FRAME)
        folder = await _mode(app, "stats", STACK)

        assert one_file["scope_reading"]["read_as"] == "file"
        assert folder["scope_reading"]["read_as"] == "directory"
        assert "extraction_tiers" in folder
        for data in (one_file, folder):
            assert data.get("success") is not False, data
            assert "deep_index_ended_early" not in data

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix", "gaps"])
    async def test_a_test_scope_read_after_an_early_end_says_so(
        self, quic_workspace, mode
    ):
        app, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        ctx.get_deep_index_window = lambda: _window(
            [quic_workspace / HELD, quic_workspace / _HARNESS],
            open_=False,
            reread=1,
        )

        held = await _mode(app, mode, HELD)
        one_file = await _mode(app, mode, FRAME)

        assert held["scope_reading"]["read_as"] == "test_scope"
        assert held["deep_index_ended_early"] == {"reread": 1, "of": 2}
        assert "deep_index_ended_early" not in one_file


class TestModelInfo:
    @pytest.mark.asyncio
    async def test_the_redirect_inside_the_window_is_pending_and_names_the_deep_index(
        self, tmp_path
    ):
        from tests.test_model_info_redirect import _call, _register, _show_stub

        graph = MagicMock()
        ivy_model_info, ctx = _register(tmp_path, AsyncMock(return_value=graph))
        ctx.get_deep_index_window = lambda: _window(
            [tmp_path / "t1.ivy", tmp_path / "t2.ivy", tmp_path / "t3.ivy"],
            reread=2,
        )

        data = await _call(ivy_model_info, _show_stub())

        assert data["redirect"] == (
            "pending (requirement graph waiting for the deep index, 2 of 3 test "
            "entry points and verification harnesses re-read)"
        )
        assert "redirected_to" not in data
        assert data["success"] is True
        graph.check_target.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_redirect_after_an_early_end_says_so(self, tmp_path):
        from tests.test_model_info_redirect import _call, _register, _show_stub

        graph = MagicMock()
        graph.check_target.return_value = None
        ivy_model_info, ctx = _register(tmp_path, AsyncMock(return_value=graph))
        ctx.get_deep_index_window = lambda: _window(
            [tmp_path / "t1.ivy", tmp_path / "t2.ivy"], open_=False, reread=0
        )

        data = await _call(ivy_model_info, _show_stub())

        assert "redirect" not in data
        assert data["deep_index_ended_early"] == {"reread": 0, "of": 2}


class TestTheCoverageHints:
    @staticmethod
    async def _coverage_layer(app) -> dict:
        result = await app.call_tool(
            "ivy_diagnostics", {"relative_path": FRAME, "layers": ["coverage"]}
        )
        return json.loads(extract_text(result))

    @pytest.mark.asyncio
    async def test_a_stack_file_a_pending_test_holds_is_marked_and_keeps_its_hints(
        self, quic_workspace
    ):
        app, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        before = await self._coverage_layer(app)
        ctx.get_deep_index_window = lambda: _window(
            [quic_workspace / HELD, quic_workspace / _HARNESS]
        )

        during = await self._coverage_layer(app)

        notes = [e["error"] for e in during["layer_errors"] if e["layer"] == "coverage"]
        assert len(notes) == 1, during["layer_errors"]
        assert notes[0].startswith(
            "The deep index has not re-read 1 of the test entry points and "
            "verification harnesses whose test scope holds this file yet"
        ), notes[0]
        assert during["partial"] is True
        assert during["diagnostics"] == before["diagnostics"]
        assert during["success"] is True

    @pytest.mark.asyncio
    async def test_a_stack_file_whose_tests_are_read_is_not_marked(
        self, quic_workspace
    ):
        app, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        ctx.get_deep_index_window = lambda: _window(
            [quic_workspace / HELD, quic_workspace / _HARNESS],
            attempted=[quic_workspace / HELD],
            reread=1,
        )

        during = await self._coverage_layer(app)

        assert not [e for e in during["layer_errors"] if e["layer"] == "coverage"]
        assert during["partial"] is False

    @pytest.mark.asyncio
    async def test_the_coverage_layer_after_an_early_end_says_so(self, quic_workspace):
        app, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        ctx.get_deep_index_window = lambda: _window(
            [quic_workspace / HELD, quic_workspace / _HARNESS], open_=False, reread=1
        )

        after = await self._coverage_layer(app)

        assert after["deep_index_ended_early"] == {"reread": 1, "of": 2}
        assert after["partial"] is False
