"""During a Language Server's deep index, a search and the test scopes' readings wait.

A run of the deep index re-reads every test entry point and verification harness with
Ivy's parser and builds the test scopes again once all are read. Its window is open from
the run's start until its thread ends, however it ends: its end, an exception, the
interpreter's end or a stop. A process pool that the system refuses, or that breaks,
does not end the run: the files without a result are then read one by one. While the
window is open, ``ivy_search``, ``ivy_analysis``' scope mode, ``ivy_coverage``'s reading
of a test scope and ``ivy_model_info``'s redirect answer that they are still computing,
naming the run's count of files re-read;
``ivy_diagnostics`` keeps its coverage hints and says how many of the files they can
depend on the run has not read yet. A run that ended with files unread is named on those
replies afterwards, under ``deep_index_ended_early``. A Re-index starts a new run with a
fresh progress record: the graph reads ``building`` while its scan runs, an old run
still going neither closes the new window nor writes into its record, and stops at its
next file. Only a Language Server's sidecar has a window; the stdio MCP process has
none.

The helpers under test are imported inside each test that calls them, so a run on code
that lacks them fails test by test.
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
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.process_pools import (
    PoolRefusedItsQueueThread,
    PoolRefusedItsThread,
    failing_pool,
    pool_refused_a_later_worker,
)
from tests.helpers.quic_coverage import (
    FRAME,
    HELD,
    QUIC,
    STACK,
    app_with_graph,
    coverage,
    coverage_mode,
    graph_holding,
    held_graph,
    quic_test_scope,
)

pytestmark = pytest.mark.unit

_REAL_THREAD = threading.Thread
_HARNESS = f"{QUIC}/quic_stack/quic_harness.ivy"
_POOL = "ivy_lsp.core.indexer.parallel_indexer.ProcessPoolExecutor"


@pytest.fixture
def quic_workspace(quic_coverage_workspace):
    """The quic folder of ``tests/helpers/quic_coverage.py``."""
    return quic_coverage_workspace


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


# --- the run's window, on the indexer -------------------------------------------------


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
    """*count* verification harnesses in *root*, each with export lines of its own."""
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
    from tests.helpers.null_pipeline import null_pipeline

    server = MagicMock()
    server.workspace_context = None
    server.initializing = False
    server.indexer = indexer
    server.analysis_pipeline = null_pipeline()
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

    def test_the_interpreters_end_closes_the_window_and_the_phase_reads_idle(
        self, tmp_path, threads, monkeypatch, parse_workers
    ):
        """A pool that may take no more files then ends the run, with none re-read."""
        parse_workers(2)
        ending = "cannot schedule new futures after interpreter shutdown"
        monkeypatch.setattr(_POOL, failing_pool(RuntimeError(ending), takes=2))
        paths = _harnesses(tmp_path, 4)
        parser = _failing_parser()
        indexer = _indexer(tmp_path, parser)
        indexer.index_workspace()

        threads.run()

        parser.parse.assert_not_called()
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


class _RefusedAtTheStart:
    """A process pool that the system does not let anyone make."""

    def __init__(self, **kwargs) -> None:
        raise PermissionError("no process pool here")


class _RefusedForTooFewSemaphores:
    """A process pool that the system has not the means for."""

    def __init__(self, **kwargs) -> None:
        raise NotImplementedError("system provides too few semaphores")


class _RefusedAtTheFirstWorker:
    """A process pool that is made, and whose first worker cannot start."""

    def __init__(self, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> bool:
        return False

    def submit(self, *args):
        raise BlockingIOError("no more processes")

    def shutdown(self, **kwargs) -> None:
        pass


class TestARefusedPool:
    """The system refuses the process pool: the run reads its files one by one."""

    @pytest.fixture(
        params=[
            _RefusedAtTheStart,
            _RefusedForTooFewSemaphores,
            _RefusedAtTheFirstWorker,
            PoolRefusedItsThread,
            PoolRefusedItsQueueThread,
        ]
    )
    def refused(self, request, monkeypatch, parse_workers):
        """Two parse workers, and no pool to run them in."""
        parse_workers(2)
        monkeypatch.setattr(_POOL, request.param)

    def test_the_run_reads_every_file_and_ends_whole(
        self, tmp_path, threads, refused, caplog
    ):
        paths = _harnesses(tmp_path, 4)
        parser = _failing_parser()
        shown, ended = [], []
        indexer = WorkspaceIndexer(
            str(tmp_path),
            parser,
            IncludeResolver(str(tmp_path)),
            progress_callback=lambda done, total, _file: shown.append((done, total)),
            done_callback=lambda: ended.append(indexer.deep_index_window()),
        )
        indexer.index_workspace()

        threads.run()

        window = indexer.deep_index_window()
        assert (window.open, window.reread, window.of) == (False, 4, 4)
        assert window.ended_early is False
        assert window.attempted == frozenset(paths)
        assert sorted(call.args[1] for call in parser.parse.call_args_list) == paths
        assert shown == [(0, 4), (1, 4), (2, 4), (3, 4), (4, 4), (4, 4)]
        # What follows the deep index, the bulk compile and analysis, starts once,
        # after the last file.
        assert ended == [window]
        warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        ending = "reading its 4 files one by one"
        assert len([w for w in warned if w.endswith(ending)]) == 1

    def test_a_shutdown_ends_the_run_at_its_next_file(self, tmp_path, threads, refused):
        _harnesses(tmp_path, 4)
        parser = _failing_parser()
        indexer = _indexer(tmp_path, parser)

        def parse(source, path):
            indexer.request_stop()
            return MagicMock(success=False, ast=None, errors=[])

        parser.parse.side_effect = parse
        indexer.index_workspace()

        threads.run()

        assert parser.parse.call_count == 1
        window = indexer.deep_index_window()
        assert (window.open, window.reread, window.of) == (False, 1, 4)


class TestAPoolThatFailsLate:
    """The pool started, then gave no result for some files: those are read here."""

    _BROKEN = concurrent.futures.process.BrokenProcessPool("a worker died")

    @pytest.fixture
    def index_through(self, tmp_path, threads, monkeypatch, parse_workers):
        """Return a function that indexes four harnesses through a stand-in pool."""

        def _index(pool, parser):
            parse_workers(2)
            monkeypatch.setattr(_POOL, pool)
            paths = _harnesses(tmp_path, 4)
            shown, ended = [], []
            indexer = WorkspaceIndexer(
                str(tmp_path),
                parser,
                IncludeResolver(str(tmp_path)),
                progress_callback=lambda done, total, _: shown.append((done, total)),
                done_callback=lambda: ended.append(indexer.deep_index_window()),
            )
            indexer.index_workspace()
            return indexer, paths, shown, ended

        return _index

    @pytest.mark.parametrize("takes", [None, 3], ids=["its-results", "the-hand-out"])
    def test_a_file_a_broken_pool_did_not_read_is_read_once(
        self, index_through, threads, caplog, takes
    ):
        pool = failing_pool(self._BROKEN, reads=2, takes=takes)
        parser = MagicMock(wraps=IvyParserWrapper())
        indexer, paths, shown, ended = index_through(pool, parser)

        threads.run()

        assert pool.read == paths[:2]
        assert [call.args[1] for call in parser.parse.call_args_list] == paths[2:]
        statuses = indexer.get_deep_index_progress()["file_statuses"]
        assert [p for p in paths if statuses[p].deep_parse_succeeded] == paths
        assert shown == [(0, 4), (1, 4), (2, 4), (3, 4), (4, 4), (4, 4)]
        window = indexer.deep_index_window()
        assert (window.open, window.reread, window.of) == (False, 4, 4)
        assert ended == [window]
        warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        ending = "gave no result for 2 of 4 files; reading them one by one"
        assert len([w for w in warned if w.endswith(ending)]) == 1

    def test_a_shutdown_ends_the_second_reading_at_its_next_file(
        self, index_through, threads
    ):
        parser = _failing_parser()
        pool = failing_pool(self._BROKEN, reads=1)
        indexer, paths, shown, ended = index_through(pool, parser)

        def parse(source, path):
            indexer.request_stop()
            return MagicMock(success=False, ast=None, errors=[])

        parser.parse.side_effect = parse

        threads.run()

        assert parser.parse.call_count == 1
        window = indexer.deep_index_window()
        assert (window.open, window.reread, window.of) == (False, 2, 4)

    def test_a_pool_a_shutdown_broke_is_not_read_after(
        self, index_through, threads, caplog
    ):
        """A shutdown kills the workers, which breaks the pool."""
        parser = _failing_parser()
        broken = failing_pool(self._BROKEN)
        indexer = None

        class _BrokenByTheShutdown(broken):
            def __exit__(self, *exc_info):
                indexer.request_stop()
                return False

        indexer, *_rest = index_through(_BrokenByTheShutdown, parser)

        threads.run()

        parser.parse.assert_not_called()
        assert not [r for r in caplog.records if "one by one" in r.getMessage()]

    @pytest.mark.parametrize(
        "refusal",
        [BlockingIOError("no more processes"), NotImplementedError("no semaphores")],
        ids=["an-OSError", "NotImplementedError"],
    )
    def test_no_waiting_file_is_read_by_a_pool_refused_a_worker(
        self, index_through, threads, refusal
    ):
        """The pool finishes the file it is reading; the run then reads all four."""
        pool = pool_refused_a_later_worker(takes=3, refusal=refusal)
        parser = _failing_parser()
        indexer, paths, shown, _ended = index_through(pool, parser)

        threads.run()

        assert pool.read == paths[:1]
        assert [call.args[1] for call in parser.parse.call_args_list] == paths
        assert shown == [(0, 4), (1, 4), (2, 4), (3, 4), (4, 4), (4, 4)]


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

    def test_an_old_run_writes_no_row_of_the_text_it_parsed(self, tmp_path, threads):
        """The file is rewritten and indexed again while the old run parses it."""
        (path,) = _harnesses(tmp_path, 1)
        ivy, parsed, release = IvyParserWrapper(), threading.Event(), threading.Event()

        def parse(source, filename):
            result = ivy.parse(source, filename)
            parsed.set()
            release.wait(10)
            return result

        parser = MagicMock()
        parser.parse.side_effect = parse
        indexer = _indexer(tmp_path, parser)
        indexer.index_workspace()
        old = _REAL_THREAD(target=threads.run, args=(0,), daemon=True)
        old.start()
        assert parsed.wait(10)

        with open(path, "w") as harness:
            harness.write("#lang ivy1.7\n\ntype t\n\naction b\n\nexport b\n")
        indexer.index_workspace()
        release.set()
        old.join(10)

        assert not old.is_alive()
        graph = indexer.requirement_graph.snapshot()
        assert {(a.name, a.line) for a in graph.actions.values()} == {("b", 4)}
        assert not indexer.lookup_symbol("a")

    def test_a_sidecar_graph_status_reads_building_while_a_reindex_scans(self):
        from ivy_lsp.lsp.ui.status import IndexingState

        server = MagicMock()
        server.initializing = False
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


# --- the readers that wait for it -----------------------------------------------------


def _counting_graph(ctx, graph) -> list:
    """Hand *ctx* *graph* through the two-step; return the list of reads made."""
    reads: list = []

    async def _graph(timeout: float = 0.0):
        reads.append(timeout)
        return graph

    ctx.get_req_graph_or_none = _graph
    return reads


def _window_that_changes_at_the_graph(ctx, graph, ended: str) -> list:
    """Hand *ctx* *graph*, and another window from the moment the graph is read.

    A run that ended early stands ``before`` the read, which a Re-index's open
    window then takes the place of; or it stands ``after`` it, where there was
    no window.

    Returns:
        A list that holds ``True`` once the window has changed.
    """
    files = ["/ws/a.ivy", "/ws/b.ivy"]
    early = _window(files, open_=False, reread=1)
    windows = [early, _window(files)] if ended == "before" else [None, early]
    swapped: list = []

    async def _graph(timeout: float = 0.0):
        swapped.append(True)
        return graph

    ctx.get_req_graph_or_none = _graph
    ctx.get_deep_index_window = lambda: windows[bool(swapped)]
    return swapped


class TestASearch:
    @pytest.mark.asyncio
    async def test_a_search_inside_the_window_is_still_computing(self, tmp_path):
        from tests.helpers.search_tool import registered_search

        ctx = McpServerState(root=str(tmp_path)).build_tool_context()
        reads = _counting_graph(ctx, graph_holding())
        ctx.get_deep_index_window = lambda: _window(
            [tmp_path / "a.ivy", tmp_path / "b.ivy"], reread=1
        )

        result = await registered_search(ctx)(q="hold timer")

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
        from tests.helpers.search_tool import registered_search

        ctx = McpServerState(root=str(tmp_path)).build_tool_context()
        _counting_graph(ctx, graph_holding())
        ctx.get_deep_index_window = lambda: _window(
            [tmp_path / "a.ivy", tmp_path / "b.ivy"], open_=False, reread=1
        )

        result = await registered_search(ctx)(q="hold timer")

        assert "results" in result
        assert result["deep_index_ended_early"] == {"reread": 1, "of": 2}

    @pytest.mark.asyncio
    async def test_a_search_after_a_whole_run_carries_no_note(self, tmp_path):
        from tests.helpers.search_tool import registered_search

        ctx = McpServerState(root=str(tmp_path)).build_tool_context()
        _counting_graph(ctx, graph_holding())
        ctx.get_deep_index_window = lambda: _window(
            [tmp_path / "a.ivy"], open_=False, reread=1
        )

        result = await registered_search(ctx)(q="hold timer")

        assert "results" in result
        assert "deep_index_ended_early" not in result

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ended", ["before", "after"])
    async def test_an_early_end_is_said_on_either_side_of_the_graph(
        self, tmp_path, ended
    ):
        from tests.helpers.search_tool import registered_search

        ctx = McpServerState(root=str(tmp_path)).build_tool_context()
        swapped = _window_that_changes_at_the_graph(ctx, graph_holding(), ended)

        result = await registered_search(ctx)(q="hold timer")

        assert swapped and "results" in result
        assert result["deep_index_ended_early"] == {"reread": 1, "of": 2}


class TestTheScopeMode:
    @pytest.mark.asyncio
    async def test_a_scope_reading_inside_the_window_is_still_computing(self, tmp_path):
        from tests.helpers.scope_analysis import (
            analysed_scope,
            demo_path,
            demo_workspace,
            graph_context,
        )

        root, graph = demo_workspace(tmp_path)
        ctx = graph_context(root, graph)
        ctx.get_deep_index_window = lambda: _window([root / demo_path("zzz_base")])

        data = await analysed_scope(ctx, demo_path("stack_two"))

        _assert_still_computing(data, "ivy_analysis")
        assert "endpoint_mirrors" not in data
        assert "The deep index is still re-reading" in data["message"]
        assert "No test scope was looked up" in data["message"]

    @pytest.mark.asyncio
    async def test_a_scope_reading_after_an_early_end_says_so(self, tmp_path):
        from tests.helpers.scope_analysis import (
            analysed_scope,
            demo_path,
            demo_workspace,
            graph_context,
        )

        root, graph = demo_workspace(tmp_path)
        ctx = graph_context(root, graph)
        ctx.get_deep_index_window = lambda: _window(
            [root / demo_path("zzz_base"), root / demo_path("lone_test")],
            open_=False,
            reread=1,
        )

        data = await analysed_scope(ctx, demo_path("stack_two"))

        assert data["endpoint_mirror_count"] == 2
        assert data["deep_index_ended_early"] == {"reread": 1, "of": 2}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ended", ["before", "after"])
    async def test_an_early_end_is_said_on_either_side_of_the_graph(
        self, tmp_path, ended
    ):
        from tests.helpers.scope_analysis import (
            analysed_scope,
            demo_path,
            demo_workspace,
            graph_context,
        )

        root, graph = demo_workspace(tmp_path)
        ctx = graph_context(root, graph)
        swapped = _window_that_changes_at_the_graph(ctx, graph, ended)

        data = await analysed_scope(ctx, demo_path("stack_two"))

        assert swapped and data["endpoint_mirror_count"] == 2
        assert data["deep_index_ended_early"] == {"reread": 1, "of": 2}


def _with_harness(root):
    """The held test's graph, plus a verification harness not placed as a test."""
    (root / _HARNESS).write_text("#lang ivy1.7\n\naction h\n\nexport h\n")
    return graph_holding(
        quic_test_scope(root, HELD, [HELD, FRAME]),
        quic_test_scope(root, _HARNESS, [_HARNESS], kind="harness"),
    )


class TestCoverage:
    @pytest.mark.asyncio
    async def test_a_test_entry_point_inside_the_window_is_still_computing(
        self, quic_workspace
    ):
        app, ctx = app_with_graph(quic_workspace, held_graph(quic_workspace))
        ctx.get_deep_index_window = lambda: _window([quic_workspace / HELD])

        data = await coverage_mode(app, "stats", HELD)

        _assert_still_computing(data, "ivy_coverage")
        assert "scope_reading" not in data
        assert "which is placed and named as a test" in data["message"]

    @pytest.mark.asyncio
    async def test_a_harness_inside_the_window_is_refused_not_read_as_one_file(
        self, quic_workspace
    ):
        app, ctx = app_with_graph(quic_workspace, _with_harness(quic_workspace))
        ctx.get_deep_index_window = lambda: _window(
            [quic_workspace / HELD, quic_workspace / _HARNESS]
        )

        data = await coverage_mode(app, "stats", _HARNESS)

        _assert_still_computing(data, "ivy_coverage")
        assert "scope_reading" not in data
        assert "which the deep index is re-reading" in data["message"]
        assert _HARNESS in data["message"]

    @pytest.mark.asyncio
    async def test_a_stack_file_and_a_folder_inside_the_window_still_answer(
        self, quic_workspace
    ):
        app, ctx = app_with_graph(quic_workspace, held_graph(quic_workspace))
        ctx.get_deep_index_window = lambda: _window([quic_workspace / HELD])

        one_file = await coverage_mode(app, "stats", FRAME)
        folder = await coverage_mode(app, "stats", STACK)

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
        app, ctx = app_with_graph(quic_workspace, held_graph(quic_workspace))
        ctx.get_deep_index_window = lambda: _window(
            [quic_workspace / HELD, quic_workspace / _HARNESS],
            open_=False,
            reread=1,
        )

        held = await coverage_mode(app, mode, HELD)
        one_file = await coverage_mode(app, mode, FRAME)

        assert held["scope_reading"]["read_as"] == "test_scope"
        assert held["deep_index_ended_early"] == {"reread": 1, "of": 2}
        assert "deep_index_ended_early" not in one_file

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix", "gaps", "diff"])
    @pytest.mark.parametrize("ended", ["before", "after"])
    async def test_an_early_end_is_said_on_either_side_of_the_reading(
        self, quic_workspace, mode, ended
    ):
        """A Re-index starts, or the run ends, between the graph and the note."""
        app, ctx = app_with_graph(quic_workspace, held_graph(quic_workspace))
        files = [quic_workspace / HELD, quic_workspace / _HARNESS]
        early = _window(files, open_=False, reread=1)
        windows = [early, _window(files)] if ended == "before" else [None, early]
        await coverage_mode(app, "stats", HELD)  # the baseline of a diff
        ctx.get_deep_index_window = lambda: windows[0]
        report = ctx.counted_text_report

        def _report_once_the_graph_is_read():
            windows[0] = windows[1]
            return report()

        ctx.counted_text_report = _report_once_the_graph_is_read

        data = await coverage(app, mode=mode, relative_path=HELD)

        assert windows[0] is windows[1]
        assert data["deep_index_ended_early"] == {"reread": 1, "of": 2}


class TestModelInfo:
    @pytest.mark.asyncio
    async def test_the_redirect_inside_the_window_is_pending_and_names_the_deep_index(
        self, tmp_path
    ):
        from tests.helpers.model_info_tool import (
            registered_model_info,
            show_stub,
            shown_model,
        )

        graph = MagicMock()
        ivy_model_info, ctx = registered_model_info(
            tmp_path, AsyncMock(return_value=graph)
        )
        ctx.get_deep_index_window = lambda: _window(
            [tmp_path / "t1.ivy", tmp_path / "t2.ivy", tmp_path / "t3.ivy"],
            reread=2,
        )

        data = await shown_model(ivy_model_info, show_stub())

        assert data["redirect"] == (
            "pending (requirement graph waiting for the deep index, 2 of 3 test "
            "entry points and verification harnesses re-read)"
        )
        assert "redirected_to" not in data
        assert data["success"] is True
        graph.check_target.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_redirect_after_an_early_end_says_so(self, tmp_path):
        from tests.helpers.model_info_tool import (
            registered_model_info,
            show_stub,
            shown_model,
        )

        graph = MagicMock()
        graph.check_target.return_value = None
        ivy_model_info, ctx = registered_model_info(
            tmp_path, AsyncMock(return_value=graph)
        )
        ctx.get_deep_index_window = lambda: _window(
            [tmp_path / "t1.ivy", tmp_path / "t2.ivy"], open_=False, reread=0
        )

        data = await shown_model(ivy_model_info, show_stub())

        assert "redirect" not in data
        assert data["deep_index_ended_early"] == {"reread": 0, "of": 2}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ended", ["before", "after"])
    async def test_an_early_end_is_said_on_either_side_of_the_graph(
        self, tmp_path, ended
    ):
        from tests.helpers.model_info_tool import (
            registered_model_info,
            show_stub,
            shown_model,
        )

        graph = MagicMock()
        graph.check_target.return_value = None
        ivy_model_info, ctx = registered_model_info(
            tmp_path, AsyncMock(return_value=graph)
        )
        swapped = _window_that_changes_at_the_graph(ctx, graph, ended)

        data = await shown_model(ivy_model_info, show_stub())

        assert swapped and "redirect" not in data
        assert data["deep_index_ended_early"] == {"reread": 1, "of": 2}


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
        app, ctx = app_with_graph(quic_workspace, held_graph(quic_workspace))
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
        app, ctx = app_with_graph(quic_workspace, held_graph(quic_workspace))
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
        app, ctx = app_with_graph(quic_workspace, held_graph(quic_workspace))
        ctx.get_deep_index_window = lambda: _window(
            [quic_workspace / HELD, quic_workspace / _HARNESS], open_=False, reread=1
        )

        after = await self._coverage_layer(app)

        assert after["deep_index_ended_early"] == {"reread": 1, "of": 2}
        assert after["partial"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ended", ["before", "after"])
    async def test_an_early_end_is_said_on_either_side_of_the_graph(
        self, quic_workspace, ended
    ):
        graph = held_graph(quic_workspace)
        app, ctx = app_with_graph(quic_workspace, graph)
        swapped = _window_that_changes_at_the_graph(ctx, graph, ended)

        data = await self._coverage_layer(app)

        assert swapped and data["success"] is True
        assert data["deep_index_ended_early"] == {"reread": 1, "of": 2}
