"""A Language Server start compiles each active test once, in the bulk run.

The deep index parses the active entry points and runs their Tier 1 and Tier 2
inline; it submits no compile. Its done-callback starts the bulk compile on a
worker of its own, beside the bulk analysis, on every start-up path. Only
``bulk_compile``, a shutdown, and a layered workspace with no workspace selected
keep it from compiling; that last server records the compile skipped.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import List
from unittest.mock import DEFAULT, MagicMock, patch

import pytest

from ivy_lsp.core.indexer import deep_indexer
from ivy_lsp.core.indexer.parallel_indexer import WorkerResult
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline, BulkAnalysisResult
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability.core import (
    add_wait,
    use_context_copying_default_executor,
    waits_scope,
)
from ivy_lsp.lsp import bulk_orchestrator
from tests.helpers.bulk_server import bulk_language_server
from tests.helpers.deep_index import index_to_the_end
from tests.helpers.mocked_indexer import make_mocked_indexer, mock_parse_result

pytestmark = pytest.mark.unit

WAIT = 5.0  # seconds: the bound on every wait in this file
_WORKERS = ("ivy-bulk-analysis", "ivy-bulk-compile")


def _scoped_graph(files: List[str]):
    """A requirement graph holding one test scope per file."""
    from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope

    graph = ScopedRequirementModel()
    for test_file in files:
        graph.register_test_scope(
            TestScope(
                test_file=test_file,
                include_closure=frozenset([test_file]),
                exported_actions=frozenset(),
                imported_actions=frozenset(),
                tester_role="client",
                kind="entry_point",
            )
        )
    return graph


def _start_up_server(tmp_path, **kwargs):
    """A bulk server whose two files are the active entry points, with a manager."""
    server = bulk_language_server(tmp_path, **kwargs)
    files = server._indexer.covered_files()
    server._indexer.requirement_graph = _scoped_graph(files)
    server._indexer.active_entry_points = lambda: list(files)
    server._compiler_manager = object()
    return server, files


def _join_workers() -> None:
    for thread in threading.enumerate():
        if thread.name in _WORKERS:
            thread.join(WAIT)


# -- the deep index submits no compile ---------------------------------------


@pytest.mark.parametrize("path", ["serial", "parallel"])
def test_the_deep_index_runs_tier_1_and_2_and_submits_no_compile(
    tmp_path, path, parse_workers
):
    parse_workers({"serial": 1, "parallel": 2}[path])
    files = []
    for i in range(4):
        test_file = tmp_path / f"t{i}_test.ivy"
        test_file.write_text(f"type t{i}\nexport quic_send_event\n")
        files.append(str(test_file))
    indexer, parser, resolver = make_mocked_indexer(str(tmp_path))
    resolver.find_all_ivy_files.return_value = files
    parsed = mock_parse_result(success=True, ast=MagicMock())
    parsed.errors = []
    parser.parse.return_value = parsed
    pipeline = MagicMock()
    indexer.set_analysis_pipeline(pipeline)

    with patch("ivy_lsp.core.indexer.parallel_indexer.ParallelDeepIndexer") as made:
        made.return_value.parse_files.return_value = {
            f: WorkerResult(filepath=f, success=True, symbols=[]) for f in files
        }
        index_to_the_end(indexer)

    assert made.called == (path == "parallel")
    assert sorted(c.args[1] for c in pipeline.run_tier1.call_args_list) == files
    assert sorted(c.args[1] for c in pipeline.run_tier2.call_args_list) == files
    pipeline.run_tier3_background.assert_not_called()


def test_the_on_save_compile_takes_no_state_switch():
    parameters = inspect.signature(AnalysisPipeline.run_tier3_background).parameters
    assert list(parameters) == ["self", "source", "filepath"]


def test_a_deep_parse_that_raises_warns_with_its_file(tmp_path, caplog):
    test_file = tmp_path / "broken_test.ivy"
    test_file.write_text("type t\nexport quic_send_event\n")
    indexer, parser, resolver = make_mocked_indexer(str(tmp_path))
    resolver.find_all_ivy_files.return_value = [str(test_file)]
    parser.parse.side_effect = RuntimeError("parser crashed")

    with caplog.at_level(logging.DEBUG, logger=deep_indexer.logger.name):
        index_to_the_end(indexer)

    (record,) = [r for r in caplog.records if "Deep index parse" in r.getMessage()]
    assert record.levelno == logging.WARNING
    assert str(test_file) in record.getMessage()
    assert record.exc_info is not None


# -- the bulk compile starts from the deep index's done-callback -------------


def test_the_bulk_compile_starts_while_the_bulk_analysis_runs(tmp_path):
    server, files = _start_up_server(tmp_path, from_cache=False)
    pipeline = server._analysis_pipeline
    analysing = threading.Event()
    release = threading.Event()
    returned = threading.Event()
    compiling = threading.Event()

    def blocked_analysis(**_kwargs):
        analysing.set()
        try:
            assert release.wait(WAIT), "the bulk analysis was never released"
            return BulkAnalysisResult()
        finally:
            returned.set()

    with (
        patch.object(pipeline, "run_bulk_t1_t2", side_effect=blocked_analysis),
        patch.object(
            pipeline, "run_bulk_tier3", side_effect=lambda *a, **k: compiling.set()
        ) as compile_run,
    ):
        server._start_bulk_analysis()
        try:
            assert analysing.wait(WAIT), "the bulk analysis never started"
            assert compiling.wait(
                WAIT
            ), "the bulk compile did not start while the bulk analysis ran"
            assert not returned.is_set()
        finally:
            release.set()
            _join_workers()

    compile_run.assert_called_once()
    assert sorted(compile_run.call_args.args[0]) == files


@pytest.mark.parametrize(
    "from_cache, status, bulk_analysis",
    [
        (False, "fresh", "1"),
        (False, "fresh", "0"),
        (True, "fresh", "1"),
        (True, "stale", "1"),
    ],
    ids=[
        "after-the-bulk-analysis",
        "bulk-analysis-disabled",
        "cached-model-fresh",
        "all-hash-clean",
    ],
)
def test_the_bulk_compile_starts_on_every_start_up_path(
    tmp_path, monkeypatch, from_cache, status, bulk_analysis
):
    monkeypatch.setenv("IVY_LSP_BULK_ANALYSIS", bulk_analysis)
    reset_config()
    server, files = _start_up_server(tmp_path, from_cache=from_cache, status=status)

    with patch.object(server._analysis_pipeline, "run_bulk_tier3") as compile_run:
        server._start_bulk_analysis()
        _join_workers()

    compile_run.assert_called_once()
    assert sorted(compile_run.call_args.args[0]) == files


def test_no_bulk_compile_starts_when_it_is_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("IVY_LSP_BULK_COMPILE", "0")
    reset_config()
    server, _ = _start_up_server(tmp_path, from_cache=False)

    with patch.object(server._analysis_pipeline, "run_bulk_tier3") as compile_run:
        server._start_bulk_analysis()
        _join_workers()

    compile_run.assert_not_called()


def test_an_error_before_the_bulk_compile_submits_is_logged(tmp_path, caplog):
    """The compile's worker has no caller to report to, so the log gets it."""
    server, _ = _start_up_server(tmp_path, from_cache=False)

    def unavailable():
        raise RuntimeError("entry points unavailable")

    server._indexer.active_entry_points = unavailable
    with (
        caplog.at_level(logging.DEBUG, logger=bulk_orchestrator.logger.name),
        patch.object(server._analysis_pipeline, "run_bulk_tier3") as compile_run,
    ):
        server._start_bulk_compilation_via_pipeline()

    compile_run.assert_not_called()
    (record,) = [
        r for r in caplog.records if r.getMessage() == "Bulk compilation failed"
    ]
    assert record.levelno >= logging.ERROR
    assert record.exc_info is not None
    assert "entry points unavailable" in str(record.exc_info[1])


def test_no_bulk_compile_starts_after_shutdown(tmp_path):
    """The done-callback also fires after a deep index that a shutdown stopped."""
    server, _ = _start_up_server(tmp_path, from_cache=False)
    server._shutdown_event.set()

    with patch.object(server._analysis_pipeline, "run_bulk_tier3") as compile_run:
        server._start_bulk_compilation_via_pipeline()

    compile_run.assert_not_called()


# -- where a start-up worker runs, and how a stop ends it --------------------


def test_the_workers_run_on_the_event_loops_executor_while_it_runs(tmp_path):
    server, _ = _start_up_server(tmp_path, from_cache=False)
    pipeline = server._analysis_pipeline
    ran_on = {}
    all_ran = threading.Event()

    def note(name):
        ran_on[name] = threading.current_thread().name
        if len(ran_on) == 3:
            all_ran.set()

    def tier_1_and_2(*_args, sweep=False, **_kwargs):
        note("sweep" if sweep else "analysis")
        return BulkAnalysisResult()

    async def serve():
        server.event_loop = asyncio.get_running_loop()
        server.event_loop.set_default_executor(
            ThreadPoolExecutor(thread_name_prefix="shared")
        )
        # The deep index and a set-up handler start the workers off the loop.
        await asyncio.to_thread(server.start_tier1_sweep)
        await asyncio.to_thread(server._start_bulk_analysis)
        await asyncio.to_thread(all_ran.wait, WAIT)

    with (
        patch.object(pipeline, "run_bulk_t1_t2", side_effect=tier_1_and_2),
        patch.object(
            pipeline, "run_bulk_tier3", side_effect=lambda *a, **k: note("compile")
        ),
    ):
        asyncio.run(serve())

    assert set(ran_on) == {"sweep", "analysis", "compile"}
    assert {name.split("_")[0] for name in ran_on.values()} == {"shared"}, ran_on


def test_a_worker_started_as_the_loop_closes_runs_on_a_daemon_thread(tmp_path):
    server, _ = _start_up_server(tmp_path, from_cache=False)
    pipeline = server._analysis_pipeline
    handed_over = []

    def closed(work, _loop):
        handed_over.append(work)
        raise RuntimeError("Event loop is closed")

    async def serve():
        server.event_loop = asyncio.get_running_loop()
        await asyncio.to_thread(server._start_bulk_analysis)

    with (
        patch.object(
            bulk_orchestrator.asyncio, "run_coroutine_threadsafe", side_effect=closed
        ),
        patch.object(pipeline, "run_bulk_tier3") as compile_run,
    ):
        asyncio.run(serve())
        _join_workers()

    compile_run.assert_called_once()
    states = [inspect.getcoroutinestate(work) for work in handed_over]
    assert states == [inspect.CORO_CLOSED] * 2


def test_a_worker_runs_on_a_daemon_thread_when_the_loop_does_not_run(tmp_path):
    """A loop that is set but does not run would keep the worker for ever."""
    server, _ = _start_up_server(tmp_path, from_cache=False)
    server.event_loop = asyncio.new_event_loop()
    daemon = []

    def compile_here(*_args, **_kwargs):
        daemon.append(threading.current_thread().daemon)
        return DEFAULT

    try:
        with patch.object(
            server._analysis_pipeline, "run_bulk_tier3", side_effect=compile_here
        ) as compile_run:
            server._start_bulk_analysis()
            _join_workers()
    finally:
        server.event_loop.close()

    compile_run.assert_called_once()
    assert daemon == [True]


def test_a_worker_handed_over_after_the_executor_shut_down_is_dropped(tmp_path, caplog):
    """The deep index can end while the loop does: that is no failure to log."""
    server, _ = _start_up_server(tmp_path, from_cache=False)

    async def serve():
        server.event_loop = asyncio.get_running_loop()
        await server.event_loop.shutdown_default_executor()
        server._start_bulk_analysis()
        await asyncio.sleep(0)  # the hand-over queues the workers' tasks
        await asyncio.gather(*asyncio.all_tasks() - {asyncio.current_task()})

    with (
        caplog.at_level(logging.WARNING),
        patch.object(server._analysis_pipeline, "run_bulk_tier3") as compile_run,
    ):
        asyncio.run(serve())
        _join_workers()

    compile_run.assert_not_called()
    assert [r for r in caplog.records if r.name == bulk_orchestrator.logger.name] == []


def test_the_end_of_the_event_loop_stops_the_running_workers(tmp_path):
    """A client that closes stdin sends no ``shutdown``, and the loop just ends.

    asyncio waits for the default executor's threads then, so a worker that is
    not told to stop would keep the server alive until its work is done. One that
    is told to stop still keeps it alive until the step in hand is done.
    """
    server, _ = _start_up_server(tmp_path, from_cache=False)
    pipeline = server._analysis_pipeline
    both_run = threading.Barrier(3)
    told_to_stop = []
    tasks = set()

    def until_cancelled(*_args, cancel_event, **_kwargs):
        both_run.wait(WAIT)
        told_to_stop.append(cancel_event.wait(WAIT))
        return BulkAnalysisResult()

    async def serve():
        server.event_loop = asyncio.get_running_loop()
        await asyncio.to_thread(server._start_bulk_analysis)
        await asyncio.to_thread(both_run.wait, WAIT)
        tasks.update(asyncio.all_tasks() - {asyncio.current_task()})

    with (
        patch.object(pipeline, "run_bulk_t1_t2", side_effect=until_cancelled),
        patch.object(pipeline, "run_bulk_tier3", side_effect=until_cancelled),
    ):
        asyncio.run(serve())

    assert told_to_stop == [True, True]
    assert server._shutdown_event.is_set()
    assert [task.cancelled() for task in tasks] == [True, True]


def test_a_workers_waits_are_not_the_requests_that_started_it(tmp_path):
    server, _ = _start_up_server(tmp_path, from_cache=False)
    ran = threading.Event()

    def sweep(*_args, **_kwargs):
        add_wait("parser_lock_ms", 7.0)
        ran.set()
        return BulkAnalysisResult()

    async def serve():
        server.event_loop = asyncio.get_running_loop()
        use_context_copying_default_executor(server.event_loop)
        with waits_scope() as waits:
            server.start_tier1_sweep()
        await asyncio.to_thread(ran.wait, WAIT)
        return waits

    with patch.object(server._analysis_pipeline, "run_bulk_t1_t2", side_effect=sweep):
        waits = asyncio.run(serve())

    assert ran.is_set()
    assert (waits.parser_lock_ms, waits.executor_ms) == (0.0, 0.0)


def test_a_worker_that_raises_on_the_executor_is_logged(tmp_path, caplog):
    server, _ = _start_up_server(tmp_path, from_cache=False)
    raised = threading.Event()

    def fail():
        raised.set()
        raise RuntimeError("no compile today")

    async def serve():
        server.event_loop = asyncio.get_running_loop()
        await asyncio.to_thread(server._start_bulk_analysis)
        await asyncio.to_thread(raised.wait, WAIT)
        others = asyncio.all_tasks() - {asyncio.current_task()}
        await asyncio.gather(*others)

    with (
        caplog.at_level(logging.ERROR, logger=bulk_orchestrator.logger.name),
        patch.object(server, "_start_bulk_compilation_via_pipeline", fail),
    ):
        asyncio.run(serve())

    (record,) = [r for r in caplog.records if "ivy-bulk-compile" in r.getMessage()]
    assert "no compile today" in str(record.exc_info[1])
