"""A Language Server start compiles each active test once, in the bulk run.

The deep index parses the active entry points and runs their Tier 1 and Tier 2
inline; it submits no compile. Its done-callback starts the bulk compile on a
worker of its own, beside the bulk analysis, on every start-up path. Only
``bulk_compile``, a shutdown, and a layered workspace with no workspace selected
keep it from compiling; that last server records the compile skipped.
"""

from __future__ import annotations

import inspect
import logging
import os
import threading
from typing import List
from unittest.mock import MagicMock, patch

import pytest
from _silent_handlers import find_silent_broad_handlers

from ivy_lsp.core.indexer import deep_indexer
from ivy_lsp.core.indexer.parallel_indexer import WorkerResult
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline, BulkAnalysisResult
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp import bulk_orchestrator
from tests.test_bulk_t3_summary import _bulk_server
from tests.test_workspace_indexer_scoping import _make_indexer, _make_parse_result

pytestmark = pytest.mark.unit

WAIT = 5.0  # seconds: the bound on every wait in this file
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
    """``_bulk_server`` whose two files are the active entry points, with a manager."""
    server = _bulk_server(tmp_path, **kwargs)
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


def _deep_index(path: str, indexer, files: List[str]) -> None:
    if path == "serial":
        indexer._deep_index_serial(files)
        return
    with patch("ivy_lsp.core.indexer.parallel_indexer.ParallelDeepIndexer") as made:
        made.return_value.parse_files.return_value = {
            f: WorkerResult(filepath=f, success=True, symbols=[]) for f in files
        }
        indexer._deep_index_parallel(files, num_workers=2)


@pytest.mark.parametrize("path", ["serial", "parallel"])
def test_the_deep_index_runs_tier_1_and_2_and_submits_no_compile(tmp_path, path):
    files = []
    for i in range(4):
        test_file = tmp_path / f"t{i}_test.ivy"
        test_file.write_text(f"type t{i}\nexport quic_send_event\n")
        files.append(str(test_file))
    indexer, parser, _ = _make_indexer(str(tmp_path))
    parsed = _make_parse_result(success=True, ast=MagicMock())
    parsed.errors = []
    parser.parse.return_value = parsed
    pipeline = MagicMock()
    indexer.set_analysis_pipeline(pipeline)

    _deep_index(path, indexer, files)

    assert sorted(c.args[1] for c in pipeline.run_tier1.call_args_list) == files
    assert sorted(c.args[1] for c in pipeline.run_tier2.call_args_list) == files
    pipeline.run_tier3_background.assert_not_called()


def test_the_on_save_compile_takes_no_state_switch():
    parameters = inspect.signature(AnalysisPipeline.run_tier3_background).parameters
    assert list(parameters) == ["self", "source", "filepath"]


def test_the_deep_indexer_has_no_silent_broad_handler():
    path = os.path.join(_ROOT, "ivy_lsp/core/indexer/deep_indexer.py")
    assert find_silent_broad_handlers(path, strict_debug=True) == []


def test_a_deep_parse_that_raises_warns_with_its_file(tmp_path, caplog):
    test_file = tmp_path / "broken_test.ivy"
    test_file.write_text("type t\n")
    indexer, parser, _ = _make_indexer(str(tmp_path))
    parser.parse.side_effect = RuntimeError("parser crashed")

    with caplog.at_level(logging.DEBUG, logger=deep_indexer.logger.name):
        indexer._deep_index_serial([str(test_file)])

    (record,) = [r for r in caplog.records if "Deep index parse" in r.getMessage()]
    assert record.levelno == logging.WARNING
    assert str(test_file) in record.getMessage()
    assert record.exc_info is not None


# -- the bulk compile starts from the deep index's done-callback -------------


def test_the_bulk_compile_starts_while_the_bulk_analysis_runs(tmp_path):
    server, files = _start_up_server(tmp_path, from_cache=False)
    server.loop = None  # no event loop: each worker is a daemon thread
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

    compile_run.assert_called_once()
    assert sorted(compile_run.call_args.args[0]) == files


def test_no_bulk_compile_starts_when_it_is_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("IVY_LSP_BULK_COMPILE", "0")
    reset_config()
    server, _ = _start_up_server(tmp_path, from_cache=False)

    with patch.object(server._analysis_pipeline, "run_bulk_tier3") as compile_run:
        server._start_bulk_analysis()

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
