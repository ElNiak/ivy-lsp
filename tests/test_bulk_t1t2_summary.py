"""The T1/T2 bulk summary is one honest structured record (Engine Landing 20)."""

from __future__ import annotations

import inspect
import logging
import os
import tempfile
import threading
from unittest.mock import patch

import pytest
from _silent_handlers import find_silent_broad_handlers

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.core.parsing.parser_session import ParseResult
from ivy_lsp.core.semantic import analysis_pipeline as ap
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.summaries import DEGRADATION_CAUSES
from ivy_lsp.infra.config import reset_config

pytestmark = pytest.mark.unit


class _Parser:
    """Parser stub: per-file-name behaviour, default is a successful parse."""

    def __init__(self, fail=(), raises=()):
        self.fail = set(fail)
        self.raises = set(raises)

    def parse(self, source, filename):
        name = os.path.basename(filename)
        if name in self.raises:
            raise RuntimeError(f"boom {name}")
        return ParseResult(ast=None, errors=[], success=name not in self.fail)


def _pipeline(parser=None):
    return AnalysisPipeline(
        model=SemanticModel(),
        parser_adapter=parser or _Parser(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )


def _write(tmpdir, name, content="type cid\n"):
    path = os.path.join(tmpdir, name)
    with open(path, "w") as fh:
        fh.write(content)
    return path


@pytest.fixture(params=["sequential", "parallel"])
def workers(request, monkeypatch):
    """Run each test on the sequential and the thread-pool path."""
    monkeypatch.setenv(
        "IVY_LSP_BULK_WORKERS", "1" if request.param == "sequential" else "4"
    )
    reset_config()
    yield request.param
    reset_config()


def _files(tmpdir, names):
    """Write *names* plus padding so the parallel path (needs >3 files) is taken."""
    paths = [_write(tmpdir, n) for n in names]
    for i in range(4):
        paths.append(_write(tmpdir, f"pad{i}.ivy"))
    return paths


def test_failed_parse_result_is_error_and_not_t2_completed(workers):
    with tempfile.TemporaryDirectory() as d:
        paths = _files(d, ["bad.ivy"])
        result = _pipeline(_Parser(fail={"bad.ivy"})).run_bulk_t1_t2(paths)

    bad = paths[0]
    assert result.total == 5
    assert result.t1_completed == 5
    assert result.t2_completed == 4
    assert result.failures[bad][0] == "parse_error"
    assert result.failures[bad][1].startswith("T2-parse:")
    assert result.stage_counts() == {"attempted": 5, "succeeded": 4, "failed": 1}


def test_raising_parse_is_parse_error_and_not_t2_completed(workers):
    with tempfile.TemporaryDirectory() as d:
        paths = _files(d, ["boom.ivy"])
        result = _pipeline(_Parser(raises={"boom.ivy"})).run_bulk_t1_t2(paths)

    cause, detail = result.failures[paths[0]]
    assert cause == "parse_error"
    assert "T2-parse:" in detail and "boom boom.ivy" in detail
    assert result.t2_completed == 4


def test_unreadable_file_is_unreadable(workers):
    with tempfile.TemporaryDirectory() as d:
        paths = _files(d, [])
        missing = os.path.join(d, "missing.ivy")
        result = _pipeline().run_bulk_t1_t2([missing] + paths)

    assert result.failures[missing][0] == "unreadable"
    assert result.t1_completed == 4
    assert result.by_cause == {"unreadable": 1}


def test_t1_exception_is_parse_error_with_t1_detail(workers):
    pipeline = _pipeline()
    real = pipeline.run_tier1

    def flaky(source, filepath):
        if filepath.endswith("t1.ivy"):
            raise ValueError("t1 broke")
        return real(source, filepath)

    with tempfile.TemporaryDirectory() as d:
        paths = _files(d, ["t1.ivy"])
        with patch.object(pipeline, "run_tier1", side_effect=flaky):
            result = pipeline.run_bulk_t1_t2(paths)

    cause, detail = result.failures[paths[0]]
    assert cause == "parse_error"
    assert detail.startswith("T1:") and "t1 broke" in detail
    assert result.t1_completed == 4
    # A T1-failed file never counts toward T2, on either path.
    assert result.t2_completed == 4


def test_run_tier2_exception_is_parse_error_with_t2_detail(workers):
    pipeline = _pipeline()
    real = pipeline.run_tier2

    def flaky(source, filepath, **kw):
        if filepath.endswith("t2.ivy"):
            raise ValueError("t2 broke")
        return real(source, filepath, **kw)

    with tempfile.TemporaryDirectory() as d:
        paths = _files(d, ["t2.ivy"])
        with patch.object(pipeline, "run_tier2", side_effect=flaky):
            result = pipeline.run_bulk_t1_t2(paths)

    cause, detail = result.failures[paths[0]]
    assert cause == "parse_error"
    assert detail.startswith("T2:") and "t2 broke" in detail
    assert result.t2_completed == 4


class _RaiseOnceParser:
    """Raises on the first parse of a file, succeeds on every later parse."""

    def __init__(self, name):
        self.name = name
        self.calls = 0

    def parse(self, source, filename):
        if os.path.basename(filename) == self.name:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("first parse boom")
        return ParseResult(ast=None, errors=[], success=True, filename=filename)


def test_parse_raising_once_is_still_a_failure_when_tier2_reparse_succeeds(workers):
    parser = _RaiseOnceParser("once.ivy")
    with tempfile.TemporaryDirectory() as d:
        paths = _files(d, ["once.ivy"])
        result = _pipeline(parser).run_bulk_t1_t2(paths)

    assert parser.calls >= 2  # run_tier2's internal re-parse ran and succeeded
    cause, detail = result.failures[paths[0]]
    assert cause == "parse_error"
    assert detail.startswith("T2-parse:") and "first parse boom" in detail
    assert "; T2:" not in detail
    assert result.t2_completed == 4
    assert result.failed == 1
    assert [fp for fp, _ in result.errors] == [paths[0]]


@pytest.mark.parametrize("mode", ["fail", "raise"])
def test_run_tier2_still_called_for_a_file_whose_parse_failed(workers, mode):
    parser = _Parser(**{"fail" if mode == "fail" else "raises": {"bad.ivy"}})
    pipeline = _pipeline(parser)
    with tempfile.TemporaryDirectory() as d:
        paths = _files(d, ["bad.ivy"])
        with patch.object(pipeline, "run_tier2", wraps=pipeline.run_tier2) as t2:
            pipeline.run_bulk_t1_t2(paths)

    called_for = [c.args[1] for c in t2.call_args_list]
    assert paths[0] in called_for  # RFC-only fallback preserved
    assert sorted(called_for) == sorted(paths)


def test_file_failing_parse_and_tier2_counts_once_with_joined_details(workers):
    pipeline = _pipeline(_Parser(raises={"both.ivy"}))
    real = pipeline.run_tier2

    def flaky(source, filepath, **kw):
        if filepath.endswith("both.ivy"):
            raise ValueError("t2 broke")
        return real(source, filepath, **kw)

    with tempfile.TemporaryDirectory() as d:
        paths = _files(d, ["both.ivy", "ok.ivy"])
        with patch.object(pipeline, "run_tier2", side_effect=flaky):
            result = pipeline.run_bulk_t1_t2(paths)

    cause, detail = result.failures[paths[0]]
    assert cause == "parse_error"
    assert detail.startswith("T2-parse:") and "; T2: " in detail
    assert result.failed == 1
    assert result.failed == sum(result.by_cause.values())
    assert len(result.errors) == 1


def test_by_cause_uses_only_the_closed_vocabulary(workers):
    with tempfile.TemporaryDirectory() as d:
        paths = _files(d, ["bad.ivy"])
        missing = os.path.join(d, "missing.ivy")
        result = _pipeline(_Parser(fail={"bad.ivy"})).run_bulk_t1_t2(paths + [missing])

    assert set(result.by_cause) <= set(DEGRADATION_CAUSES)
    assert result.by_cause == {"parse_error": 1, "unreadable": 1}
    assert result.failed == sum(result.by_cause.values()) == 2


def test_cancelled_run_reports_attempted_below_total():
    cancel = threading.Event()
    cancel.set()
    with tempfile.TemporaryDirectory() as d:
        paths = [_write(d, f"f{i}.ivy") for i in range(3)]
        result = _pipeline().run_bulk_t1_t2(paths, cancel_event=cancel)

    assert result.cancelled is True
    assert result.stage_counts() == {"attempted": 0, "succeeded": 0, "failed": 0}


def test_stage_counts_all_succeeded():
    with tempfile.TemporaryDirectory() as d:
        paths = [_write(d, "a.ivy"), _write(d, "b.ivy")]
        result = _pipeline().run_bulk_t1_t2(paths)

    assert result.stage_counts() == {"attempted": 2, "succeeded": 2, "failed": 0}
    assert result.errors == []


# -- the one record ---------------------------------------------------------


def _capture_bulk_record(pipeline, paths, **kw):
    calls = []
    real = ap.log_phase

    def spy(logger, **kwargs):
        if (
            kwargs.get("phase") == "bulk"
            and kwargs["category"] == ap.LogCategory.MILESTONE
        ):
            calls.append(kwargs)
        return real(logger, **kwargs)

    with patch.object(ap, "log_phase", side_effect=spy):
        result = pipeline.run_bulk_t1_t2(paths, **kw)
    return result, calls


def test_exactly_one_milestone_record_message_rendered_from_data(caplog):
    with tempfile.TemporaryDirectory() as d:
        paths = [_write(d, "a.ivy"), _write(d, "bad.ivy")]
        pipeline = _pipeline(_Parser(fail={"bad.ivy"}))
        with caplog.at_level(logging.DEBUG, logger=ap.logger.name):
            _, calls = _capture_bulk_record(pipeline, paths)

    assert len(calls) == 1
    rec = calls[0]
    data = rec["data"]
    for key in (
        "attempted",
        "succeeded",
        "failed",
        "by_cause",
        "duration_s",
        "cancelled",
    ):
        assert key in data
    assert (data["total"], data["t1_completed"], data["t2_completed"]) == (2, 2, 1)
    assert data["t2_total"] == 2
    assert data["by_cause"] == {"parse_error": 1}
    assert isinstance(data["duration_s"], float)
    assert rec["message"] == (
        "Bulk analysis finished: T1 2/2, T2 1/2, 1 errors, cancelled=False"
    )
    assert rec["message"] == ap.render_bulk_summary(data)
    assert rec["level"] == logging.WARNING
    # The old free-text duplicate is gone.
    assert not [
        r for r in caplog.records if r.getMessage().startswith("Bulk analysis:")
    ]


def test_record_is_info_when_nothing_failed():
    with tempfile.TemporaryDirectory() as d:
        paths = [_write(d, "a.ivy"), _write(d, "b.ivy")]
        _, calls = _capture_bulk_record(_pipeline(), paths)

    assert calls[0]["level"] == logging.INFO
    assert calls[0]["message"] == (
        "Bulk analysis finished: T1 2/2, T2 2/2, 0 errors, cancelled=False"
    )


def test_a_clean_pass_counts_t2_over_the_files_in_a_test_scope():
    """Files outside every test scope get no T2, and are not counted as missing it."""
    with tempfile.TemporaryDirectory() as d:
        scoped = [_write(d, "in0.ivy"), _write(d, "in1.ivy")]
        unscoped = [_write(d, "out0.ivy"), _write(d, "out1.ivy")]
        graph = ScopedRequirementModel()
        for test_file in scoped:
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
        pipeline = AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=_Parser(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
            graph_provider=lambda: graph,
        )
        result, calls = _capture_bulk_record(pipeline, scoped + unscoped)

    data = calls[0]["data"]
    assert (data["total"], data["t2_total"], data["t2_completed"]) == (4, 2, 2)
    assert result.t2_total == 2
    assert calls[0]["level"] == logging.INFO
    assert calls[0]["message"] == (
        "Bulk analysis finished: T1 4/4, T2 2/2, 0 errors, cancelled=False"
    )


def test_t2_not_requested_renders_not_attempted():
    with tempfile.TemporaryDirectory() as d:
        paths = [_write(d, "a.ivy")]
        _, calls = _capture_bulk_record(_pipeline(), paths, include_t2=False)

    assert calls[0]["data"]["t2_total"] == 0
    assert calls[0]["message"] == (
        "Bulk analysis finished: T1 1/1, T2 not attempted, 0 errors, cancelled=False"
    )


def test_each_failure_logs_a_debug_line(caplog):
    with tempfile.TemporaryDirectory() as d:
        paths = [_write(d, "bad.ivy")]
        pipeline = _pipeline(_Parser(fail={"bad.ivy"}))
        with caplog.at_level(logging.DEBUG, logger=ap.logger.name):
            pipeline.run_bulk_t1_t2(paths)

    lines = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.DEBUG and "Bulk T1/T2 failed for" in r.getMessage()
    ]
    assert len(lines) == 1
    assert "parse_error" in lines[0] and "bad.ivy" in lines[0]


# -- orchestrator duplicate is gone ----------------------------------------


def test_orchestrator_no_longer_emits_the_duplicate_summary():
    from ivy_lsp.lsp import bulk_orchestrator as bo

    src = inspect.getsource(bo)
    assert "Bulk analysis complete" not in src
    # Only the DIAGNOSTIC "disabled" line still names bulk_t1t2.
    assert src.count('"bulk_t1t2"') == 1


def test_orchestrator_still_emits_disabled_diagnostic():
    from ivy_lsp.infra.observability import LogCategory
    from ivy_lsp.lsp import bulk_orchestrator as bo
    from ivy_lsp.lsp.server import IvyLanguageServer

    server = IvyLanguageServer.__new__(IvyLanguageServer)
    with (
        patch.dict(os.environ, {"IVY_LSP_BULK_ANALYSIS": "0"}),
        patch.object(bo, "slog") as slog,
        patch.object(server, "_start_bulk_compilation_via_pipeline"),
    ):
        reset_config()
        server._start_bulk_analysis()
    reset_config()

    (call,) = slog.info.call_args_list
    event = call.kwargs["extra"]["event"]
    assert "disabled" in call.args[0]
    assert (event.category, event.phase) == (LogCategory.DIAGNOSTIC, "bulk_t1t2")


@pytest.mark.parametrize(
    "modpath",
    [
        "ivy_lsp/core/semantic/analysis_pipeline.py",
        "ivy_lsp/lsp/bulk_orchestrator.py",
        "ivy_lsp/core/semantic/summaries.py",
    ],
)
def test_touched_files_have_no_silent_broad_handlers(modpath):
    root = os.path.join(os.path.dirname(__file__), "..")
    assert find_silent_broad_handlers(os.path.join(root, modpath)) == []
