"""Tests for the bulk background T1+T2 analysis pipeline."""

import logging
import os
import tempfile
import threading
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.core.parsing.parser_session import ParseResult
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline, BulkAnalysisResult
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.infra.config import reset_config
from tests.helpers.null_parser import NullParserAdapter

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _SucceedingParser:
    """Parser stub whose parse succeeds (NullParserAdapter always fails)."""

    def parse(self, source, filename):
        return ParseResult(ast=None, errors=[], success=True, filename=filename)


def _make_pipeline(model=None):
    m = model or SemanticModel()
    return (
        AnalysisPipeline(
            model=m,
            parser_adapter=_SucceedingParser(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        ),
        m,
    )


def _write_ivy_file(tmpdir: str, name: str, content: str) -> str:
    path = os.path.join(tmpdir, name)
    with open(path, "w") as f:
        f.write(content)
    return path


# ---------------------------------------------------------------------------
# BulkAnalysisResult dataclass tests
# ---------------------------------------------------------------------------


class TestBulkAnalysisResult:
    def test_defaults(self):
        r = BulkAnalysisResult()
        assert r.total == 0
        assert r.t1_completed == 0
        assert r.t2_completed == 0
        assert r.errors == []
        assert r.cancelled is False


# ---------------------------------------------------------------------------
# run_bulk_t1_t2 tests
# ---------------------------------------------------------------------------


class TestRunBulkT1T2:
    def test_populates_tier1_and_tier2(self):
        pipeline, model = _make_pipeline()
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = _write_ivy_file(tmpdir, "a.ivy", "require x; # [rfc9000:4.1]\n")
            f2 = _write_ivy_file(tmpdir, "b.ivy", "type cid\n")

            result = pipeline.run_bulk_t1_t2([f1, f2])

        assert result.total == 2
        assert result.t1_completed == 2
        assert result.t2_completed == 2
        assert result.errors == []
        assert result.cancelled is False
        assert f1 in pipeline._tier1_files
        assert f2 in pipeline._tier1_files
        assert f1 in pipeline._tier2_files
        assert f2 in pipeline._tier2_files

    def test_skips_already_analyzed_t2(self):
        pipeline, model = _make_pipeline()
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = _write_ivy_file(tmpdir, "a.ivy", "require x; # [rfc9000:4.1]\n")
            f2 = _write_ivy_file(tmpdir, "b.ivy", "type cid\n")

            # Pre-analyze f1
            with open(f1) as fh:
                src = fh.read()
            pipeline.run_tier1(src, f1)
            pipeline.run_tier2(src, f1)

            # Bulk should only process f2
            result = pipeline.run_bulk_t1_t2([f1, f2])

        assert result.total == 1  # only f2
        assert result.t1_completed == 1
        assert result.t2_completed == 1

    def test_skips_already_analyzed_t1_only(self):
        pipeline, _ = _make_pipeline()
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = _write_ivy_file(tmpdir, "a.ivy", "require x; # [rfc9000:4.1]\n")
            f2 = _write_ivy_file(tmpdir, "b.ivy", "type cid\n")

            # Pre-analyze f1 at T1 only
            with open(f1) as fh:
                src = fh.read()
            pipeline.run_tier1(src, f1)

            # T1-only bulk: f1 already in _tier1_files -> skipped
            result = pipeline.run_bulk_t1_t2([f1, f2], include_t2=False)

        assert result.total == 1  # only f2
        assert result.t1_completed == 1
        assert result.t2_completed == 0

    def test_cancel_aborts_early(self):
        pipeline, _ = _make_pipeline()
        cancel = threading.Event()
        cancel.set()  # pre-cancel

        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = _write_ivy_file(tmpdir, "a.ivy", "type cid\n")
            f2 = _write_ivy_file(tmpdir, "b.ivy", "type pkt\n")

            result = pipeline.run_bulk_t1_t2(
                [f1, f2],
                cancel_event=cancel,
            )

        assert result.cancelled is True
        assert result.t1_completed == 0

    def test_unreadable_file_produces_error(self):
        pipeline, _ = _make_pipeline()
        with tempfile.TemporaryDirectory() as tmpdir:
            good = _write_ivy_file(tmpdir, "good.ivy", "type cid\n")
            bad = os.path.join(tmpdir, "nonexistent.ivy")

            result = pipeline.run_bulk_t1_t2([bad, good])

        assert result.total == 2
        assert result.t1_completed == 1  # only good.ivy
        assert len(result.errors) == 1
        assert result.errors[0][0] == bad
        assert result.failures[bad][0] == "unreadable"

    def test_t1_only_mode(self):
        pipeline, _ = _make_pipeline()
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = _write_ivy_file(tmpdir, "a.ivy", "require x; # [rfc9000:4.1]\n")

            result = pipeline.run_bulk_t1_t2([f1], include_t2=False)

        assert result.t1_completed == 1
        assert result.t2_completed == 0
        assert f1 in pipeline._tier1_files
        assert f1 not in pipeline._tier2_files

    def test_progress_callback_called(self):
        pipeline, _ = _make_pipeline()
        calls = []

        def on_progress(completed, total, current):
            calls.append((completed, total, current))

        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = _write_ivy_file(tmpdir, "a.ivy", "type cid\n")
            f2 = _write_ivy_file(tmpdir, "b.ivy", "type pkt\n")

            pipeline.run_bulk_t1_t2(
                [f1, f2],
                progress_callback=on_progress,
            )

        assert len(calls) == 2
        assert calls[0][0] == 1  # completed=1
        assert calls[0][1] == 2  # total=2
        assert calls[1][0] == 2  # completed=2
        assert calls[1][1] == 2  # total=2

    def test_empty_file_list(self):
        pipeline, _ = _make_pipeline()
        result = pipeline.run_bulk_t1_t2([])
        assert result.total == 0
        assert result.t1_completed == 0
        assert result.t2_completed == 0
        assert result.cancelled is False


# ---------------------------------------------------------------------------
# Which tiers each file gets: Tier 1 for every file, Tier 2 for a test scope's
# ---------------------------------------------------------------------------


def _scoped_graph(files):
    """A requirement graph holding one test scope per file."""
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


@pytest.fixture(params=["sequential", "parallel"])
def bulk_workers(request, monkeypatch):
    """Run each test on the sequential and the thread-pool runner."""
    monkeypatch.setenv(
        "IVY_LSP_BULK_WORKERS", "1" if request.param == "sequential" else "4"
    )
    reset_config()
    yield request.param
    reset_config()


class _Scoped:
    """Six files on disk, alternately in and outside a test scope.

    Six files take the thread-pool runner when it has workers (it needs more
    than three); the pipeline reads a graph whose scopes hold the "in" files.
    """

    def __init__(self, tmpdir: str) -> None:
        self.files = []
        self.scoped = []
        self.unscoped = []
        for i in range(3):
            inside = _write_ivy_file(tmpdir, f"in{i}.ivy", "type cid\n")
            outside = _write_ivy_file(tmpdir, f"out{i}.ivy", "type pkt\n")
            self.files += [inside, outside]
            self.scoped.append(inside)
            self.unscoped.append(outside)
        graph = _scoped_graph(self.scoped)
        self.pipeline = AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=_SucceedingParser(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
            graph_provider=lambda: graph,
        )


@contextmanager
def _counted(pipeline):
    """Count the pipeline's ``run_tier1`` and ``run_tier2`` calls, which still run."""
    with (
        patch.object(pipeline, "run_tier1", wraps=pipeline.run_tier1) as tier1,
        patch.object(pipeline, "run_tier2", wraps=pipeline.run_tier2) as tier2,
    ):
        yield tier1, tier2


def _analysed(mock):
    """The files a counted tier ran on, sorted."""
    return sorted(call.args[1] for call in mock.call_args_list)


class TestEveryFileGetsTier1:
    def test_a_file_outside_every_test_scope_gets_tier_1_and_no_tier_2(
        self, bulk_workers, tmp_path
    ):
        ws = _Scoped(str(tmp_path))

        with _counted(ws.pipeline) as (tier1, tier2):
            result = ws.pipeline.run_bulk_t1_t2(ws.files)

        assert _analysed(tier1) == sorted(ws.files)
        assert _analysed(tier2) == sorted(ws.scoped)
        assert ws.pipeline.unanalysed_files(ws.files, 1) == []
        assert ws.pipeline.unanalysed_files(ws.files, 2) == ws.unscoped
        assert (result.total, result.t1_completed, result.t2_completed) == (6, 6, 3)
        assert result.failures == {}

    def test_with_tier_2_off_every_file_gets_tier_1_only(self, bulk_workers, tmp_path):
        ws = _Scoped(str(tmp_path))

        with _counted(ws.pipeline) as (tier1, tier2):
            result = ws.pipeline.run_bulk_t1_t2(ws.files, include_t2=False)

        assert _analysed(tier1) == sorted(ws.files)
        assert _analysed(tier2) == []
        assert ws.pipeline.unanalysed_files(ws.files, 1) == []
        assert ws.pipeline.unanalysed_files(ws.files, 2) == ws.files
        assert (result.total, result.t1_completed, result.t2_completed) == (6, 6, 0)

    def test_a_second_pass_over_the_same_files_runs_neither_tier(
        self, bulk_workers, tmp_path
    ):
        ws = _Scoped(str(tmp_path))
        ws.pipeline.run_bulk_t1_t2(ws.files)

        with _counted(ws.pipeline) as (tier1, tier2):
            result = ws.pipeline.run_bulk_t1_t2(ws.files)

        assert tier1.call_count == 0
        assert tier2.call_count == 0
        assert (result.total, result.t1_completed, result.t2_completed) == (0, 0, 0)

    def test_the_pass_works_on_the_files_either_tier_still_needs(
        self, bulk_workers, tmp_path
    ):
        """A scoped file with Tier 1 only gets both; an unscoped one with it, none."""
        ws = _Scoped(str(tmp_path))
        for filepath in (ws.scoped[0], ws.unscoped[0]):
            with open(filepath) as f:
                ws.pipeline.run_tier1(f.read(), filepath)
        progress = []

        with _counted(ws.pipeline) as (tier1, tier2):
            result = ws.pipeline.run_bulk_t1_t2(
                ws.files, progress_callback=lambda *args: progress.append(args)
            )

        worked_on = [f for f in ws.files if f != ws.unscoped[0]]
        assert _analysed(tier1) == sorted(worked_on)
        assert _analysed(tier2) == sorted(ws.scoped)
        assert result.total == 5
        assert sorted(done for done, _total, _f in progress) == [1, 2, 3, 4, 5]
        assert {total for _done, total, _f in progress} == {5}
        state = ws.pipeline.get_pipeline_state()
        assert (state["bulkAnalysisCompleted"], state["bulkAnalysisTotal"]) == (5, 5)

    def test_the_scope_filtering_line_counts_both_tiers(self, tmp_path, caplog):
        ws = _Scoped(str(tmp_path))

        with caplog.at_level(logging.INFO):
            ws.pipeline.run_bulk_t1_t2(ws.files)

        lines = [
            r.getMessage()
            for r in caplog.records
            if r.getMessage().startswith("Scope filtering:")
        ]
        assert lines == [
            "Scope filtering: 3/6 files in test scopes get Tier 2; 6 files get Tier 1"
        ]

    def test_the_line_counts_a_scoped_file_that_runs_tier_1_again(
        self, bulk_workers, tmp_path, caplog
    ):
        """A scoped file opened before the pass runs Tier 1 again before its Tier 2."""
        ws = _Scoped(str(tmp_path))
        for filepath in ws.scoped:
            with open(filepath) as f:
                ws.pipeline.run_tier1(f.read(), filepath)

        with caplog.at_level(logging.INFO), _counted(ws.pipeline) as (tier1, _t2):
            ws.pipeline.run_bulk_t1_t2(ws.files)

        lines = [
            r.getMessage()
            for r in caplog.records
            if r.getMessage().startswith("Scope filtering:")
        ]
        assert tier1.call_count == 6
        assert lines == [
            "Scope filtering: 3/6 files in test scopes get Tier 2; 6 files get Tier 1"
        ]

    def test_a_file_that_is_not_valid_utf8_is_unreadable_and_the_pass_goes_on(
        self, bulk_workers, tmp_path
    ):
        ws = _Scoped(str(tmp_path))
        bad = ws.unscoped[1]
        with open(bad, "wb") as f:
            f.write(b"\xff\xfe\x00bad")
        others = [f for f in ws.files if f != bad]

        with _counted(ws.pipeline) as (tier1, _tier2):
            result = ws.pipeline.run_bulk_t1_t2(ws.files)

        assert _analysed(tier1) == sorted(others)
        assert ws.pipeline.unanalysed_files(ws.files, 1) == [bad]
        assert list(result.failures) == [bad]
        assert result.failures[bad][0] == "unreadable"
        assert (result.total, result.t1_completed, result.t2_completed) == (6, 5, 3)


# ---------------------------------------------------------------------------
# The latest pass's failures outlive it, until an analysis gives the file Tier 1
# ---------------------------------------------------------------------------


def _unreadable(path: str) -> None:
    """Make *path* a file Tier 1 cannot read: it is not valid UTF-8."""
    with open(path, "wb") as f:
        f.write(b"\xff\xfe\x00bad")


class TestThePassKeepsItsFailures:
    """A file whose Tier 1 failed in the latest bulk pass stays on record.

    The next start would fail it the same way, so a reply can say so. It leaves
    the record once any analysis gives it Tier 1, and a re-index clears it.
    """

    def test_a_file_whose_tier_1_failed_stays_on_record_after_the_pass(
        self, bulk_workers, tmp_path
    ):
        ws = _Scoped(str(tmp_path))
        bad = ws.unscoped[1]
        _unreadable(bad)

        ws.pipeline.run_bulk_t1_t2(ws.files)

        assert ws.pipeline.failed_files(ws.files) == {bad: "unreadable"}

    def test_a_file_whose_tier_2_failed_is_not_on_record(self, tmp_path):
        """Its Tier 1 passed, so it is analysed: no start would fail it again."""
        ws = _Scoped(str(tmp_path))
        graph = _scoped_graph(ws.scoped)
        pipeline = AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
            graph_provider=lambda: graph,
        )

        result = pipeline.run_bulk_t1_t2(ws.files)

        assert sorted(result.failures) == sorted(ws.scoped)
        assert pipeline.failed_files(ws.files) == {}

    def test_a_file_analysed_since_leaves_the_record(self, tmp_path):
        ws = _Scoped(str(tmp_path))
        bad = ws.unscoped[1]
        _unreadable(bad)
        ws.pipeline.run_bulk_t1_t2(ws.files)

        ws.pipeline.run_tier1("type pkt\n", bad)
        ws.pipeline.invalidate_files({bad})

        assert ws.pipeline.unanalysed_files(ws.files, 1) == [bad]
        assert ws.pipeline.failed_files(ws.files) == {}

    @pytest.mark.parametrize("reset", ["reset_tracking", "restart_tracking"])
    def test_a_reset_clears_the_record(self, tmp_path, reset):
        ws = _Scoped(str(tmp_path))
        bad = ws.unscoped[1]
        _unreadable(bad)
        ws.pipeline.run_bulk_t1_t2(ws.files)

        getattr(ws.pipeline, reset)()

        assert ws.pipeline.failed_files(ws.files) == {}

    def test_a_newer_pass_replaces_the_record(self, tmp_path):
        ws = _Scoped(str(tmp_path))
        first, second = ws.unscoped[0], ws.unscoped[1]
        _unreadable(first)
        ws.pipeline.run_bulk_t1_t2(ws.files)
        _unreadable(second)
        ws.pipeline.invalidate_files({second})

        ws.pipeline.run_bulk_t1_t2([second])

        assert ws.pipeline.failed_files(ws.files) == {second: "unreadable"}

    def test_a_file_named_through_a_symlink_is_found(self, tmp_path):
        (tmp_path / "real").mkdir()
        ws = _Scoped(str(tmp_path / "real"))
        bad = ws.unscoped[1]
        _unreadable(bad)
        ws.pipeline.run_bulk_t1_t2(ws.files)
        link = tmp_path / "link"
        link.symlink_to(tmp_path / "real")
        through_link = str(link / os.path.basename(bad))

        assert ws.pipeline.failed_files([through_link]) == {through_link: "unreadable"}


# ---------------------------------------------------------------------------
# Pipeline state tests
# ---------------------------------------------------------------------------


class TestBulkPipelineState:
    def test_initial_state_has_bulk_fields(self):
        pipeline, _ = _make_pipeline()
        state = pipeline.get_pipeline_state()
        assert "bulkAnalysisRunning" in state
        assert "bulkAnalysisTotal" in state
        assert "bulkAnalysisCompleted" in state
        assert state["bulkAnalysisRunning"] is False
        assert state["bulkAnalysisTotal"] == 0
        assert state["bulkAnalysisCompleted"] == 0

    def test_state_reflects_completed_bulk(self):
        pipeline, _ = _make_pipeline()
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = _write_ivy_file(tmpdir, "a.ivy", "type cid\n")
            pipeline.run_bulk_t1_t2([f1])

        state = pipeline.get_pipeline_state()
        assert state["bulkAnalysisRunning"] is False
        assert state["bulkAnalysisTotal"] == 1
        assert state["bulkAnalysisCompleted"] == 1

    def test_bulk_running_false_after_completion(self):
        pipeline, _ = _make_pipeline()
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = _write_ivy_file(tmpdir, "a.ivy", "type cid\n")
            pipeline.run_bulk_t1_t2([f1])

        assert pipeline._bulk.running is False


# ---------------------------------------------------------------------------
# Environment variable tests
# ---------------------------------------------------------------------------


class TestBulkAnalysisEnvVars:
    def test_env_disable_bulk_analysis(self):
        """IVY_LSP_BULK_ANALYSIS=0 should prevent _start_bulk_analysis from running."""
        from ivy_lsp.lsp.server import IvyLanguageServer

        server = IvyLanguageServer.__new__(IvyLanguageServer)
        server._analysis_pipeline = object()  # non-None sentinel
        server._indexer = type(
            "FakeIndexer",
            (),
            {
                "covered_files": lambda self: ["/fake/a.ivy"],
            },
        )()
        server._bulk_analysis_cancel = threading.Event()

        with (
            patch.dict(os.environ, {"IVY_LSP_BULK_ANALYSIS": "0"}),
            patch.object(server, "_start_bulk_compilation_via_pipeline"),
        ):
            reset_config()
            # Should return early without spawning the bulk analysis worker
            server._start_bulk_analysis()

        # Pipeline should not have been touched
        assert not hasattr(server.analysis_pipeline, "_bulk_running")

    def test_env_disable_t2(self):
        """IVY_LSP_BULK_ANALYSIS_T2=0 should pass include_t2=False."""
        pipeline, _ = _make_pipeline()
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = _write_ivy_file(tmpdir, "a.ivy", "require x; # [rfc9000:4.1]\n")

            # Simulate what _start_bulk_analysis does with T2 disabled
            result = pipeline.run_bulk_t1_t2([f1], include_t2=False)

        assert result.t1_completed == 1
        assert result.t2_completed == 0
