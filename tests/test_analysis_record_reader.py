"""A tool context says which of a scope's files the semantic model has analysed.

``ToolContext.read_analysis_record(files, tier)`` answers
``{of, unanalysed, phase, bulk_pass}``: how many files were asked about, the ones
not analysed through *tier*, and what the server is doing -- ``indexing`` while
its deep index's window is open (and before it has an indexer at all),
``analysing`` while the bulk Tier 1/Tier 2 pass runs (with that pass's counts),
``idle`` otherwise: a deep index that ended, however it ended, or that never
started, is not indexing.

The stdio MCP process builds its model whole, so its default answers every file
analysed. A Language Server's sidecar reads its server live at each call, since
it starts before the indexer and the pipeline exist; a read that cannot be made
answers every file unanalysed while indexing, and never fails the tool.
"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import DeepIndexWindow, WorkspaceIndexer
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp.context import ToolContext
from tests.helpers.null_parser import NullParserAdapter

pytestmark = pytest.mark.unit

_CONTEXT_LOGGER = "ivy_lsp.mcp.context"

# The deep index's run, as WorkspaceIndexer.deep_index_window gives it: None
# before any run (and on a server with no Ivy parser, which starts none), else a
# run open or ended.
NOT_STARTED = None
RUNNING = {"open": True, "reread": 1, "of": 3}
# A run that ended with files unread: an exception, a refused pool, a stop.
ENDED_EARLY = {"open": False, "reread": 1, "of": 3}
FINISHED = {"open": False, "reread": 3, "of": 3}


def _window(state: dict | None) -> DeepIndexWindow | None:
    if state is None:
        return None
    return DeepIndexWindow(
        run=1,
        open=state["open"],
        files=frozenset(),
        attempted=frozenset(),
        reread=state["reread"],
        of=state["of"],
    )


def _indexer(state: dict | None) -> SimpleNamespace:
    """A stand-in indexer whose deep index is in *state*."""
    return SimpleNamespace(resolver=None, deep_index_window=lambda: _window(state))


def _pipeline() -> AnalysisPipeline:
    return AnalysisPipeline(
        model=SemanticModel(),
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )


def _sidecar(server) -> ToolContext:
    return ToolContext.from_lsp_server(server)


def _server(indexer=None, pipeline=None) -> MagicMock:
    """A stand-in Language Server with *indexer* and *pipeline*, either None."""
    server = MagicMock()
    server._indexer = indexer
    server.analysis_pipeline = pipeline
    return server


def _context_warnings(caplog) -> list:
    return [
        r
        for r in caplog.records
        if r.name == _CONTEXT_LOGGER and r.levelno >= logging.WARNING
    ]


@pytest.fixture
def files(tmp_path):
    names = [str(tmp_path / n) for n in ("b.ivy", "a.ivy", "c.ivy")]
    for name in names:
        with open(name, "w") as f:
            f.write("#lang ivy1.7\n")
    return names


class TestTheDefault:
    def test_every_file_is_analysed_and_nothing_is_running(self):
        ctx = ToolContext(root="/w", staging_dir=None)

        assert ctx.read_analysis_record(["/w/a.ivy", "/w/b.ivy"], 1) == {
            "of": 2,
            "unanalysed": [],
            "phase": "idle",
            "bulk_pass": None,
        }

    def test_no_file_asked_about_is_none_analysed(self):
        ctx = ToolContext(root="/w", staging_dir=None)

        assert ctx.read_analysis_record([], 2)["of"] == 0


class TestTheSidecarReadsTheRecord:
    def test_with_no_pipeline_every_file_is_unanalysed(self, files, caplog):
        ctx = _sidecar(_server(_indexer(FINISHED), None))

        record = ctx.read_analysis_record(files, 1)

        assert record == {
            "of": 3,
            "unanalysed": files,
            "phase": "idle",
            "bulk_pass": None,
        }
        assert _context_warnings(caplog) == []

    def test_only_the_files_not_analysed_are_named(self, files, caplog):
        pipeline = _pipeline()
        pipeline.run_tier1("#lang ivy1.7\n", files[1])
        ctx = _sidecar(_server(_indexer(FINISHED), pipeline))

        tier1 = ctx.read_analysis_record(files, 1)
        tier2 = ctx.read_analysis_record(files, 2)

        assert tier1["unanalysed"] == [files[0], files[2]]
        assert tier1["of"] == 3
        assert tier1["phase"] == "idle"
        assert tier2["unanalysed"] == files
        assert _context_warnings(caplog) == []

    def test_a_pipeline_that_appears_later_is_read(self, files):
        server = _server(_indexer(FINISHED), None)
        ctx = _sidecar(server)
        pipeline = _pipeline()
        pipeline.mark_files_analyzed(set(files))
        server.analysis_pipeline = pipeline

        assert ctx.read_analysis_record(files, 2)["unanalysed"] == []

    def test_a_running_bulk_pass_is_named_with_its_counts(self, files, caplog):
        pipeline = _pipeline()
        state = {
            **pipeline.get_pipeline_state(),
            "bulkAnalysisRunning": True,
            "bulkAnalysisCompleted": 2,
            "bulkAnalysisTotal": 5,
        }
        ctx = _sidecar(_server(_indexer(FINISHED), pipeline))

        with patch.object(pipeline, "get_pipeline_state", return_value=state):
            record = ctx.read_analysis_record(files, 1)

        assert record["phase"] == "analysing"
        assert record["bulk_pass"] == {"completed": 2, "total": 5}
        assert record["unanalysed"] == files
        assert _context_warnings(caplog) == []


class TestTheSidecarReadsThePhase:
    @pytest.mark.parametrize(
        "state, phase",
        [
            (NOT_STARTED, "idle"),
            (RUNNING, "indexing"),
            (ENDED_EARLY, "idle"),
            (FINISHED, "idle"),
        ],
        ids=["not-started", "running", "ended-early", "finished"],
    )
    def test_the_deep_index_decides_between_indexing_and_idle(
        self, files, caplog, state, phase
    ):
        ctx = _sidecar(_server(_indexer(state), _pipeline()))

        record = ctx.read_analysis_record(files, 1)

        assert record["phase"] == phase
        assert record["bulk_pass"] is None
        assert _context_warnings(caplog) == []

    def test_with_no_indexer_the_server_is_indexing(self, files, caplog):
        ctx = _sidecar(_server(None, None))

        record = ctx.read_analysis_record(files, 1)

        assert record["phase"] == "indexing"
        assert record["unanalysed"] == files
        assert _context_warnings(caplog) == []

    def test_a_real_deep_index_reads_indexing_until_it_finishes(self, tmp_path, caplog):
        """The phase follows a real deep index from before its start to its end.

        Before its first run a server has no deep-index window; while it
        initialises its graph reads ``building`` anyway.
        """
        path = tmp_path / "a.ivy"
        path.write_text("#lang ivy1.7\ntype t\n")
        entered, release, done = threading.Event(), threading.Event(), threading.Event()

        def hold_the_first_report(completed, total, current):
            if not entered.is_set():
                entered.set()
                release.wait(10)

        indexer = WorkspaceIndexer(
            str(tmp_path),
            MagicMock(),
            IncludeResolver(str(tmp_path)),
            progress_callback=hold_the_first_report,
            done_callback=done.set,
        )
        ctx = _sidecar(_server(indexer, _pipeline()))
        files = [str(path)]

        before = ctx.read_analysis_record(files, 1)["phase"]
        try:
            indexer.index_workspace()
            assert entered.wait(10)
            during = ctx.read_analysis_record(files, 1)["phase"]
        finally:
            release.set()
        assert done.wait(10)
        after = ctx.read_analysis_record(files, 1)["phase"]

        assert (before, during, after) == ("idle", "indexing", "idle")
        assert _context_warnings(caplog) == []


class TestAReadThatRaises:
    def test_every_file_is_unanalysed_while_indexing_and_a_warning_is_logged(
        self, files, caplog
    ):
        def refuse(*_args):
            raise RuntimeError("record unreadable")

        pipeline = SimpleNamespace(
            unanalysed_files=refuse, get_pipeline_state=lambda: {}
        )
        ctx = _sidecar(_server(_indexer(FINISHED), pipeline))

        with caplog.at_level(logging.WARNING, logger=_CONTEXT_LOGGER):
            record = ctx.read_analysis_record(files, 1)

        assert record == {
            "of": 3,
            "unanalysed": files,
            "phase": "indexing",
            "bulk_pass": None,
        }
        (warning,) = _context_warnings(caplog)
        assert warning.exc_info is not None

    def test_a_deep_index_window_that_raises_reads_the_same(self, files, caplog):
        def refuse():
            raise RuntimeError("window unreadable")

        indexer = SimpleNamespace(resolver=None, deep_index_window=refuse)
        ctx = _sidecar(_server(indexer, _pipeline()))

        with caplog.at_level(logging.WARNING, logger=_CONTEXT_LOGGER):
            record = ctx.read_analysis_record(files, 1)

        assert record["unanalysed"] == files
        assert record["phase"] == "indexing"
        assert len(_context_warnings(caplog)) == 1


# ---------------------------------------------------------------------------
# The record names why no analysis pass will reach a file
# ---------------------------------------------------------------------------


@pytest.fixture
def pass_off(monkeypatch):
    """A server started with its bulk analysis pass turned off."""
    monkeypatch.setenv("IVY_LSP_BULK_ANALYSIS", "0")
    reset_config()
    yield
    reset_config()


def _workspace_indexer(state: dict | None, covered) -> SimpleNamespace:
    """A stand-in indexer in deep-index *state* whose passes cover *covered*."""
    return SimpleNamespace(
        resolver=None,
        deep_index_window=lambda: _window(state),
        covered_files=lambda: list(covered),
    )


def _with_workspace(server: MagicMock, group) -> ToolContext:
    """The sidecar of *server*, its server started with workspace *group* active."""
    server._workspace_context = SimpleNamespace(
        active_workspace=SimpleNamespace(active_group=group)
    )
    ctx = _sidecar(server)
    ctx.discovery_filtered_to_active = lambda: True
    return ctx


def _failing_pass(pipeline: AnalysisPipeline, files, bad) -> None:
    """Run a bulk pass over *files* in which *bad* is not valid UTF-8."""
    with open(bad, "wb") as f:
        f.write(b"\xff\xfe\x00bad")
    pipeline.run_bulk_t1_t2(files)


class TestTheRecordNamesWhyNoPassReachesAFile:
    @pytest.mark.usefixtures("pass_off")
    def test_a_pass_turned_off_is_named(self, files, caplog):
        ctx = _with_workspace(
            _server(_workspace_indexer(FINISHED, []), _pipeline()), "quic"
        )

        record = ctx.read_analysis_record(files, 1)

        assert record["pass_off"] is True
        assert "outside" not in record and "failed" not in record
        assert _context_warnings(caplog) == []

    @pytest.mark.parametrize(
        "state, running, named",
        [
            (FINISHED, False, True),
            (FINISHED, True, True),
            (NOT_STARTED, False, True),
            (ENDED_EARLY, False, True),
            (RUNNING, False, False),
        ],
        ids=["idle", "analysing", "not-started", "ended-early", "indexing"],
    )
    def test_files_outside_the_covered_set_are_named_once_the_deep_index_ends(
        self, files, caplog, state, running, named
    ):
        """While it runs the test scopes are not built again, so no read tells them apart.

        A server with no deep index has the scan's test scopes; one whose run
        ended early has the scopes that run left.
        """
        pipeline = _pipeline()
        ctx = _with_workspace(
            _server(_workspace_indexer(state, files[:1]), pipeline), "quic"
        )
        pipeline_state = {
            **pipeline.get_pipeline_state(),
            "bulkAnalysisRunning": running,
            "bulkAnalysisCompleted": 1,
            "bulkAnalysisTotal": 2,
        }

        with patch.object(pipeline, "get_pipeline_state", return_value=pipeline_state):
            record = ctx.read_analysis_record(files, 1)

        if named:
            assert record["outside"] == files[1:]
            assert record["workspace"] == "quic"
        else:
            assert "outside" not in record and "workspace" not in record
        assert _context_warnings(caplog) == []

    def test_with_no_workspace_filter_the_covered_set_is_never_read(
        self, files, caplog
    ):
        """With no workspace active the passes cover every file."""

        def refuse():
            raise AssertionError("covered_files read with no workspace active")

        indexer = SimpleNamespace(
            resolver=None,
            deep_index_window=lambda: _window(FINISHED),
            covered_files=refuse,
        )
        ctx = _sidecar(_server(indexer, _pipeline()))

        record = ctx.read_analysis_record(files, 1)

        assert set(record) == {"of", "unanalysed", "phase", "bulk_pass"}
        assert _context_warnings(caplog) == []

    def test_a_workspace_scoped_to_one_test_has_no_group_name(self, files):
        ctx = _with_workspace(
            _server(_workspace_indexer(FINISHED, []), _pipeline()), None
        )

        record = ctx.read_analysis_record(files, 1)

        assert record["outside"] == files
        assert record["workspace"] is None

    def test_a_file_the_latest_pass_failed_is_named_with_its_cause(self, files, caplog):
        pipeline = _pipeline()
        _failing_pass(pipeline, files, files[2])
        ctx = _sidecar(_server(_indexer(FINISHED), pipeline))

        record = ctx.read_analysis_record(files, 1)

        assert record["unanalysed"] == [files[2]]
        assert record["failed"] == {files[2]: "unreadable"}
        assert _context_warnings(caplog) == []

    def test_a_failed_file_outside_the_covered_set_is_named_outside_only(self, files):
        """No next start would even try it, so its failure says nothing of the next."""
        pipeline = _pipeline()
        _failing_pass(pipeline, files, files[2])
        ctx = _with_workspace(
            _server(_workspace_indexer(FINISHED, files[:2]), pipeline), "bgp"
        )

        record = ctx.read_analysis_record(files, 1)

        assert record["outside"] == [files[2]]
        assert "failed" not in record
