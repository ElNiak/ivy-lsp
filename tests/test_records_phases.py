"""The deep index, the bulk pass's steps and the builds each write a phase row.

ivy-lsp-performance 14 (its ticket 04's R4, and the plan-time ruling P2): the deep index
writes a phase row whose status is complete or interrupted, with files done and total, and
its log line agrees; the bulk Tier 3 compile, the model build and the graph build are timed
phases; a bulk pass's per-file Tier 2 row carries its handed parse's time and lock wait; the
bulk pool's threads carry the pass's call id; the start-up rows name the workspace selection.
"""

from __future__ import annotations

import logging
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.analysis.test_scope import ExportImportInfo
from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.parser_session import ParseResult, ParserSession
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.model_builder import build_semantic_model
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability import reset_session_logger, reset_session_pin
from ivy_lsp.mcp.model_builder import build_mcp_model, build_requirement_graph
from tests.helpers.mcp_helpers import get_mcp_app
from tests.helpers.null_parser import NullParserAdapter
from tests.helpers.session_rows import enable_session_rows, read_rows, rows_of


@pytest.fixture(autouse=True)
def _fresh_session_logger():
    yield
    reset_session_logger()
    reset_session_pin()


def _indexer_over(tmp_path, names: list[str]) -> WorkspaceIndexer:
    """An indexer whose test scopes are *names*, each a parsed test file."""
    files = []
    for name in names:
        path = tmp_path / name
        path.write_text("#lang ivy1.7\nexport action foo\n")
        files.append(str(path))
    parser = MagicMock()
    parser.parse.return_value = MagicMock(success=True, ast=MagicMock(), errors=[])
    resolver = MagicMock()
    resolver.find_all_ivy_files.return_value = files
    resolver.resolve.return_value = None
    indexer = WorkspaceIndexer(str(tmp_path), parser, resolver)
    for path in files:
        indexer._file_export_imports[path] = ExportImportInfo(
            file=path, exports=["foo"]
        )
    indexer._compute_test_scopes()
    return indexer


def test_a_deep_index_that_ends_writes_a_complete_phase_row(
    monkeypatch, tmp_path, caplog
):
    events = enable_session_rows(monkeypatch, tmp_path)
    monkeypatch.setenv("IVY_LSP_PARSE_WORKERS", "1")
    indexer = _indexer_over(tmp_path, ["a_test.ivy"])

    with (
        caplog.at_level(logging.INFO),
        patch("ivy_lsp.core.parsing.ast_to_symbols.ast_to_symbols", return_value=[]),
    ):
        indexer._deep_index_from_tests()

    rows = read_rows(events)
    (end,) = [r for r in rows_of(rows, "phase", "deep_index") if r["status"] != "start"]
    assert end["status"] == "complete"
    assert end["payload"]["files_done"] == 1
    assert end["payload"]["files_total"] == 1
    assert any(
        "Deep index complete for 1 test files" in r.getMessage() for r in caplog.records
    )
    assert [r["status"] for r in rows_of(rows, "phase", "wire_requirement_graph")] == [
        "start",
        "ok",
    ]


def test_a_deep_index_stopped_part_way_writes_an_interrupted_row_and_says_so(
    monkeypatch, tmp_path, caplog
):
    events = enable_session_rows(monkeypatch, tmp_path)
    monkeypatch.setenv("IVY_LSP_PARSE_WORKERS", "1")
    indexer = _indexer_over(tmp_path, ["a_test.ivy", "b_test.ivy"])

    def stop_after_the_first(*args, **kwargs):
        indexer.request_stop()
        return []

    with (
        caplog.at_level(logging.INFO),
        patch(
            "ivy_lsp.core.parsing.ast_to_symbols.ast_to_symbols",
            side_effect=stop_after_the_first,
        ),
    ):
        indexer._deep_index_from_tests()

    (end,) = [
        r
        for r in rows_of(read_rows(events), "phase", "deep_index")
        if r["status"] != "start"
    ]
    assert end["status"] == "interrupted"
    assert end["payload"]["files_done"] == 1
    assert end["payload"]["files_total"] == 2
    messages = [r.getMessage() for r in caplog.records]
    assert any("Deep index interrupted after 1 of 2 test files" in m for m in messages)
    assert not any("Deep index complete" in m for m in messages)


# ---------------------------------------------------------------------------
# The bulk pass and the bulk compile
# ---------------------------------------------------------------------------

_HELD_S = 0.3


class _LockingParser:
    """A parser that takes the parser lock and works 50 ms, as a real parse does."""

    def parse(self, source, filename):
        with ParserSession(holder="test-parse"):
            time.sleep(0.05)
        return ParseResult(ast=None, errors=[], success=True)


def _pipeline(parser=None, manager=None) -> AnalysisPipeline:
    return AnalysisPipeline(
        model=SemanticModel(),
        parser_adapter=parser or NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
        compiler_manager=manager,
    )


def _ivy_files(tmp_path, count: int) -> list[str]:
    paths = []
    for i in range(count):
        path = tmp_path / f"f{i}.ivy"
        path.write_text("type cid\n")
        paths.append(str(path))
    return paths


def _hold_parser_lock_for(seconds: float) -> threading.Thread:
    held = threading.Event()

    def hold() -> None:
        with ParserSession(holder="test-holder"):
            held.set()
            time.sleep(seconds)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait(5)
    return thread


def test_a_bulk_tier2_row_carries_its_handed_parses_time_and_lock_wait(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    monkeypatch.setenv("IVY_LSP_BULK_WORKERS", "1")
    reset_config()
    files = _ivy_files(tmp_path, 2)

    holder = _hold_parser_lock_for(_HELD_S)
    _pipeline(_LockingParser()).run_bulk_t1_t2(files)
    holder.join(5)

    starts = [
        r
        for r in rows_of(read_rows(events), "phase", "analysis_tier2")
        if r["status"] == "start"
    ]
    assert len(starts) == 2
    for row in starts:
        assert row["payload"]["parse"] == "handed"
        assert row["payload"]["parse_ms"] >= 40
    assert max(r["payload"]["parse_lock_ms"] for r in starts) >= _HELD_S * 1000 * 0.5


def test_the_bulk_passs_tier1_rows_carry_the_passs_call_id(monkeypatch, tmp_path):
    events = enable_session_rows(monkeypatch, tmp_path)
    monkeypatch.setenv("IVY_LSP_BULK_WORKERS", "4")
    reset_config()
    files = _ivy_files(tmp_path, 6)

    _pipeline().run_bulk_t1_t2(files, include_t2=False)

    rows = read_rows(events)
    (pass_start,) = [
        r for r in rows_of(rows, "phase", "run_bulk_t1_t2") if r["status"] == "start"
    ]
    tier1 = rows_of(rows, "phase", "analysis_tier1")
    assert len(tier1) == 2 * len(files)
    assert {r["call_id"] for r in tier1} == {pass_start["call_id"]}


class _HeldManager:
    """A compile manager that holds each result until the test delivers it."""

    def __init__(self) -> None:
        self.pending: list = []

    def compile_async(self, source, filepath, callback):
        self.pending.append((filepath, callback))

    def get_cached(self, filepath):
        return None

    def cached_count(self, filepaths):
        return 0

    def get_stats(self):
        return {"cachedFiles": 0, "activeProcesses": 0, "maxConcurrent": 1}

    def deliver(self) -> None:
        filepath, callback = self.pending.pop(0)
        waiter = threading.Thread(
            target=callback,
            args=(CompiledModuleIR(success=True, source_file=filepath),),
        )
        waiter.start()
        waiter.join(5)


def test_a_bulk_compiles_phase_ends_when_its_last_compile_finishes(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    manager = _HeldManager()
    (path,) = _ivy_files(tmp_path, 1)

    _pipeline(manager=manager).run_bulk_tier3([path])
    after_submission = rows_of(read_rows(events), "phase", "run_bulk_tier3")
    manager.deliver()

    assert [r["status"] for r in after_submission] == ["start"]
    rows = rows_of(read_rows(events), "phase", "run_bulk_tier3")
    assert [r["status"] for r in rows] == ["start", "ok"]
    end = rows[-1]
    assert end["call_id"] == rows[0]["call_id"]
    assert end["payload"]["attempted"] == 1
    assert end["payload"]["succeeded"] == 1
    assert end["duration_ms"] >= 0
    assert end["payload"]["peak_rss_bytes"] > 0


# ---------------------------------------------------------------------------
# The model and graph builds
# ---------------------------------------------------------------------------


def test_a_semantic_model_build_is_a_timed_phase(monkeypatch, tmp_path):
    events = enable_session_rows(monkeypatch, tmp_path)

    build_semantic_model(str(tmp_path), lambda root: [])

    assert [
        r["status"] for r in rows_of(read_rows(events), "phase", "build_semantic_model")
    ] == [
        "start",
        "ok",
    ]


def test_the_mcp_model_and_graph_builds_are_timed_phases(monkeypatch, tmp_path):
    events = enable_session_rows(monkeypatch, tmp_path)
    resolver = MagicMock()
    resolver.find_all_ivy_files.return_value = []

    build_mcp_model(None, str(tmp_path), [], frozenset(), resolver, lambda root: [])
    build_requirement_graph(str(tmp_path), [], resolver, [], frozenset())

    rows = read_rows(events)
    model_rows = rows_of(rows, "phase", "build_mcp_model")
    graph_rows = rows_of(rows, "phase", "build_requirement_graph")
    assert [r["status"] for r in model_rows][:1] == ["start"] and len(model_rows) == 2
    assert [r["status"] for r in graph_rows][:1] == ["start"] and len(graph_rows) == 2


# ---------------------------------------------------------------------------
# The start-up rows name the workspace selection
# ---------------------------------------------------------------------------


def test_the_mcp_start_names_its_workspace_selection_on_a_phase_row(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    monkeypatch.setenv("IVY_LSP_PREWARM_MODEL", "0")
    monkeypatch.setenv("IVY_LSP_PREWARM_GRAPH", "0")
    root = tmp_path / "root"
    root.mkdir()

    get_mcp_app(str(root))

    ends = [
        r
        for r in rows_of(read_rows(events), "phase", "restore_workspace")
        if r["status"] != "start"
    ]
    assert [r["payload"]["active_workspace"] for r in ends] == [
        {"group": None, "layers": []}
    ]
