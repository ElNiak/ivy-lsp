"""A start and a Re-index give every covered file Tier 1 beside the deep index.

A Language Server whose session selected no workspace deep-indexes every test
entry point before its bulk pass gives any file Tier 1, and coverage and the
semantic layer of diagnostics read Tier 1 only. So a start, once its analysis
pipeline exists, and a Re-index, once it has cleared the pipeline's record,
sweep the covered files through Tier 1 on a worker of their own: the record
fills while the deep index still runs (engine-landing 383, 382's rulings).

The sweep is the pipeline's own pass with Tier 2 left out. A bulk pass that
starts during it takes it over; a sweep asked for while another pass runs gives
way and analyses nothing (383-R1). It logs its row and summary as
``tier1_sweep``, so a start still logs one ``run_bulk_t1_t2`` row; it sends no
``ivy/modelReady`` and leaves the bulk pass's stage counts alone. With
``IVY_LSP_BULK_ANALYSIS=0`` no sweep runs.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.server import IvyLanguageServer
from ivy_lsp.lsp.ui.monitoring import handle_reindex
from ivy_lsp.mcp.context import ToolContext
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.session_rows import enable_session_rows, read_rows, rows_of

pytestmark = pytest.mark.unit

QUIC = "protocol-testing/quic"
TYPES = f"{QUIC}/quic_stack/quic_types.ivy"
FRAME = f"{QUIC}/quic_stack/quic_frame.ivy"
HELD = f"{QUIC}/quic_tests/client_tests/quic_client_test_held.ivy"
UNHELD = f"{QUIC}/quic_tests/client_tests/quic_client_test_unheld.ivy"
_SOURCES = {
    TYPES: "#lang ivy1.7\n\ntype cid\n",
    FRAME: (
        "#lang ivy1.7\n\ninclude quic_types\n\naction send(src:cid, dst:cid)\n\n"
        "before send {\n    require src ~= dst; # [rfc9000:4.1]\n}\n"
    ),
    HELD: (
        "#lang ivy1.7\n\ninclude quic_frame\n\naction recv(src:cid, dst:cid)\n\n"
        "before recv {\n    require src ~= dst; # [rfc9000:8.1]\n}\n\nexport send\n"
    ),
    UNHELD: "#lang ivy1.7\n",
}
_MANIFEST = (
    "rfc: RFC9000\n"
    "requirements:\n"
    "  rfc9000:4.1:\n"
    "    text: Sender MUST open connection before sending.\n"
    "    section: '4.1'\n"
    "    level: MUST\n"
    "    layer: transport\n"
    "    testable: true\n"
    "  rfc9000:8.1:\n"
    "    text: Receiver SHOULD validate address.\n"
    "    section: '8.1'\n"
    "    level: SHOULD\n"
    "    layer: transport\n"
    "    testable: true\n"
)
_WAIT = 10  # seconds any thread of these tests is given


@pytest.fixture(autouse=True)
def _fresh_config():
    reset_config()
    yield
    reset_config()


@pytest.fixture
def workspace(tmp_path) -> Path:
    """A quic protocol folder: two stack files, a test with exports, an empty test."""
    root = (tmp_path / "ws").resolve()
    for rel, text in _SOURCES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    (root / QUIC / "quic_requirements.yaml").write_text(_MANIFEST)
    return root


def _join(name: str) -> None:
    """Wait for every live thread named *name*."""
    for thread in threading.enumerate():
        if thread.name == name:
            thread.join(_WAIT)


class _Hold:
    """A progress callback that holds its caller until released."""

    def __init__(self, after: int = 0) -> None:
        self.after = after
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, completed: int, total: int, current) -> None:
        if completed >= self.after and not self.release.is_set():
            self.entered.set()
            self.release.wait(_WAIT)


def _start(root: Path, monkeypatch, hold: _Hold):
    """Run a server's real start-up set-up over *root*, its deep index held open.

    The server is told no workspace folder, so it indexes the folder it runs
    in. Its parser is a stand-in that lets the deep index open a run (the
    fallback parser opens none), and the deep index's progress reports go to
    *hold*. The bulk compile is off; nothing is sent to a client.

    Returns:
        ``(server, ready)``: *ready* records every ``ivy/modelReady`` the start
        sent, the sweep's included, which is waited for before it returns.
    """
    monkeypatch.setenv("IVY_LSP_BULK_COMPILE", "0")
    reset_config()
    monkeypatch.chdir(root)
    server = IvyLanguageServer()
    server._full_mode = False

    def _parser(_resolver) -> None:
        server._parser = MagicMock()

    def _progress(title: str, *_args, **_kwargs):
        return hold if title == "Ivy Deep Index" else None

    with (
        patch.object(
            IvyLanguageServer,
            "workspace",
            new_callable=PropertyMock,
            return_value=SimpleNamespace(folders={}),
        ),
        patch.object(server, "_configure_activity_logging"),
        patch.object(
            server,
            "_create_resolver",
            return_value=(IncludeResolver(str(root)), str(root)),
        ),
        patch.object(server, "_create_parser", side_effect=_parser),
        patch.object(server, "_load_offline_indexes_background"),
        patch.object(server, "_make_progress_callback", side_effect=_progress),
        patch.object(server, "_send_model_ready_notification") as ready,
    ):
        server._setup_indexer()
        assert server.indexer is not None, "the start built no indexer"
        assert hold.entered.wait(_WAIT), "the deep index never reported"
        _join("ivy-tier1-sweep")
    return server, ready


@pytest.fixture
def started(workspace, monkeypatch, tmp_path):
    """A server whose start ran over the quic folder; its deep index still runs."""
    events = enable_session_rows(monkeypatch, tmp_path)
    hold = _Hold()
    try:
        server, ready = _start(workspace, monkeypatch, hold)
        yield SimpleNamespace(
            server=server, root=workspace, events=events, hold=hold, ready=ready
        )
    finally:
        hold.release.set()
        _join("ivy-deep-index")
        _join("ivy-bulk-analysis")
        _join("ivy-tier1-sweep")


def _covered(server) -> List[str]:
    return server.indexer.covered_files()


def _deep_index_open(server) -> bool:
    window = server.indexer.deep_index_window()
    return window is not None and window.open


def _phase_rows(events: Path, name: str) -> List[dict]:
    return rows_of(read_rows(events), "phase", name)


# -- A start ------------------------------------------------------------------


def test_a_start_gives_every_covered_file_tier_1_while_its_deep_index_runs(started):
    """The sweep starts once the pipeline exists, never at the deep index's start."""
    server = started.server
    covered = _covered(server)
    assert len(covered) == 4

    assert _deep_index_open(server)
    assert server.analysis_pipeline.unanalysed_files(covered, 1) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, total_key", [("stats", "total"), ("matrix", "total_requirements")]
)
async def test_a_protocol_reading_through_the_sidecar_is_complete_meanwhile(
    started, mode, total_key
):
    """Coverage reads Tier 1 only, so no reply is in the window any more."""
    from ivy_lsp.mcp.server import create_mcp_app

    app = create_mcp_app(ToolContext.from_lsp_server(started.server))

    data = json.loads(
        extract_text(
            await app.call_tool(
                "ivy_coverage", {"mode": mode, "protocol": "quic", "max_items": 0}
            )
        )
    )

    assert _deep_index_open(started.server)
    assert data["analysed"] == {"files": 4, "of": 4}
    assert data[total_key] == 2
    assert not [w for w in data.get("warnings", []) if "in this scope are" in w]


def test_a_start_logs_its_sweep_under_its_own_name_and_sends_nothing(started):
    """One ``tier1_sweep`` row over the covered files; no bulk-pass row yet."""
    server = started.server

    sweeps = _phase_rows(started.events, "tier1_sweep")
    starts = [row for row in sweeps if row["status"] == "start"]
    ends = [row for row in sweeps if "duration_ms" in row]
    assert (len(starts), len(ends)) == (1, 1), sweeps
    assert starts[0]["payload"]["files"] == 4
    assert starts[0]["payload"]["include_t2"] is False
    assert _phase_rows(started.events, "run_bulk_t1_t2") == []
    # The start's scan sends its own ivy/modelReady; the sweep sends none.
    assert started.ready.call_count == 1
    assert server._t1t2_counts is None


def test_the_bulk_pass_after_the_deep_index_logs_one_row_of_its_own(started):
    """A start logs one ``run_bulk_t1_t2`` row beside the sweep's."""
    started.hold.release.set()
    _join("ivy-deep-index")
    _join("ivy-bulk-analysis")

    bulk = [
        r for r in _phase_rows(started.events, "run_bulk_t1_t2") if "duration_ms" in r
    ]
    sweeps = [
        r for r in _phase_rows(started.events, "tier1_sweep") if "duration_ms" in r
    ]
    assert (len(bulk), len(sweeps)) == (1, 1)


def test_with_the_analysis_pass_off_a_start_sweeps_nothing(
    workspace, monkeypatch, tmp_path
):
    """``IVY_LSP_BULK_ANALYSIS=0`` turns the sweep off with the bulk pass."""
    events = enable_session_rows(monkeypatch, tmp_path)
    monkeypatch.setenv("IVY_LSP_BULK_ANALYSIS", "0")
    hold = _Hold()
    try:
        server, _ready = _start(workspace, monkeypatch, hold)

        assert _phase_rows(events, "tier1_sweep") == []
        assert server.analysis_pipeline.unanalysed_files(_covered(server), 1) != []
    finally:
        hold.release.set()
        _join("ivy-deep-index")


# -- A Re-index ---------------------------------------------------------------


def _sweeps_ended(events: Path) -> int:
    return len([r for r in _phase_rows(events, "tier1_sweep") if "duration_ms" in r])


def test_a_reindex_sweeps_again_once_it_has_cleared_the_record(started):
    server = started.server
    covered = _covered(server)
    before = _sweeps_ended(started.events)

    result = handle_reindex(server)
    _join("ivy-tier1-sweep")

    assert result["success"] is True
    assert server.analysis_pipeline.record_restarted()
    assert _deep_index_open(server)
    assert server.analysis_pipeline.unanalysed_files(covered, 1) == []
    assert _sweeps_ended(started.events) == before + 1


# -- One pass at a time -------------------------------------------------------


class _SucceedingParser:
    """The pipeline's parser: every parse succeeds."""

    def parse(self, source: str, filepath: str) -> SimpleNamespace:
        return SimpleNamespace(success=True, ast=None, errors=[])


def _pass_setting(workspace: Path):
    """A pipeline over the quic folder's scanned indexer.

    Returns:
        ``(pipeline, files, scoped)``: the covered files, and those of them in a
        test scope, which a bulk pass gives Tier 2.
    """
    indexer = WorkspaceIndexer(
        str(workspace), FallbackOnlyParser(), IncludeResolver(str(workspace))
    )
    indexer.index_workspace()  # the fallback parser opens no deep-index run
    graph = indexer.requirement_graph
    pipeline = AnalysisPipeline(
        SemanticModel(),
        _SucceedingParser(),
        NullAstEnrichmentAdapter(),
        NullCompilerAdapter(),
        graph_provider=lambda: graph,
    )
    files = indexer.covered_files()
    scoped = [f for f in files if graph.get_tests_for_file(f)]
    assert scoped, "no covered file is in a test scope"
    return pipeline, files, scoped


def _on_thread(results: Dict[str, object], key: str, run: Callable[[], object]):
    thread = threading.Thread(target=lambda: results.update({key: run()}))
    thread.start()
    return thread


def test_a_bulk_pass_started_during_a_sweep_takes_it_over(workspace):
    """The bulk pass covers the files itself, Tier 2 included."""
    pipeline, files, scoped = _pass_setting(workspace)
    hold = _Hold(after=1)
    results: Dict[str, object] = {}
    sweep = _on_thread(
        results,
        "sweep",
        lambda: pipeline.run_bulk_t1_t2(
            files, progress_callback=hold, include_t2=False, sweep=True
        ),
    )
    try:
        assert hold.entered.wait(_WAIT)
        bulk = _on_thread(results, "bulk", lambda: pipeline.run_bulk_t1_t2(files))
        time.sleep(0.5)  # the bulk pass asks to take over, then waits
    finally:
        hold.release.set()
    sweep.join(_WAIT)
    bulk.join(_WAIT)

    assert results["sweep"].cancelled
    assert not results["bulk"].cancelled
    assert pipeline.unanalysed_files(files, 1) == []
    assert pipeline.unanalysed_files(scoped, 2) == []


def test_a_sweep_asked_for_while_a_pass_runs_gives_way(
    workspace, monkeypatch, tmp_path
):
    """It analyses nothing, leaves the record's failures, and logs no row (383-R1)."""
    events = enable_session_rows(monkeypatch, tmp_path)
    pipeline, files, scoped = _pass_setting(workspace)
    bad = workspace / QUIC / "quic_stack" / "quic_bad.ivy"
    bad.write_bytes(b"\xff\xfe\x00bad")
    pipeline.run_bulk_t1_t2([str(bad)])
    assert set(pipeline.failed_files([str(bad)])) == {str(bad)}
    hold = _Hold(after=1)
    results: Dict[str, object] = {}
    bulk = _on_thread(
        results, "bulk", lambda: pipeline.run_bulk_t1_t2(files, progress_callback=hold)
    )
    try:
        assert hold.entered.wait(_WAIT)
        sweep = _on_thread(
            results,
            "sweep",
            lambda: pipeline.run_bulk_t1_t2(files, include_t2=False, sweep=True),
        )
        sweep.join(5)

        assert not sweep.is_alive(), "the sweep waited for the running pass"
        assert results["sweep"].total == 0
        assert not results["sweep"].cancelled
        assert set(pipeline.failed_files([str(bad)])) == {str(bad)}
    finally:
        hold.release.set()
    bulk.join(_WAIT)

    assert not results["bulk"].cancelled
    assert pipeline.unanalysed_files(scoped, 2) == []
    assert _phase_rows(events, "tier1_sweep") == []
