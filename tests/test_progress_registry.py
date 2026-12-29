"""The progress registry: one table of calls and jobs, one call id per call.

``ivy_lsp.infra.progress`` holds one record per call ``safe_tool`` runs and per
job a component registers, in one shape and one closed phase set. A call's
record is keyed by the one ``call_id`` the wrapper mints at its top, which its
delegation rows, its call rows, its heartbeat and the ``_meta`` a host receives
all carry. The heartbeat renders each frame from the record; a tool body names
what it is doing with ``set_detail``.

The ``safe_tool`` wrapper, the session rows and the registry are real; the
sidecar transport is a mock at ``call_sidecar_once``.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from mcp.types import CallToolResult, RequestParams, TextContent

import ivy_lsp.infra.progress as progress_mod
import ivy_lsp.mcp.tools as tools_mod
from ivy_lsp.core.environment import IvyInstall
from ivy_lsp.infra.config import get_config, reset_config
from ivy_lsp.infra.observability import reset_session_logger, reset_session_pin
from ivy_lsp.infra.observability.core import call_context, get_call_id
from ivy_lsp.infra.progress import (
    FINISHED_PHASES,
    KINDS,
    PHASES,
    progress,
    render_line,
    set_detail,
)
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.client import LostInFlight
from ivy_lsp.mcp.tools import NOT_REACHED_REASON, caller_meta, safe_tool
from tests.helpers.clocks import RegistryClock
from tests.helpers.ivy_install import record_install
from tests.helpers.reentry import run_with_a_reentry
from tests.helpers.session_rows import (
    SESSION_ID,
    enable_session_rows,
    read_rows,
    rows_of,
)

pytestmark = pytest.mark.unit

_PORT = 19851
FAST = 0.02  # beat interval for the heartbeat tests; the real one is 10 s


@pytest.fixture(autouse=True)
def empty_registry():
    """Start and end every test with an empty table."""
    progress.clear()
    yield
    progress.clear()


@pytest.fixture
def clock(monkeypatch):
    """Drive the registry's monotonic clock by hand."""
    fake = RegistryClock()
    monkeypatch.setattr(progress_mod, "time", SimpleNamespace(monotonic=fake.monotonic))
    return fake


@pytest.fixture
def events(monkeypatch, tmp_path):
    """Rows on, no sidecar host: a call runs here."""
    path = enable_session_rows(monkeypatch, tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(root))
    old_route = sidecar_client.get_sidecar_route()
    sidecar_client.set_sidecar_route(None)
    sidecar_client.set_sidecar_host_session(None, None)
    sidecar_client.set_sidecar_host_selection(None, None)
    yield path
    sidecar_client.set_sidecar_route(old_route)
    sidecar_client.set_sidecar_host_session(None, None)
    sidecar_client.set_sidecar_host_selection(None, None)
    reset_session_logger()
    reset_session_pin()


@pytest.fixture
def held_host(events):
    """This session's own Language Server on ``_PORT``, holding no workspace.

    The caller holds none either, so a call is sent.
    """
    sidecar_client.set_sidecar_route((_PORT, sidecar_client.ROUTE_OWN))
    sidecar_client.set_sidecar_host_session(_PORT, "host-session")
    sidecar_client.set_sidecar_host_selection(_PORT, {"group": None, "layers": []})
    return events


def _tool(name: str, body, ctx=None):
    """*body* wrapped by ``safe_tool`` under the tool name *name*."""
    body.__name__ = name
    body.__qualname__ = name
    return safe_tool(body, ctx=ctx)


async def _until(predicate, timeout: float = 5.0) -> None:
    """Yield to the loop until *predicate* holds, or fail after *timeout*."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("the condition never held")
        await asyncio.sleep(0.005)


def _only(name: str) -> dict:
    """The one record of *name* the registry holds."""
    [view] = [view for view in progress.records() if view["name"] == name]
    return view


# --- 1. one closed phase set, one kind set ----------------------------------


def test_the_phase_set_is_closed_and_pinned():
    assert PHASES == (
        "queued",
        "staging",
        "running",
        "reporting",
        "done",
        "failed",
        "cancelled",
    )
    assert FINISHED_PHASES == frozenset({"done", "failed", "cancelled"})
    assert KINDS == ("call", "job")


@pytest.mark.parametrize(
    "act",
    [
        lambda: progress.begin("r", "call", "t", phase="thinking"),
        lambda: progress.update("r", phase="thinking"),
        lambda: progress.finish("r", "thinking"),
    ],
    ids=["begin", "update", "finish"],
)
def test_an_unknown_phase_is_refused_with_the_set(act):
    progress.begin("r", "call", "t")
    with pytest.raises(ValueError, match=r"'thinking'.*queued"):
        act()


def test_an_unknown_kind_is_refused_with_the_set():
    with pytest.raises(ValueError, match=r"'task'.*'call', 'job'"):
        progress.begin("r", "task", "t")
    assert progress.records() == []


@pytest.mark.parametrize("phase", sorted(FINISHED_PHASES))
def test_begin_and_update_refuse_a_finished_phase(phase):
    with pytest.raises(ValueError, match=repr(phase)):
        progress.begin("r", "call", "t", phase=phase)
    progress.begin("r", "call", "t")
    with pytest.raises(ValueError, match=repr(phase)):
        progress.update("r", phase=phase)
    assert progress.get("r")["phase"] == "running"


@pytest.mark.parametrize("phase", ["queued", "staging", "running", "reporting"])
def test_finish_refuses_an_unfinished_phase(phase):
    progress.begin("r", "call", "t")
    with pytest.raises(ValueError, match=repr(phase)):
        progress.finish("r", phase)
    assert progress.get("r")["phase"] == "running"


def test_an_unknown_id_is_ignored_by_update_and_finish():
    progress.update("nobody", phase="running", detail="x")
    progress.finish("nobody", "done")
    assert progress.records() == []


def test_the_first_finish_stands_and_a_finished_record_takes_no_update():
    progress.begin("r", "call", "t")
    progress.finish("r", "done", detail="ok")
    progress.finish("r", "failed", detail="late")
    progress.update("r", detail="later still")
    view = progress.get("r")
    assert (view["phase"], view["detail"]) == ("done", "ok")


def test_begin_replaces_the_record_of_its_id():
    progress.begin("r", "job", "first", extra={"a": 1})
    progress.finish("r", "failed")
    progress.begin("r", "call", "second", phase="queued")
    [view] = progress.records()
    assert (view["kind"], view["name"], view["phase"], view["extra"]) == (
        "call",
        "second",
        "queued",
        {},
    )


def test_a_superseded_records_token_never_touches_its_replacement():
    """A newer submission replaces a job; the old run's late outcome is ignored."""
    first = progress.begin("compile:a.ivy", "job", "compile")
    second = progress.begin("compile:a.ivy", "job", "compile")
    assert isinstance(first, int) and isinstance(second, int)
    assert first != second

    progress.update("compile:a.ivy", detail="the old run's", token=first)
    progress.finish("compile:a.ivy", "done", token=first)
    view = progress.get("compile:a.ivy")
    assert (view["phase"], view["detail"]) == ("running", None)

    progress.update("compile:a.ivy", detail="its own", token=second)
    progress.finish("compile:a.ivy", "done", token=second)
    view = progress.get("compile:a.ivy")
    assert (view["phase"], view["detail"]) == ("done", "its own")


def test_tokens_are_unique_and_no_token_reaches_the_current_record():
    tokens = [progress.begin(f"r-{n}", "call", "t") for n in range(5)]
    assert len(set(tokens)) == 5

    progress.update("r-0", detail="untokened")
    progress.finish("r-0", "done")
    view = progress.get("r-0")
    assert (view["phase"], view["detail"]) == ("done", "untokened")


def test_update_merges_extra_and_a_none_detail_clears_it():
    progress.begin("r", "call", "t", detail="first", extra={"a": 1})
    progress.update("r", extra={"b": 2})
    assert progress.get("r")["detail"] == "first"
    progress.update("r", detail=None)
    view = progress.get("r")
    assert view["extra"] == {"a": 1, "b": 2}
    assert view["detail"] is None


def test_the_view_has_the_poll_shape_and_never_the_result(clock):
    progress.begin("r", "job", "build", budget=100.0, extra={"files": 3})
    clock.now += 30.04
    view = progress.get("r")
    assert set(view) == {
        "id",
        "kind",
        "name",
        "phase",
        "detail",
        "started_at",
        "elapsed_s",
        "budget_s",
        "budget_remaining_s",
        "extra",
    }
    assert (view["elapsed_s"], view["budget_s"], view["budget_remaining_s"]) == (
        30.0,
        100.0,
        70.0,
    )
    assert view["started_at"].endswith("+00:00") and len(view["started_at"]) == 25

    outcome = {"answer": 42}
    assert progress.claim("r", "fingerprint") is None
    progress.keep_result("r", outcome, stamp="stamp", size=13)
    progress.finish("r", "done")
    clock.now += 50.0
    view = progress.get("r")
    assert (view["elapsed_s"], view["budget_remaining_s"]) == (30.0, None)
    assert "result" not in view
    assert progress.stored_run("build", "fingerprint")["result"] is outcome
    assert progress.stored_run("build", "another") is None


def test_a_result_is_kept_only_by_a_run_that_claimed_its_call():
    """The slot's one path is keep_result, read back by stored_run."""
    progress.begin("r", "job", "build")

    with pytest.raises(TypeError):
        progress.finish("r", "done", result={"answer": 42})
    assert not hasattr(progress, "result_of")


def test_records_are_sorted_by_start(clock):
    progress.begin("b", "call", "second")
    clock.now -= 5.0
    progress.begin("a", "job", "first")
    assert [view["id"] for view in progress.records()] == ["a", "b"]
    assert [view["id"] for view in progress.records("b")] == ["b"]


# --- 2. a local call's record moves through its phases ----------------------


class _ReportingSpy:
    """A tool context whose metadata read notes the call's phase at that point.

    ``safe_tool`` reads the context's metadata after the body returned, while
    the result is shaped: the ``reporting`` phase.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.phases: list[str] = []

    def build_context_metadata(self) -> dict:
        self.phases.append(_only(self.name)["phase"])
        return {}


@pytest.mark.usefixtures("events")
async def test_a_long_local_call_moves_queued_running_reporting_done(monkeypatch):
    monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", "1")
    reset_config()
    hold, release = asyncio.Event(), asyncio.Event()
    entered = asyncio.Event()

    async def holder(timeout: float = 120.0):
        await hold.wait()
        return {"success": True}

    async def body(timeout: float = 120.0):
        entered.set()
        await release.wait()
        return {"success": True}

    spy = _ReportingSpy("ivy_probe_long")
    first = asyncio.create_task(_tool("ivy_probe_holder", holder)())
    await _until(lambda: any(v["phase"] == "running" for v in progress.records()))
    second = asyncio.create_task(_tool("ivy_probe_long", body, ctx=spy)())
    try:
        await _until(
            lambda: any(v["name"] == "ivy_probe_long" for v in progress.records())
            and _only("ivy_probe_long")["detail"] is not None
        )
        queued = _only("ivy_probe_long")
        assert (queued["kind"], queued["phase"], queued["detail"]) == (
            "call",
            "queued",
            "waiting for a concurrency slot",
        )

        hold.set()
        await asyncio.wait_for(entered.wait(), timeout=5)
        running = _only("ivy_probe_long")
        assert (running["phase"], running["detail"]) == ("running", None)
        assert running["id"] == queued["id"]
    finally:
        hold.set()
        release.set()
        await first
        await second

    assert spy.phases == ["reporting"]
    done = _only("ivy_probe_long")
    assert (done["phase"], done["detail"]) == ("done", None)
    assert done["budget_s"] == tools_mod._get_effective_timeout("ivy_probe_long")


# --- 3. retention ------------------------------------------------------------


def test_a_finished_record_stays_for_the_retention_and_then_goes(monkeypatch, clock):
    monkeypatch.setenv("IVY_LSP_PROGRESS_RETENTION", "60")
    reset_config()
    progress.begin("finished", "call", "t")
    progress.begin("open", "job", "j")
    progress.finish("finished", "done")

    clock.now += 59.9
    assert [view["id"] for view in progress.records()] == ["finished", "open"]

    clock.now += 0.2
    assert [view["id"] for view in progress.records()] == ["open"]
    assert progress.get("finished") is None

    clock.now += 100_000.0
    assert [view["id"] for view in progress.records()] == ["open"]


# --- 4. the heartbeat is rendered from the record ---------------------------


class _RecordingCtx:
    """A FastMCP context that records each frame beside the record it renders."""

    def __init__(self) -> None:
        self.beats: list[dict] = []

    async def report_progress(self, progress=None, total=None, message=None):
        [view] = progress_mod.progress.records()
        self.beats.append(
            {
                "progress": progress,
                "total": total,
                "message": message,
                "rendered": render_line(view),
            }
        )


@pytest.mark.usefixtures("events")
async def test_a_frame_is_the_records_line_with_the_bodys_detail(monkeypatch):
    from mcp.server.fastmcp.tools.base import Tool

    monkeypatch.setattr(tools_mod, "HEARTBEAT_INTERVAL_S", FAST)

    async def body(relative_path: str, timeout: int = 60) -> dict:
        await asyncio.sleep(FAST * 3)
        set_detail("isolate 3 of 16")
        await asyncio.sleep(FAST * 3)
        return {"ok": relative_path}

    tool = Tool.from_function(_tool("ivy_probe_beat", body), name="ivy_probe_beat")
    ctx = _RecordingCtx()
    await tool.run({"relative_path": "x.ivy"}, context=ctx)

    # One beat runs for the whole call, so a frame may fall while the call is
    # still queued or already reporting; what holds for every frame is that it
    # is the record's own line, and the body's detail reaches some frame.
    assert ctx.beats, "no heartbeat reached the context"
    assert all(beat["message"] == beat["rendered"] for beat in ctx.beats)
    assert all(beat["total"] is None for beat in ctx.beats)
    assert any(
        beat["message"].startswith("ivy_probe_beat — running: isolate 3 of 16, ")
        for beat in ctx.beats
    )


def test_render_line_names_the_detail_only_when_there_is_one():
    view = {"name": "ivy_verify", "phase": "queued", "detail": None, "elapsed_s": 12.6}
    assert render_line(view) == "ivy_verify — queued, 13s elapsed"
    view["detail"] = "waiting for a concurrency slot"
    assert render_line(view) == (
        "ivy_verify — queued: waiting for a concurrency slot, 13s elapsed"
    )


# --- 5. the closed-stream contract keeps its 5 s tail ------------------------


def test_the_tail_is_five_seconds_by_finish_age_whatever_the_retention(
    monkeypatch, clock
):
    monkeypatch.setenv("IVY_LSP_PROGRESS_RETENTION", "900")
    reset_config()
    progress.begin("ivy_verify-1-1", "call", "ivy_verify")
    progress.begin("job-1", "job", "builder")
    progress.finish("job-1", "done")
    clock.now += 2.0
    progress.finish("ivy_verify-1-1", "done")

    clock.now += 4.94
    assert progress.snapshot() == ([], [("ivy_verify", 4.9, "ivy_verify-1-1")])

    clock.now += 1.06
    assert progress.snapshot() == ([], [])
    assert {view["id"] for view in progress.records()} == {"ivy_verify-1-1", "job-1"}


@pytest.mark.parametrize("retention", ["0", "2"])
def test_a_retention_below_the_tail_never_shortens_the_tail(
    monkeypatch, clock, retention
):
    """The tail is decided by completion age within 5 s, never by presence.

    A record finished inside the tail stays for the closed-stream filter
    however short ``progress_retention`` is, through any registry call; the
    poll still lists it for the retention only.
    """
    monkeypatch.setenv("IVY_LSP_PROGRESS_RETENTION", retention)
    reset_config()
    progress.begin("ivy_verify-1-1", "call", "ivy_verify")
    progress.finish("ivy_verify-1-1", "done")
    clock.now += 4.0
    # Any registry call prunes first, as the next call's begin does.
    progress.begin("ivy_search-1-2", "call", "ivy_search")

    assert progress.snapshot() == (
        [("ivy_search", 0.0, "ivy_search-1-2")],
        [("ivy_verify", 4.0, "ivy_verify-1-1")],
    )
    assert [view["id"] for view in progress.records()] == ["ivy_search-1-2"]
    assert progress.get("ivy_verify-1-1") is None
    clock.now += 1.5
    assert progress.snapshot()[1] == []


def test_a_kept_result_is_read_back_within_the_retention_only(monkeypatch, clock):
    """A record held for the tail past the retention is never read back."""
    monkeypatch.setenv("IVY_LSP_PROGRESS_RETENTION", "2")
    reset_config()
    progress.begin("ivy_search-1-1", "call", "ivy_search")
    assert progress.claim("ivy_search-1-1", "fingerprint") is None
    progress.keep_result("ivy_search-1-1", {"hits": []}, stamp=None, size=11)
    progress.finish("ivy_search-1-1", "done")

    clock.now += 2.0
    assert progress.stored_run("ivy_search", "fingerprint")["id"] == "ivy_search-1-1"
    clock.now += 0.1
    assert progress.stored_run("ivy_search", "fingerprint") is None
    # Still held for the closed-stream tail.
    assert progress.snapshot()[1] == [("ivy_search", 2.1, "ivy_search-1-1")]


def test_the_snapshot_runs_over_unfinished_calls_only(clock):
    progress.begin("c-1", "call", "ivy_verify", phase="queued")
    progress.begin("j-1", "job", "builder")
    clock.now += 1.26
    assert progress.snapshot() == ([("ivy_verify", 1.3, "c-1")], [])


# --- 6. one call id for every record of a call -------------------------------


async def test_a_call_not_sent_and_run_here_keeps_one_id(held_host):
    async def body(timeout: float = 120.0):
        return {"success": True}

    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value=None,
    ):
        await _tool("ivy_probe_fallback", body)()

    rows = read_rows(held_host)
    (d_start,) = rows_of(rows, "delegation_start", "ivy_probe_fallback")
    (d_end,) = rows_of(rows, "delegation_end", "ivy_probe_fallback")
    (c_start,) = rows_of(rows, "call_start", "ivy_probe_fallback")
    (c_end,) = rows_of(rows, "call_end", "ivy_probe_fallback")
    assert d_end["status"] == "not_sent"
    record = _only("ivy_probe_fallback")
    assert record["phase"] == "done"
    ids = {row["call_id"] for row in (d_start, d_end, c_start, c_end)}
    assert ids == {record["id"]}
    # The host fields written at the send are set back: the call ran here.
    assert {
        key: record["extra"][key]
        for key in (
            "delegation",
            "delegation_reason",
            "port",
            "route",
            "host_session_id",
        )
    } == {
        "delegation": "not_sent",
        "delegation_reason": NOT_REACHED_REASON,
        "port": None,
        "route": None,
        "host_session_id": None,
    }
    assert d_end["payload"]["reason"] == NOT_REACHED_REASON


async def test_a_call_a_host_of_another_selection_is_not_sent_says_so(held_host):
    """The selection-mismatch path marks the record as the not-reached path does."""
    sidecar_client.set_sidecar_host_selection(
        _PORT, {"group": "another", "layers": ["another_stack"]}
    )

    async def body(timeout: float = 120.0):
        return {"success": True}

    with patch("ivy_lsp.mcp.tools.call_sidecar_once", new_callable=AsyncMock) as send:
        await _tool("ivy_probe_mismatch", body)()

    send.assert_not_awaited()
    rows = read_rows(held_host)
    (d_start,) = rows_of(rows, "delegation_start", "ivy_probe_mismatch")
    (d_end,) = rows_of(rows, "delegation_end", "ivy_probe_mismatch")
    (c_start,) = rows_of(rows, "call_start", "ivy_probe_mismatch")
    (c_end,) = rows_of(rows, "call_end", "ivy_probe_mismatch")
    assert d_end["status"] == "not_sent"
    record = _only("ivy_probe_mismatch")
    assert record["phase"] == "done"
    assert {row["call_id"] for row in (d_start, d_end, c_start, c_end)} == {
        record["id"]
    }
    extra = record["extra"]
    assert extra["delegation"] == "not_sent"
    assert extra["delegation_reason"] == d_end["payload"]["reason"]
    assert extra["delegation_reason"] == "the host holds another workspace selection"
    # Nothing was sent, so no host field was ever written.
    assert not {"port", "route", "host_session_id"} & set(extra)


async def test_a_sent_call_names_its_record_id_to_the_host(held_host):
    async def body(timeout: float = 120.0):
        raise AssertionError("a call sent to the host never runs here")

    reply = CallToolResult(content=[TextContent(type="text", text="done")])
    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value=reply,
    ) as send:
        await _tool("ivy_probe_sent", body)()

    record = _only("ivy_probe_sent")
    meta = send.call_args.kwargs["meta"]
    assert meta[caller_meta.META_KEY] == {
        "call_id": record["id"],
        "session_id": SESSION_ID,
    }
    rows = read_rows(held_host)
    (d_start,) = rows_of(rows, "delegation_start", "ivy_probe_sent")
    assert d_start["call_id"] == record["id"]
    assert rows_of(rows, "call_start", "ivy_probe_sent") == []
    assert record["phase"] == "done"
    assert record["detail"] == f"delegated to the LSP sidecar (port {_PORT}, own)"
    assert {
        key: record["extra"][key] for key in ("route", "port", "host_session_id")
    } == {"route": "own", "port": _PORT, "host_session_id": "host-session"}
    assert "delegation" not in record["extra"]


@pytest.mark.usefixtures("held_host")
async def test_a_call_sent_and_its_reply_lost_is_failed_with_the_seconds():
    async def body(timeout: float = 120.0):
        raise AssertionError("a call lost in flight is never re-run here")

    lost = LostInFlight(tool="ivy_probe_lost", elapsed_s=41.6, cause="closed")
    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value=lost,
    ):
        await _tool("ivy_probe_lost", body)()

    record = _only("ivy_probe_lost")
    assert (record["phase"], record["detail"]) == (
        "failed",
        "reply lost in flight after 42 s; the engine may still be running it",
    )


# --- 7. a host keeps its caller's ids ----------------------------------------


@pytest.mark.usefixtures("events")
async def test_a_host_call_keeps_its_callers_ids_in_extra():
    async def body(timeout: float = 120.0, test_file: str = ""):
        return {"success": True}

    meta = RequestParams.Meta.model_validate(
        {caller_meta.META_KEY: {"call_id": "deleg-1", "session_id": "caller-session"}}
    )
    mcp_ctx = SimpleNamespace(
        request_context=SimpleNamespace(meta=meta, request=object())
    )

    await _tool("ivy_probe_hosted", body)(test_file="a.ivy", mcp_ctx=mcp_ctx)

    extra = _only("ivy_probe_hosted")["extra"]
    assert extra["caller_call_id"] == "deleg-1"
    assert extra["caller_session"] == "caller-session"
    assert extra["args"] == {"test_file": "a.ivy"}


# --- the ways out of the wrapper ---------------------------------------------


@pytest.mark.usefixtures("events")
async def test_a_call_refused_for_its_timeout_gets_no_record():
    async def body(timeout: float = 120.0):
        return {"success": True}

    budget = tools_mod._get_effective_timeout("ivy_probe_refused")
    await _tool("ivy_probe_refused", body)(timeout=budget + 1)

    assert progress.records() == []
    assert get_call_id() is None


@pytest.mark.usefixtures("events")
async def test_a_call_refused_by_the_install_gate_is_failed(monkeypatch):
    record_install(
        monkeypatch,
        IvyInstall(
            origin="/elsewhere/ivy/ivy_check.py",
            stdlib="/elsewhere/ivy/include/1.7",
            canonical_root="/work/panther_ivy",
            match=False,
            process="mcp",
        ),
    )
    monkeypatch.setenv("IVY_LSP_REFUSE_ON_MISMATCH", "1")
    reset_config()

    async def body(timeout: float = 120.0):
        return {"success": True}

    await _tool("ivy_compile", body)()

    record = _only("ivy_compile")
    assert (record["phase"], record["detail"]) == (
        "failed",
        "refused: ivy_install_mismatch",
    )


@pytest.mark.usefixtures("events")
async def test_a_body_that_raises_is_failed_and_a_cancelled_call_cancelled():
    async def raises(timeout: float = 120.0):
        raise ValueError("the body failed")

    await _tool("ivy_probe_raises", raises)()
    failed = _only("ivy_probe_raises")
    assert (failed["phase"], failed["detail"]) == ("failed", "internal_error")

    entered, release, exited = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def waits(timeout: float = 120.0):
        entered.set()
        try:
            await release.wait()
            return {"success": True}
        finally:
            exited.set()

    task = asyncio.create_task(_tool("ivy_probe_cancelled", waits)())
    await asyncio.wait_for(entered.wait(), timeout=5)
    task.cancel()
    await task
    assert _only("ivy_probe_cancelled")["phase"] == "cancelled"
    # The body runs in a child task the cancel does not reach; let it end so
    # the loop closes with nothing pending.
    release.set()
    await asyncio.wait_for(exited.wait(), timeout=5)
    assert get_call_id() is None


# --- 8. set_detail outside a call ---------------------------------------------


def test_set_detail_outside_a_call_does_nothing_and_mints_no_id():
    progress.begin("someone-else", "call", "t", detail="theirs")
    assert get_call_id() is None

    set_detail("isolate 1 of 2")

    assert get_call_id() is None
    assert [view["detail"] for view in progress.records()] == ["theirs"]


def test_set_detail_names_the_record_of_the_current_call():
    progress.begin("c-1", "call", "t")
    with call_context("c-1"):
        set_detail("isolate 2 of 4")
    with call_context("not-registered"):
        set_detail("ignored")
    assert [(v["id"], v["detail"]) for v in progress.records()] == [
        ("c-1", "isolate 2 of 4")
    ]


# --- 9. a detail read when the view is taken ----------------------------------


def test_a_callable_detail_is_read_at_view_time_outside_the_lock():
    position = [3]

    def detail() -> str:
        # Taking another view here would deadlock under the registry's lock.
        progress.get("other")
        return f"position {position[0]} in the compile queue"

    progress.begin("r", "job", "compile", phase="queued", detail=detail)
    seen: list = []
    reader = threading.Thread(target=lambda: seen.append(progress.get("r")))
    reader.start()
    reader.join(5)
    assert not reader.is_alive(), "reading the detail deadlocked"
    assert seen[0]["detail"] == "position 3 in the compile queue"

    position[0] = 1
    assert progress.get("r")["detail"] == "position 1 in the compile queue"


def test_a_raising_detail_reads_as_none_and_warns(caplog):
    def detail() -> str:
        raise RuntimeError("the queue is gone")

    progress.begin("r", "job", "compile", detail=detail)
    with caplog.at_level(logging.WARNING, logger="ivy_lsp.infra.progress"):
        view = progress.get("r")

    assert view["detail"] is None
    [warning] = [r for r in caplog.records if r.name == "ivy_lsp.infra.progress"]
    assert warning.levelno == logging.WARNING
    assert "job r" in warning.getMessage()
    assert warning.exc_info is not None


# ---------------------------------------------------------------------------
# A call that is collected finishes its record on the thread that collects
# ---------------------------------------------------------------------------

_KEPT = {"stamp": None, "size": 1}
_READS_AND_WRITES = {
    "begin": lambda registry: registry.begin("new", "job", "index"),
    "update": lambda registry: registry.update("open", extra={"file": "a"}),
    "finish": lambda registry: registry.finish("open", "done"),
    "claim": lambda registry: registry.claim("open", "another"),
    "keep-result": lambda registry: registry.keep_result("open", {}, **_KEPT),
    "stored-run": lambda registry: registry.stored_run("ivy_verify", "same"),
    "stored-bytes": lambda registry: registry.stored_bytes(),
    "records": lambda registry: registry.records(),
    "get": lambda registry: registry.get("recent"),
    "snapshot": lambda registry: registry.snapshot(),
}


@pytest.mark.parametrize("act", _READS_AND_WRITES.values(), ids=_READS_AND_WRITES)
def test_a_call_can_be_collected_at_each_step_of_the_registry(act, monkeypatch):
    """The lost call's finish also drops the calls that ended long ago."""
    clock = RegistryClock()
    monkeypatch.setattr(
        progress_mod, "time", SimpleNamespace(monotonic=clock.monotonic)
    )

    kept_for = get_config().progress_retention

    def finish_the_lost_call():
        clock.now += kept_for
        registry.finish("lost", "failed")

    for step in itertools.count():
        registry = progress_mod.ProgressRegistry()
        for name in ("old", "recent", "lost", "open"):
            registry.begin(name, "call", "ivy_verify")
            registry.claim(name, f"call {name}")
        registry.keep_result("open", {}, **_KEPT)
        registry.finish("old", "done")
        clock.now += 0.6 * kept_for
        registry.finish("recent", "done")
        clock.now += 0.6 * kept_for
        if not run_with_a_reentry(
            lambda: act(registry),
            finish_the_lost_call,
            step,
            filename=progress_mod.__file__,
        ):
            break
        held = {view["id"] for view in registry.records()}
        assert "lost" in held and not held & {"old", "recent"}
    assert step > 20
