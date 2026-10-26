"""Every MCP tool call is recorded, its waits are split out, and a delegated call joins its host's.

ivy-lsp-performance 14 (its ticket 04's R2, R5, R6 and R8): ``call_start``/``call_end`` and
the delegation rows are written whatever ``debug_log`` says; each early exit writes both call
rows; ``call_end`` carries the queue, executor and parser-lock waits of the call's work; a
delegator sends its call id and session id in ``_meta`` and the host writes them on its rows.
"""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from mcp.types import CallToolResult, RequestParams, TextContent

from ivy_lsp.core import environment as ivy_environment
from ivy_lsp.core.environment import IvyInstall
from ivy_lsp.core.parsing.parser_session import ParserSession
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability import reset_session_logger, reset_session_pin
from ivy_lsp.infra.observability.core import call_context, get_call_id
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import tools as tools_mod
from ivy_lsp.mcp.tools import _try_sidecar_delegation, caller_meta, safe_tool
from tests.helpers.session_rows import (
    SESSION_ID,
    enable_session_rows,
    read_rows,
    rows_of,
)

pytestmark = pytest.mark.unit

_PORT = 19848
_HELD_S = 0.3


@pytest.fixture
def events(monkeypatch, tmp_path):
    """Rows on, ``debug_log`` off, and no sidecar host: a call runs here."""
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


def _tool(name: str, body):
    body.__name__ = name
    body.__qualname__ = name
    return safe_tool(body)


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


async def test_a_local_call_writes_both_rows_with_debug_log_off(events):
    async def body(timeout: float = 120.0, test_file: str = ""):
        return {"success": True}

    await _tool("ivy_probe_plain", body)(test_file="a.ivy")

    rows = read_rows(events)
    (start,) = rows_of(rows, "call_start", "ivy_probe_plain")
    (end,) = rows_of(rows, "call_end", "ivy_probe_plain")
    assert start["status"] == "started"
    assert end["status"] == "ok"
    assert start["call_id"] == end["call_id"]


async def test_a_call_refused_for_its_timeout_writes_both_rows(events):
    ran: list = []

    async def body(timeout: float = 120.0):
        ran.append(timeout)
        return {"success": True}

    await _tool("ivy_probe_refused", body)(timeout=10**9)

    rows = read_rows(events)
    (start,) = rows_of(rows, "call_start", "ivy_probe_refused")
    (end,) = rows_of(rows, "call_end", "ivy_probe_refused")
    assert ran == []
    assert start["call_id"] == end["call_id"]
    assert end["status"] == "refused"
    assert end["payload"]["reason"] == "timeout_refused"


async def test_a_call_refused_by_the_install_gate_writes_both_rows(events, monkeypatch):
    # This process's Ivy install is not the canonical one, and the gate refuses.
    monkeypatch.setattr(
        ivy_environment,
        "_recorded_install",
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
    ran: list = []

    async def body(timeout: float = 120.0):
        ran.append(timeout)
        return {"success": True}

    await _tool("ivy_compile", body)()

    rows = read_rows(events)
    (start,) = rows_of(rows, "call_start", "ivy_compile")
    (end,) = rows_of(rows, "call_end", "ivy_compile")
    assert ran == []
    assert start["call_id"] == end["call_id"]
    assert end["status"] == "refused"
    assert end["payload"]["reason"] == "install_gate"


async def test_a_call_that_waits_out_its_queue_slot_writes_its_end_row(
    events, monkeypatch
):
    async def body(timeout: float = 120.0):
        return {"success": True}

    # No slot ever frees, and the budget is short: the call waits half of it.
    monkeypatch.setattr(tools_mod, "_tool_semaphore", asyncio.Semaphore(0))
    with patch("ivy_lsp.mcp.tools._get_effective_timeout", return_value=0.2):
        await _tool("ivy_probe_queued", body)()

    (end,) = rows_of(read_rows(events), "call_end", "ivy_probe_queued")
    assert end["status"] == "incomplete"
    assert end["payload"]["reason"] == "queue_timeout"
    assert end["payload"]["queue_ms"] >= 80


async def test_a_calls_work_runs_under_its_call_id_and_its_end_row_carries_its_waits(
    events, tmp_path, monkeypatch
):
    from ivy_lsp.mcp.server import McpServerState

    monkeypatch.setenv("IVY_LSP_PREWARM_MODEL", "0")
    monkeypatch.setenv("IVY_LSP_PREWARM_GRAPH", "0")
    state = McpServerState(root=str(tmp_path / "root"))
    executor = state.build_tool_context().tool_executor

    def locked() -> str | None:
        with ParserSession(holder="test-tool"):
            pass
        return get_call_id()

    async def body(timeout: float = 120.0):
        ran_as = await asyncio.get_running_loop().run_in_executor(executor, locked)
        return {"success": True, "ran_as": ran_as}

    try:
        holder = _hold_parser_lock_for(_HELD_S)
        result = await _tool("ivy_probe_waits", body)()
        holder.join(5)
    finally:
        executor.shutdown(wait=False)

    (end,) = rows_of(read_rows(events), "call_end", "ivy_probe_waits")
    structured = getattr(result, "structuredContent", None) or result
    assert structured["ran_as"] == end["call_id"]
    assert end["payload"]["parser_lock_ms"] >= _HELD_S * 1000 * 0.5
    assert end["payload"]["executor_ms"] >= 0
    assert end["payload"]["queue_ms"] >= 0


async def test_the_tool_executor_runs_a_job_under_its_submitters_call_id(
    tmp_path, monkeypatch
):
    from ivy_lsp.mcp.server import McpServerState

    monkeypatch.setenv("IVY_LSP_PREWARM_MODEL", "0")
    monkeypatch.setenv("IVY_LSP_PREWARM_GRAPH", "0")
    state = McpServerState(root=str(tmp_path))
    executor = state.build_tool_context().tool_executor
    try:
        with call_context("call-tool"):
            seen = executor.submit(get_call_id).result(5)
    finally:
        executor.shutdown(wait=False)

    assert seen == "call-tool"


async def test_a_delegator_sends_its_call_id_and_session_and_records_the_pair_with_debug_log_off(
    events,
):
    sidecar_client.set_sidecar_route((_PORT, sidecar_client.ROUTE_OWN))
    sidecar_client.set_sidecar_host_session(_PORT, "host-session")
    sidecar_client.set_sidecar_host_selection(_PORT, {"group": None, "layers": []})
    reply = CallToolResult(content=[TextContent(type="text", text="done")])

    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value=reply,
    ) as send:
        await _try_sidecar_delegation("ivy_verify", {"test_file": "t.ivy"}, 900.0)

    rows = read_rows(events)
    (start,) = rows_of(rows, "delegation_start", "ivy_verify")
    rows_of(rows, "delegation_end", "ivy_verify")
    meta = send.call_args.kwargs["meta"]
    assert meta[caller_meta.META_KEY] == {
        "call_id": start["call_id"],
        "session_id": SESSION_ID,
    }
    assert "ivy-lsp/full-output" in meta


async def test_a_host_writes_its_callers_call_id_and_session_on_both_rows(events):
    async def body(timeout: float = 120.0):
        return {"success": True}

    meta = RequestParams.Meta.model_validate(
        {caller_meta.META_KEY: {"call_id": "deleg-1", "session_id": "caller-session"}}
    )
    mcp_ctx = SimpleNamespace(
        request_context=SimpleNamespace(meta=meta, request=object())
    )

    await _tool("ivy_probe_hosted", body)(mcp_ctx=mcp_ctx)

    rows = read_rows(events)
    (start,) = rows_of(rows, "call_start", "ivy_probe_hosted")
    (end,) = rows_of(rows, "call_end", "ivy_probe_hosted")
    for row in (start, end):
        assert row["payload"]["caller_call_id"] == "deleg-1"
        assert row["payload"]["caller_session"] == "caller-session"
