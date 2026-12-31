"""A delegated call is recorded by the delegator, in its own session's folder.

The process that sends a tool call to a sidecar host writes a
``delegation_start`` row before the send and a ``delegation_end`` row once the
outcome is known, into its own event file. The rows name the host's port,
whether the host is the session's own Language Server or the workspace slot's,
and the session id the host logs under, read from the host's ``/health``
answer. ``call_start`` and ``call_end`` keep one meaning: a tool ran in this
process. The host's own record of the call is unchanged.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from mcp.types import CallToolResult, TextContent

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability.session import (
    pin_session_id,
    reset_session_logger,
    reset_session_pin,
)
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import server as server_mod
from ivy_lsp.mcp.client import LostInFlight
from ivy_lsp.mcp.tools import _try_sidecar_delegation, safe_tool
from tests.helpers.reply import reply_header
from tests.helpers.sidecar_health import serve_health

pytestmark = pytest.mark.unit

_PORT = 19847
_DELEGATOR = "delegator-session"
_HOST = "host-session"
_ENV_PREFIXES = ("IVY_LSP_TOOL_TIMEOUT_", "IVY_LSP_SIDECAR_")
_ENV_NAMES = ("IVY_LSP_DELEGATION_MARGIN", "IVY_WORKSPACE_ROOT", "IVY_SESSION_ID")


@pytest.fixture(autouse=True)
def delegator(monkeypatch, tmp_path):
    """A delegator with debug logging on, its event file under *tmp_path*."""
    for name in list(os.environ):
        if name.startswith(_ENV_PREFIXES) or name in _ENV_NAMES:
            monkeypatch.delenv(name, raising=False)
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(root))
    monkeypatch.setenv("IVY_LSP_DEBUG_LOG", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    monkeypatch.chdir(tmp_path)
    old_route = sidecar_client.get_sidecar_route()
    sidecar_client.set_sidecar_route(None)
    sidecar_client.set_sidecar_host_session(None, None)
    # The host on _PORT holds no workspace, as the caller does: a call is sent.
    sidecar_client.set_sidecar_host_selection(_PORT, {"group": None, "layers": []})
    reset_config()
    reset_session_logger()
    reset_session_pin()
    pin_session_id(_DELEGATOR)
    yield tmp_path
    sidecar_client.set_sidecar_route(old_route)
    sidecar_client.set_sidecar_host_session(None, None)
    sidecar_client.set_sidecar_host_selection(None, None)
    reset_config()
    reset_session_logger()
    reset_session_pin()


def _rows(tmp_path: Path, session_id: str = _DELEGATOR) -> list[dict]:
    path = tmp_path / "obs" / "sessions" / session_id / "events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _of(rows: list[dict], *event_types: str) -> list[dict]:
    return [row for row in rows if row["event_type"] in event_types]


def _hold_host(rule: str = sidecar_client.ROUTE_OWN, host: str | None = _HOST):
    sidecar_client.set_sidecar_route((_PORT, rule))
    sidecar_client.set_sidecar_host_session(_PORT, host)


def _reply(status: str = "PASS", reason: str | None = None) -> CallToolResult:
    outcome = {"tool": "ivy_verify", "status": status, "reason": reason}
    return CallToolResult(
        content=[TextContent(type="text", text="done")],
        structuredContent={"success": status == "PASS", "outcome": outcome},
    )


def _tool(name: str, calls: list):
    """A ``safe_tool``-wrapped handler named *name* that records each local run."""

    async def body(timeout: float = 120.0, test_file: str = ""):
        calls.append(test_file)
        return {"success": True, "ran": "locally"}

    body.__name__ = name
    body.__qualname__ = name
    return safe_tool(body)


async def _delegate(result, kwargs=None):
    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value=result,
    ):
        return await _try_sidecar_delegation(
            "ivy_verify",
            kwargs or {"test_file": "t.ivy"},
            900.0,
            call_id="test-call-21",
        )


# ---------------------------------------------------------------------------
# The delegator's rows
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_returned_call_writes_the_pair_naming_the_host(delegator, monkeypatch):
    # The production path: the delegator renders the host's dict to markdown.
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    reset_config()
    _hold_host()
    reply = _reply()

    result = await _delegate(reply)
    # The delegator answers its client on stdio: the host's outcome reaches it
    # in the reply header.
    passed_on = reply_header(result)["outcome"]
    host = reply.structuredContent["outcome"]
    assert (passed_on["status"], passed_on["reason"]) == (
        host["status"],
        host["reason"],
    )

    rows = _rows(delegator)
    (start,) = _of(rows, "delegation_start")
    (end,) = _of(rows, "delegation_end")
    assert start["session_id"] == _DELEGATOR
    assert start["name"] == "ivy_verify"
    assert start["status"] == "started"
    assert start["payload"]["port"] == _PORT
    assert start["payload"]["route"] == "own"
    assert start["payload"]["host_session_id"] == _HOST
    assert start["payload"]["kwargs"] == {"test_file": "t.ivy"}
    assert end["status"] == "returned"
    assert end["payload"]["outcome"] == "PASS"
    assert end["payload"]["port"] == _PORT
    assert end["payload"]["host_session_id"] == _HOST
    assert end["duration_ms"] >= 0
    assert start["call_id"] and start["call_id"] == end["call_id"]
    assert _of(rows, "call_start", "call_end") == []


@pytest.mark.asyncio
async def test_a_failing_result_is_still_returned_and_carries_its_outcome(delegator):
    _hold_host(rule=sidecar_client.ROUTE_SLOT)

    await _delegate(_reply(status="FAIL", reason="assertion_failed"))

    (start,) = _of(_rows(delegator), "delegation_start")
    (end,) = _of(_rows(delegator), "delegation_end")
    assert start["payload"]["route"] == "slot"
    assert end["status"] == "returned"
    assert end["payload"]["outcome"] == "FAIL"
    assert end["payload"]["reason"] == "assertion_failed"


@pytest.mark.asyncio
async def test_a_result_with_no_outcome_is_returned_with_a_null_outcome(delegator):
    _hold_host()

    await _delegate(CallToolResult(content=[TextContent(type="text", text="x")]))

    (end,) = _of(_rows(delegator), "delegation_end")
    assert end["status"] == "returned"
    assert end["payload"]["outcome"] is None


@pytest.mark.asyncio
async def test_a_call_not_sent_writes_the_pair_then_runs_locally(delegator):
    _hold_host()
    calls: list = []
    handler = _tool("ivy_verify", calls)

    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once", new_callable=AsyncMock, return_value=None
    ):
        await handler(test_file="t.ivy")

    rows = _rows(delegator)
    assert calls == ["t.ivy"]
    assert [row["event_type"] for row in rows if row["channel"] == "mcp"] == [
        "delegation_start",
        "delegation_end",
        "call_start",
        "call_end",
    ]
    (end,) = _of(rows, "delegation_end")
    assert end["status"] == "not_sent"
    assert "reason" in end["payload"] and end["payload"]["reason"]
    assert "outcome" not in end["payload"]


@pytest.mark.asyncio
async def test_a_call_lost_in_flight_writes_an_end_row_that_says_so(delegator):
    _hold_host()

    result = await _delegate(
        LostInFlight(tool="ivy_verify", elapsed_s=3.0, cause="the deadline")
    )

    assert result.isError
    (end,) = _of(_rows(delegator), "delegation_end")
    assert end["status"] == "lost"
    assert end["payload"]["host_session_id"] == _HOST


@pytest.mark.asyncio
async def test_a_cancel_during_the_wait_writes_cancelled_and_propagates(delegator):
    _hold_host()

    async def hang(*_args, **_kwargs):
        await asyncio.sleep(3600)

    with patch("ivy_lsp.mcp.tools.call_sidecar_once", side_effect=hang):
        task = asyncio.ensure_future(
            _try_sidecar_delegation(
                "ivy_verify", {"test_file": "t.ivy"}, 900.0, call_id="test-call-22"
            )
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    (end,) = _of(_rows(delegator), "delegation_end")
    assert end["status"] == "cancelled"


@pytest.mark.asyncio
async def test_a_host_that_reported_no_session_is_named_null(delegator):
    _hold_host(host=None)

    await _delegate(_reply())

    (start,) = _of(_rows(delegator), "delegation_start")
    assert "host_session_id" in start["payload"]
    assert start["payload"]["host_session_id"] is None


@pytest.mark.asyncio
async def test_a_host_id_recorded_for_another_port_is_not_used(delegator):
    sidecar_client.set_sidecar_route((_PORT, sidecar_client.ROUTE_OWN))
    sidecar_client.set_sidecar_host_session(_PORT + 1, _HOST)

    await _delegate(_reply())

    (start,) = _of(_rows(delegator), "delegation_start")
    assert start["payload"]["host_session_id"] is None


@pytest.mark.asyncio
async def test_no_rows_when_no_host_is_held(delegator):
    calls: list = []

    await _tool("ivy_verify", calls)(test_file="t.ivy")

    assert calls == ["t.ivy"]
    assert _of(_rows(delegator), "delegation_start", "delegation_end") == []


@pytest.mark.asyncio
async def test_no_rows_for_a_tool_that_always_runs_locally(delegator):
    _hold_host()

    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once", new_callable=AsyncMock
    ) as mock_call:
        assert (
            await _try_sidecar_delegation(
                "ivy_workflow_state", {"action": "get"}, 10.0, call_id="test-call-23"
            )
            is None
        )

    mock_call.assert_not_called()
    assert _of(_rows(delegator), "delegation_start", "delegation_end") == []


@pytest.mark.asyncio
async def test_the_pair_is_written_with_debug_logging_off_too(delegator, monkeypatch):
    # ivy-lsp-performance 04, R2: the rows are written whatever debug_log says.
    monkeypatch.setenv("IVY_LSP_DEBUG_LOG", "0")
    reset_config()
    reset_session_logger()
    _hold_host()

    await _delegate(_reply())

    rows = _rows(delegator)
    assert [r["status"] for r in _of(rows, "delegation_start")] == ["started"]
    assert [r["status"] for r in _of(rows, "delegation_end")] == ["returned"]


# ---------------------------------------------------------------------------
# The host's id: /health carries it, the monitor keeps it with the port
# ---------------------------------------------------------------------------


async def _health_body() -> dict:
    from ivy_lsp.mcp.sidecar import _health_middleware_factory

    class MockCtx:
        root = "/tmp/test-workspace"

        def get_model_status(self):
            return {"state": "ready"}

    middleware = _health_middleware_factory(MockCtx(), start_time=0.0, owner_pid=4242)
    sent = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        sent.append(message)

    await middleware({"type": "http", "path": "/health"}, receive, send)
    (body,) = [m["body"] for m in sent if m["type"] == "http.response.body"]
    return json.loads(body)


@pytest.mark.asyncio
async def test_health_names_the_session_the_host_logs_under():
    body = await _health_body()

    assert body["session_id"] == _DELEGATOR
    keys = list(body)
    assert keys.index("session_id") == keys.index("claude_code_pid") + 1


@pytest.mark.asyncio
async def test_health_session_is_null_when_the_host_resolved_none():
    reset_session_pin()
    pin_session_id(None)

    body = await _health_body()

    assert "session_id" in body
    assert body["session_id"] is None


@pytest.mark.asyncio
async def test_the_monitor_keeps_the_hosts_session_with_the_port(monkeypatch):
    root = "/ws"

    body = {"workspace_root": root, "claude_code_pid": None, "session_id": _HOST}
    serve_health(monkeypatch, lambda _port: body)
    monkeypatch.setattr(sidecar_client, "read_port_file", lambda **_kw: _PORT)

    route = await server_mod._qualifying_route("hash", root, None, None)

    assert route == (_PORT, sidecar_client.ROUTE_SLOT)
    assert sidecar_client.sidecar_host_session(_PORT) == _HOST
    assert sidecar_client.sidecar_host_session(_PORT + 1) is None


@pytest.mark.asyncio
async def test_the_monitor_keeps_the_own_hosts_session_with_its_port(monkeypatch):
    root = "/ws"
    owner = 4242

    body = {"workspace_root": root, "claude_code_pid": owner, "session_id": _HOST}
    serve_health(monkeypatch, lambda _port: body)
    monkeypatch.setattr(sidecar_client, "read_session_slot", lambda _h, _p: _PORT)

    route = await server_mod._qualifying_route("hash", root, owner, None)

    assert route == (_PORT, sidecar_client.ROUTE_OWN)
    assert sidecar_client.sidecar_host_session(_PORT) == _HOST


@pytest.mark.asyncio
async def test_an_older_host_without_the_field_is_held_and_named_null(monkeypatch):
    root = "/ws"
    sidecar_client.set_sidecar_host_session(_PORT, "stale")

    body = {"workspace_root": root, "claude_code_pid": None}
    serve_health(monkeypatch, lambda _port: body)
    monkeypatch.setattr(sidecar_client, "read_port_file", lambda **_kw: _PORT)

    route = await server_mod._qualifying_route("hash", root, None, None)

    assert route == (_PORT, sidecar_client.ROUTE_SLOT)
    assert sidecar_client.sidecar_host_session(_PORT) is None
    assert await sidecar_client.validate_sidecar_workspace(_PORT, root) is True


# ---------------------------------------------------------------------------
# The host's own record of a call it runs is unchanged
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_host_records_a_call_it_runs_as_before(delegator):
    calls: list = []

    await _tool("ivy_verify", calls)(test_file="t.ivy")

    rows = [row for row in _rows(delegator) if row["channel"] == "mcp"]
    assert [row["event_type"] for row in rows] == ["call_start", "call_end"]
    assert rows[1]["status"] == "ok"
    assert "host_session_id" not in rows[0].get("payload", {})
