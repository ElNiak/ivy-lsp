"""A call is delegated only to a server holding the caller's selection.

A host states its workspace selection in its ``/health`` answer: the group's
name and the layers in scope, the layers empty when it holds no workspace. The
delegator keeps that answer with the port, at the polls it already makes, and
compares the layers in scope before it sends a call. Equal: the call is sent.
Different, or a host that states none: the call is not sent, the route line
names both selections, the delegation record closes ``not_sent`` with the
reason, and the call runs in this process. One rule for the session's own
Language Server and for the workspace slot's host.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from mcp.types import CallToolResult, TextContent

from ivy_lsp.core.workspace.active_workspace import (
    STARTING_WORKSPACE,
    ActiveWorkspace,
    describe_selection,
    selection_summary,
)
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability.session import (
    pin_session_id,
    reset_session_logger,
    reset_session_pin,
)
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import server as server_mod
from ivy_lsp.mcp.tools import _try_sidecar_delegation, safe_tool

pytestmark = pytest.mark.unit

_PORT = 19847
_DELEGATOR = "delegator-session"
_HOST = "host-session"
_ENV_PREFIXES = ("IVY_LSP_TOOL_TIMEOUT_", "IVY_LSP_SIDECAR_")
_ENV_NAMES = ("IVY_LSP_DELEGATION_MARGIN", "IVY_WORKSPACE_ROOT", "IVY_SESSION_ID")
_TOOLS_LOGGER = "ivy_lsp.mcp.tools"

_BGP_LAYERS = {"bgp", "bgp_tests"}
_APT_LAYERS = {"apt", "apt_tests"}


def _group(name: str, layers: set[str], set_by: str = "explicit") -> ActiveWorkspace:
    return ActiveWorkspace(
        active_group=name,
        active_layers=set(layers),
        active_tests=[],
        granularity="protocol",
        set_by=set_by,
    )


_BGP = _group("bgp", _BGP_LAYERS)
_APT = _group("apt", _APT_LAYERS)
_NONE = ActiveWorkspace.cleared()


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
    sidecar_client.set_sidecar_host_selection(None, None)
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


def _rows(tmp_path: Path) -> list[dict]:
    path = tmp_path / "obs" / "sessions" / _DELEGATOR / "events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _of(rows: list[dict], *event_types: str) -> list[dict]:
    return [row for row in rows if row["event_type"] in event_types]


class _Caller:
    """The delegator's tool context: its selection and what the stamp reads."""

    def __init__(self, selection: ActiveWorkspace | None):
        self.active_workspace = selection

    def build_context_metadata(self) -> dict:
        return {}


def _hold(host: ActiveWorkspace | None, rule: str = sidecar_client.ROUTE_OWN):
    """Hold a host on ``_PORT`` that states *host*; ``None`` states nothing."""
    sidecar_client.set_sidecar_route((_PORT, rule))
    sidecar_client.set_sidecar_host_session(_PORT, _HOST)
    sidecar_client.set_sidecar_host_selection(
        _PORT, None if host is None else selection_summary(host)
    )


def _reply() -> CallToolResult:
    outcome = {"tool": "ivy_search", "status": "PASS", "reason": None}
    return CallToolResult(
        content=[TextContent(type="text", text="done")],
        structuredContent={"success": True, "outcome": outcome},
    )


async def _delegate(caller: ActiveWorkspace | None, *, ctx_none: bool = False):
    """Offer one ``ivy_search`` call; return (result, the send mock)."""
    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value=_reply(),
    ) as send:
        result = await _try_sidecar_delegation(
            "ivy_search",
            {"query": "q"},
            120.0,
            ctx=None if ctx_none else _Caller(caller),
        )
    return result, send


def _route_lines(caplog) -> list[str]:
    """The ``-> local`` route lines, after checking no send line was logged.

    The delegation record's own ``-> sidecar not_sent`` line is left out: it
    is the record's, as for any call not sent.
    """
    lines = [
        r.getMessage()
        for r in caplog.records
        if r.name == _TOOLS_LOGGER and "[TOOL-ROUTE]" in r.getMessage()
    ]
    assert not [line for line in lines if "-> sidecar (port" in line]
    return [line for line in lines if "-> local" in line]


# ---------------------------------------------------------------------------
# The one helper both sides compute
# ---------------------------------------------------------------------------


def test_a_group_selection_states_its_name_and_sorted_layers():
    assert selection_summary(_BGP) == {"group": "bgp", "layers": ["bgp", "bgp_tests"]}


def test_no_workspace_states_a_null_group_and_no_layers():
    assert selection_summary(_NONE) == {"group": None, "layers": []}
    assert selection_summary(None) == {"group": None, "layers": []}


def test_a_selection_that_is_not_set_states_no_layers_whatever_it_lists():
    unset = ActiveWorkspace(
        active_group="bgp",
        active_layers=set(_BGP_LAYERS),
        active_tests=[],
        granularity="none",
        set_by="cleared",
    )
    assert selection_summary(unset) == {"group": None, "layers": []}


def test_a_selection_with_no_group_states_its_layers():
    fallback = ActiveWorkspace(
        active_group=None,
        active_layers={"quic_tests", "quic"},
        active_tests=["/r/quic_tests/t.ivy"],
        granularity="test",
        set_by="auto",
    )
    assert selection_summary(fallback) == {
        "group": None,
        "layers": ["quic", "quic_tests"],
    }


def test_a_selection_is_described_by_its_group_else_its_layers_else_none():
    assert describe_selection(selection_summary(_BGP)) == "bgp"
    assert describe_selection({"group": None, "layers": ["a", "b"]}) == "a, b"
    assert describe_selection(selection_summary(_NONE)) == "none"


# ---------------------------------------------------------------------------
# The host states its selection in /health
# ---------------------------------------------------------------------------


def _host_ctx(selection: ActiveWorkspace | None, *, restored: bool = True):
    """A sidecar tool context whose Language Server holds *selection*."""
    workspace_context = SimpleNamespace(
        active_workspace=selection if selection is not None else _NONE,
        selection_restored=restored,
    )
    server = SimpleNamespace(_workspace_context=workspace_context)

    class HostCtx:
        root = "/tmp/test-workspace"
        _lsp_server_ref = server

        def get_model_status(self):
            return {"state": "ready"}

    return HostCtx()


async def _health_body(ctx) -> dict:
    from ivy_lsp.mcp.sidecar import _health_middleware_factory

    middleware = _health_middleware_factory(ctx, start_time=0.0, owner_pid=4242)
    sent = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        sent.append(message)

    await middleware({"type": "http", "path": "/health"}, receive, send)
    (body,) = [m["body"] for m in sent if m["type"] == "http.response.body"]
    return json.loads(body)


@pytest.mark.asyncio
async def test_health_states_the_hosts_selection_after_its_session_id():
    body = await _health_body(_host_ctx(_BGP))

    assert body["selection"] == {"group": "bgp", "layers": ["bgp", "bgp_tests"]}
    keys = list(body)
    assert keys.index("selection") == keys.index("session_id") + 1


@pytest.mark.asyncio
async def test_health_states_no_workspace_as_a_null_group_and_no_layers():
    body = await _health_body(_host_ctx(_NONE))

    assert body["selection"] == {"group": None, "layers": []}


@pytest.mark.asyncio
async def test_health_reads_the_selection_live_at_each_answer():
    ctx = _host_ctx(_BGP)
    assert (await _health_body(ctx))["selection"]["group"] == "bgp"

    ctx._lsp_server_ref._workspace_context.active_workspace = _APT

    assert (await _health_body(ctx))["selection"]["group"] == "apt"


@pytest.mark.asyncio
async def test_health_states_nothing_before_the_host_restored_its_selection():
    body = await _health_body(_host_ctx(_BGP, restored=False))

    assert "selection" not in body


@pytest.mark.asyncio
async def test_health_states_nothing_for_a_context_with_no_language_server():
    class BareCtx:
        root = "/tmp/test-workspace"

        def get_model_status(self):
            return {"state": "ready"}

    body = await _health_body(BareCtx())

    assert "selection" not in body


def test_restoring_a_selection_marks_the_workspace_context_restored(tmp_path):
    from ivy_lsp.core.workspace.context import WorkspaceContext

    context = WorkspaceContext.detect_only(str(tmp_path))
    assert context.selection_restored is False

    context.load_active_workspace(None)

    assert context.selection_restored is True


# ---------------------------------------------------------------------------
# The monitor keeps the host's selection with the port, at no extra request
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("own", [False, True])
async def test_the_monitor_keeps_the_hosts_selection_with_the_port(monkeypatch, own):
    root = "/ws"
    owner = 4242 if own else None
    stated = {"group": "bgp", "layers": ["bgp", "bgp_tests"]}

    async def fetch(port):
        return {
            "workspace_root": root,
            "claude_code_pid": owner,
            "session_id": _HOST,
            "selection": stated,
        }

    monkeypatch.setattr(sidecar_client, "_fetch_health", fetch)
    if own:
        monkeypatch.setattr(sidecar_client, "read_session_slot", lambda _h, _p: _PORT)
    else:
        monkeypatch.setattr(sidecar_client, "read_port_file", lambda **_kw: _PORT)

    await server_mod._qualifying_route("hash", root, owner, None)

    assert sidecar_client.sidecar_host_selection(_PORT) == stated
    assert sidecar_client.sidecar_host_selection(_PORT + 1) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selection",
    [
        "missing",
        None,
        "bgp",
        {"group": "bgp"},
        {"group": "bgp", "layers": "bgp"},
        {"group": 3, "layers": ["bgp"]},
        {"group": "bgp", "layers": ["bgp", 3]},
    ],
)
async def test_a_host_that_states_no_usable_selection_is_kept_as_not_stated(
    monkeypatch, selection
):
    root = "/ws"
    sidecar_client.set_sidecar_host_selection(_PORT, {"group": None, "layers": []})
    body = {"workspace_root": root, "claude_code_pid": None, "session_id": _HOST}
    if selection != "missing":
        body["selection"] = selection

    async def fetch(port):
        return body

    monkeypatch.setattr(sidecar_client, "_fetch_health", fetch)
    monkeypatch.setattr(sidecar_client, "read_port_file", lambda **_kw: _PORT)

    route = await server_mod._qualifying_route("hash", root, None, None)

    assert route == (_PORT, sidecar_client.ROUTE_SLOT)
    assert sidecar_client.sidecar_host_selection(_PORT) is None


# ---------------------------------------------------------------------------
# The caller compares before it sends
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("rule", [sidecar_client.ROUTE_OWN, sidecar_client.ROUTE_SLOT])
async def test_equal_selections_send_the_call(rule):
    _hold(_BGP, rule)

    result, send = await _delegate(_BGP)

    send.assert_awaited_once()
    assert result is not None


@pytest.mark.asyncio
async def test_equal_means_the_same_layers_whatever_the_name_tests_or_origin():
    _hold(_group("bgp", _BGP_LAYERS, set_by=STARTING_WORKSPACE))
    caller = ActiveWorkspace(
        active_group="bgp",
        active_layers=set(_BGP_LAYERS),
        active_tests=["/r/bgp_tests/t.ivy"],
        granularity="test",
        set_by="auto",
    )

    _, send = await _delegate(caller)

    send.assert_awaited_once()


@pytest.mark.asyncio
async def test_the_same_name_with_other_layers_is_not_equal():
    _hold(_group("bgp", {"bgp"}))

    _, send = await _delegate(_BGP)

    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_both_holding_no_workspace_send_the_call():
    _hold(_NONE)

    _, send = await _delegate(_NONE)

    send.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_caller_context_without_a_selection_holds_no_workspace():
    _hold(_NONE)

    _, send = await _delegate(None, ctx_none=True)

    send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("rule", [sidecar_client.ROUTE_OWN, sidecar_client.ROUTE_SLOT])
async def test_different_selections_keep_the_call_local_and_say_why(
    delegator, caplog, rule
):
    _hold(_BGP, rule)

    with caplog.at_level(logging.DEBUG, logger=_TOOLS_LOGGER):
        result, send = await _delegate(_APT)

    assert result is None
    send.assert_not_awaited()
    assert _route_lines(caplog) == [
        f"[TOOL-ROUTE] ivy_search -> local (the host on port {_PORT} holds another "
        "selection: bgp; this session holds apt)"
    ]
    rows = _rows(delegator)
    (start,) = _of(rows, "delegation_start")
    (end,) = _of(rows, "delegation_end")
    assert start["payload"]["route"] == rule
    assert end["status"] == "not_sent"
    assert end["payload"]["reason"] == "the host holds another workspace selection"


@pytest.mark.asyncio
async def test_a_host_with_no_workspace_and_a_caller_with_one_keeps_it_local(caplog):
    _hold(_NONE)

    with caplog.at_level(logging.DEBUG, logger=_TOOLS_LOGGER):
        _, send = await _delegate(_APT)

    send.assert_not_awaited()
    assert _route_lines(caplog) == [
        f"[TOOL-ROUTE] ivy_search -> local (the host on port {_PORT} holds another "
        "selection: none; this session holds apt)"
    ]


@pytest.mark.asyncio
async def test_a_caller_with_no_workspace_and_a_host_with_one_keeps_it_local():
    _hold(_BGP)

    _, send = await _delegate(_NONE)

    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_host_that_states_nothing_keeps_the_call_local(delegator, caplog):
    _hold(None)

    with caplog.at_level(logging.DEBUG, logger=_TOOLS_LOGGER):
        result, send = await _delegate(_NONE)

    assert result is None
    send.assert_not_awaited()
    assert _route_lines(caplog) == [
        f"[TOOL-ROUTE] ivy_search -> local (the host on port {_PORT} states no "
        "selection; this session holds none)"
    ]
    (end,) = _of(_rows(delegator), "delegation_end")
    assert end["status"] == "not_sent"
    assert end["payload"]["reason"] == "the host states no workspace selection"


@pytest.mark.asyncio
async def test_a_selection_recorded_for_another_port_is_not_stated():
    sidecar_client.set_sidecar_route((_PORT, sidecar_client.ROUTE_OWN))
    sidecar_client.set_sidecar_host_selection(_PORT + 1, selection_summary(_BGP))

    _, send = await _delegate(_BGP)

    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_comparison_makes_no_request(monkeypatch):
    _hold(_BGP)
    fetches = []

    async def fetch(port):
        fetches.append(port)
        return None

    monkeypatch.setattr(sidecar_client, "_fetch_health", fetch)

    await _delegate(_BGP)
    await _delegate(_APT)

    assert fetches == []


@pytest.mark.asyncio
async def test_a_call_kept_local_runs_here_after_its_two_rows(delegator):
    _hold(_BGP)
    calls: list = []

    async def ivy_search(query: str = "", timeout: float = 120.0):
        calls.append(query)
        return {"success": True, "ran": "locally"}

    handler = safe_tool(ivy_search)

    with patch("ivy_lsp.mcp.tools.call_sidecar_once", new_callable=AsyncMock) as send:
        await handler(query="q")

    send.assert_not_awaited()
    assert calls == ["q"]
    rows = [row for row in _rows(delegator) if row["channel"] == "mcp"]
    assert [row["event_type"] for row in rows] == [
        "delegation_start",
        "delegation_end",
        "call_start",
        "call_end",
    ]
