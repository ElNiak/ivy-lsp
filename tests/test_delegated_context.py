"""A delegated result carries the calling session's ``_context``, with its route.

A delegator hands most tool calls to a sidecar host. The host's result is
stamped on the delegator's side with the delegator's own ``_context`` -- what a
local run of the same call would carry -- plus the route that ran it: the rule
the host was held by (``route``) and the session id the host logs under
(``host_session_id``). A host's own ``_context`` is replaced, and the
``delegation_end`` row says whether there was one. The text is rendered again
from the stamped result, so it opens with the context banner, whose
``Sidecar host`` part names the route. A local run carries no route.
"""

from __future__ import annotations

import contextlib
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
from ivy_lsp.mcp.client import LostInFlight
from ivy_lsp.mcp.outcome import parse_reply_header
from ivy_lsp.mcp.tools import _try_sidecar_delegation, full_output, safe_tool
from ivy_lsp.mcp.tools.formatters import format_error
from tests.helpers.reply import http_ctx, on_http, reply_header

pytestmark = pytest.mark.unit

_PORT = 19847
_DELEGATOR = "delegator-session"
_HOST = "host-session"
_ENV_PREFIXES = ("IVY_LSP_TOOL_TIMEOUT_", "IVY_LSP_SIDECAR_")
_ENV_NAMES = (
    "IVY_LSP_DELEGATION_MARGIN",
    "IVY_WORKSPACE_ROOT",
    "IVY_SESSION_ID",
    "IVY_LSP_RAW_JSON",
    "IVY_LSP_NO_CONTEXT_BANNER",
)

_CALLER_META = {
    "workspace": "bgp",
    "layers": ["bgp"],
    "set_by": "explicit",
    "files_in_scope": 51,
    "files_total": 646,
}
_CALLER_BANNER = "> **Workspace**: bgp (bgp) | **Files**: 51/646"
_OWN_PART = "**Sidecar host**: own, session host-session"


class _Caller:
    """The delegator's tool context: only what the stamp reads."""

    def __init__(self, meta: dict | None = None):
        self._meta = dict(_CALLER_META if meta is None else meta)

    def build_context_metadata(self) -> dict:
        return dict(self._meta)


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


def _end_row(tmp_path: Path) -> dict:
    path = tmp_path / "obs" / "sessions" / _DELEGATOR / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    (end,) = [row for row in rows if row["event_type"] == "delegation_end"]
    return end


def _hold_host(rule: str = sidecar_client.ROUTE_OWN, host: str | None = _HOST):
    sidecar_client.set_sidecar_route((_PORT, rule))
    sidecar_client.set_sidecar_host_session(_PORT, host)


def _host_reply(
    structured: dict | None = None, *, text: str = "rendered by the host", error=False
) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent=structured,
        isError=error,
    )


def _passing(tool: str = "ivy_verify", **extra) -> dict:
    return {
        "success": True,
        "outcome": {"tool": tool, "status": "PASS", "reason": None},
        **extra,
    }


async def _delegate(reply, tool="ivy_verify", ctx=None, kwargs=None, over_http=False):
    """Delegate one call; ``over_http`` answers as the delegated hop, dict kept.

    The delegator answers its own client on stdio, where the stamped
    ``_context`` reaches the reader as the reply header's banner. The dict it
    was rendered from rides only a reply answered on the delegated hop, which
    is how a test reads the stamp's composition whole.
    """
    with (
        patch(
            "ivy_lsp.mcp.tools.call_sidecar_once",
            new_callable=AsyncMock,
            return_value=reply,
        ),
        on_http() if over_http else contextlib.nullcontext(),
    ):
        return await _try_sidecar_delegation(
            tool,
            kwargs or {"relative_path": "t.ivy"},
            900.0,
            ctx=ctx,
            call_id="test-call-8",
        )


def _text(result: CallToolResult) -> str:
    (block,) = result.content
    return block.text


def _banner_lines(result: CallToolResult) -> list[str]:
    """The reply header's ``> `` lines: the banner its reader sees."""
    text = _text(result)
    assert parse_reply_header(text) is not None, text
    return [
        line for line in text.split("\n\n", 1)[0].split("\n") if line.startswith("> ")
    ]


# ---------------------------------------------------------------------------
# Every delegated tool: the caller's _context, the route, the banner
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["ivy_verify", "ivy_compile", "ivy_diagnostics"])
async def test_a_delegated_result_carries_the_callers_context_and_route(tool):
    _hold_host()

    result = await _delegate(_host_reply(_passing(tool)), tool=tool, ctx=_Caller())

    assert _banner_lines(result) == [f"{_CALLER_BANNER} | {_OWN_PART}"]
    assert reply_header(result)["outcome"]["status"] == "PASS"
    assert "rendered by the host" not in _text(result)
    over_http = await _delegate(
        _host_reply(_passing(tool)), tool=tool, ctx=_Caller(), over_http=True
    )
    assert over_http.structuredContent["_context"] == {
        **_CALLER_META,
        "route": "own",
        "host_session_id": _HOST,
    }


@pytest.mark.asyncio
async def test_a_slot_route_names_the_workspace_slot_and_its_host():
    _hold_host(rule=sidecar_client.ROUTE_SLOT, host="peer-session")

    result = await _delegate(_host_reply(_passing()), ctx=_Caller())

    banner = reply_header(result)["banner"]
    assert banner["Sidecar host"] == "workspace slot, session peer-session"
    assert "**Sidecar host**: workspace slot, session peer-session" in _text(result)


@pytest.mark.asyncio
async def test_a_port_with_no_rule_and_no_named_session_says_so():
    # The rule reads None when the monitor replaced the route between the port
    # read and the rule read.
    _hold_host(host=None)

    with patch("ivy_lsp.mcp.tools.sidecar_route_rule", return_value=None):
        result = await _delegate(_host_reply(_passing()), ctx=_Caller())
        over_http = await _delegate(
            _host_reply(_passing()), ctx=_Caller(), over_http=True
        )

    banner = reply_header(result)["banner"]
    assert banner["Sidecar host"] == "rule not recorded, session not named"
    assert over_http.structuredContent["_context"]["route"] is None
    assert over_http.structuredContent["_context"]["host_session_id"] is None


@pytest.mark.asyncio
async def test_the_stamp_reaches_a_call_made_through_safe_tool():
    _hold_host()

    async def ivy_compile(timeout: float = 120.0, relative_path: str = ""):
        raise AssertionError("a delegated call never runs locally")

    handler = safe_tool(ctx=_Caller())(ivy_compile)
    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value=_host_reply(_passing("ivy_compile")),
    ):
        result = await handler(relative_path="t.ivy")

    banner = reply_header(result)["banner"]
    assert banner["Workspace"] == "bgp (bgp)"
    assert banner["Sidecar host"] == "own, session host-session"


# ---------------------------------------------------------------------------
# What the stamp computes, and what it replaces
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_hosts_own_context_is_replaced_and_the_end_row_says_it_had_one(
    delegator,
):
    _hold_host()
    host_block = {"workspace": "quic", "layers": ["quic"], "set_by": "explicit"}

    result = await _delegate(_host_reply(_passing(_context=host_block)), ctx=_Caller())

    assert reply_header(result)["banner"]["Workspace"] == "bgp (bgp)"
    assert _end_row(delegator)["payload"]["host_context"] is True


@pytest.mark.asyncio
async def test_the_end_row_says_when_the_host_sent_no_context(delegator):
    _hold_host()

    await _delegate(_host_reply(_passing()), ctx=_Caller())

    assert _end_row(delegator)["payload"]["host_context"] is False


@pytest.mark.asyncio
async def test_the_stamp_reads_nothing_from_the_result_and_the_banner_names_its_scope():
    # What a coverage call read its path as is the result's own scope_reading,
    # said once there: the stamp is the caller's metadata and the route alone,
    # whatever older keys a host still sends, and the banner reads the reading.
    _hold_host()
    reading = {"path": "quic/quic_tests/x.ivy", "read_as": "test_scope", "files": 3}

    def coverage_reply():
        return _host_reply(
            _passing(
                "ivy_coverage",
                scope_role="client",
                scope="quic/quic_tests/x.ivy",
                include_closure_size=3,
                scope_reading=reading,
            )
        )

    kwargs = {"mode": "stats", "relative_path": "quic/quic_tests/x.ivy"}
    result = await _delegate(
        coverage_reply(), tool="ivy_coverage", ctx=_Caller(), kwargs=kwargs
    )
    over_http = await _delegate(
        coverage_reply(),
        tool="ivy_coverage",
        ctx=_Caller(),
        kwargs=kwargs,
        over_http=True,
    )

    assert over_http.structuredContent["_context"] == {
        **_CALLER_META,
        "route": "own",
        "host_session_id": _HOST,
    }
    assert _banner_lines(result) == [
        f"{_CALLER_BANNER} | **Scope**: quic/quic_tests/x.ivy (test scope, 3 files)"
        f" | {_OWN_PART}"
    ]
    assert "Mirror" not in _text(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ctx", [_Caller(meta={}), None], ids=["no-workspace", "no-ctx"]
)
async def test_a_caller_with_no_workspace_gets_the_route_alone(ctx):
    _hold_host()

    result = await _delegate(_host_reply(_passing()), ctx=ctx)
    over_http = await _delegate(_host_reply(_passing()), ctx=ctx, over_http=True)

    assert over_http.structuredContent["_context"] == {
        "route": "own",
        "host_session_id": _HOST,
    }
    assert _banner_lines(result) == [f"> {_OWN_PART}"]


@pytest.mark.asyncio
async def test_a_local_run_carries_no_route():
    async def ivy_compile(timeout: float = 120.0, relative_path: str = ""):
        return {"success": True}

    handler = safe_tool(ctx=_Caller())(ivy_compile)
    result = await handler(relative_path="t.ivy")
    over_http = await handler(relative_path="t.ivy", mcp_ctx=http_ctx())

    assert _banner_lines(result) == [_CALLER_BANNER]
    assert over_http.structuredContent["_context"] == _CALLER_META


# ---------------------------------------------------------------------------
# Results the stamp meets in other shapes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_result_with_no_structured_dict_gets_the_route_line_in_front(
    delegator,
):
    _hold_host()

    result = await _delegate(_host_reply(None, text="host text"), ctx=_Caller())

    assert result.structuredContent is None
    assert _text(result) == f"> {_OWN_PART}\n\nhost text"
    assert _end_row(delegator)["payload"]["host_context"] is False


@pytest.mark.asyncio
async def test_a_hosts_header_keeps_the_route_line_inside_it_as_one_line(delegator):
    """A host's reply header gets the route's banner after its outcome lines.

    The banner is one line, so every header line after it still reads.
    """
    _hold_host()
    host_text = (
        "**Outcome**: PASS\n"
        "**Evidence**: none, 1 evaluated, 1 discharged, 0 refuted, 0 skipped\n"
        "**Contract**: 1.0.0\n"
        "**Preserved**: not preserved: no protocol named\n"
        "**Isolate**: iso_a\n"
        "\n"
        "host body"
    )

    result = await _delegate(_host_reply(None, text=host_text), ctx=_Caller())

    lines = _text(result).split("\n")
    assert lines[2:4] == ["**Contract**: 1.0.0", f"> {_OWN_PART}"]
    header = parse_reply_header(_text(result))
    assert header is not None
    assert header["preserved_output"] == "not preserved: no protocol named"
    assert header["isolate"] == "iso_a"
    assert _text(result).endswith("\n\nhost body")


@pytest.mark.asyncio
async def test_a_hosts_error_envelope_is_stamped_and_its_text_kept_as_an_error():
    _hold_host()
    envelope = {
        "success": False,
        "tool": "ivy_verify",
        "message": "Tool queued too long (>450s). Other tools may be stuck.",
        "timeout": True,
        "outcome": {"tool": "ivy_verify", "status": "INCOMPLETE"},
    }

    result = await _delegate(_host_reply(dict(envelope), error=True), ctx=_Caller())
    over_http = await _delegate(
        _host_reply(dict(envelope), error=True), ctx=_Caller(), over_http=True
    )

    assert result.isError is True
    data = over_http.structuredContent
    assert data["_context"]["route"] == "own"
    assert data["_context"]["workspace"] == "bgp"
    # The envelope's own words, under the reply header that names the route.
    banner = reply_header(result)["banner"]
    assert banner == {
        "Workspace": "bgp (bgp)",
        "Files": "51/646",
        "Sidecar host": "own, session host-session",
    }
    assert _text(result).split("\n")[0] == "**Outcome**: INCOMPLETE"
    assert _text(result).endswith("\n\n" + format_error(data))


@pytest.mark.asyncio
async def test_a_reply_lost_in_flight_is_stamped_with_the_route():
    _hold_host(rule=sidecar_client.ROUTE_SLOT, host="peer-session")

    result = await _delegate(
        LostInFlight(tool="ivy_verify", elapsed_s=3.0, cause="the deadline"),
        ctx=_Caller(),
    )

    assert result.isError is True
    banner = reply_header(result)["banner"]
    assert banner["Sidecar host"] == "workspace slot, session peer-session"
    assert banner["Workspace"] == "bgp (bgp)"
    assert "Connection to the Ivy engine was lost" in _text(result)


@pytest.mark.asyncio
async def test_a_marked_verify_is_cut_and_stamped_in_one_render(delegator):
    _hold_host()
    run = _passing(raw_output="line\n" * 10, check_results={"total": 1})
    run[full_output.WHOLE_MARK] = {"part": False}

    # One call, on the delegated hop, so its one end row and its dict match.
    result = await _delegate(
        _host_reply(run),
        ctx=_Caller(),
        kwargs={"relative_path": "t.ivy", "compact": True},
        over_http=True,
    )

    data = result.structuredContent
    assert full_output.WHOLE_MARK not in data
    assert "full_output" in data
    assert data["_context"]["route"] == "own"
    assert _banner_lines(result)[0].startswith(_CALLER_BANNER)
    assert _end_row(delegator)["payload"]["full_output"] == data["full_output"]


@pytest.mark.asyncio
async def test_raw_json_returns_the_stamped_result_as_json(monkeypatch):
    monkeypatch.setenv("IVY_LSP_RAW_JSON", "1")
    reset_config()
    _hold_host()

    result = await _delegate(_host_reply(_passing()), ctx=_Caller())

    assert json.loads(_text(result))["_context"]["route"] == "own"


@pytest.mark.asyncio
async def test_the_banner_switch_hides_the_line_but_keeps_the_stamp(monkeypatch):
    monkeypatch.setenv("IVY_LSP_NO_CONTEXT_BANNER", "1")
    reset_config()
    _hold_host()

    result = await _delegate(_host_reply(_passing()), ctx=_Caller())
    over_http = await _delegate(_host_reply(_passing()), ctx=_Caller(), over_http=True)

    assert over_http.structuredContent["_context"]["route"] == "own"
    assert _banner_lines(result) == []
