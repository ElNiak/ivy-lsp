"""The delegation deadline, the pre-send/post-send split and the lost-in-flight result.

Engine Landing 33, slice A (ticket 61 rulings R1, R2, R3, R6, R7, R8; plan-time
ruling P1(a)). The standalone MCP process hands a call to the LSP sidecar and
waits the call's *delegation deadline*: its runner deadline plus
``delegation_margin``. Once ``session.call_tool`` is invoked, a lost reply is an
INCOMPLETE ``still_computing`` result and the call is never re-run locally; a
failure before that falls back to a local run, because no work started on the
sidecar.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import os
import re
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import httpx
import pytest
from mcp.types import CallToolResult, TextContent

from ivy_lsp.infra.config import get_config, reset_config
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.client import LostInFlight, call_sidecar_once
from ivy_lsp.mcp.tools import _runner_deadline, _try_sidecar_delegation, safe_tool
from tests.helpers.http_host import served
from tests.helpers.reply import http_ctx, reply_header

pytestmark = pytest.mark.unit

_PORT = 19847
_CLIENT_LOGGER = "ivy_lsp.mcp.client"
_TOOLS_LOGGER = "ivy_lsp.mcp.tools"
# Env names whose presence would change a deadline these tests compute.
_ENV_PREFIXES = ("IVY_LSP_TOOL_TIMEOUT_", "IVY_LSP_SIDECAR_")
_ENV_NAMES = ("IVY_LSP_DELEGATION_MARGIN", "IVY_WORKSPACE_ROOT")
# The lost-in-flight text for a tool a retry recovers (ivy_verify is one): the
# retry clause replaces its final period.
_R8 = (
    "Connection to the Ivy engine was lost {n} s into {tool}; the call may still "
    "complete on the engine — retrying the same call within 900 s returns its "
    "result if it does, while the engine keeps running and no Ivy file changes."
)


@pytest.fixture(autouse=True)
def cfg_root(monkeypatch, tmp_path):
    """No config file, no budget env, no sidecar port."""
    for name in list(os.environ):
        if name.startswith(_ENV_PREFIXES) or name in _ENV_NAMES:
            monkeypatch.delenv(name, raising=False)
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(root))
    monkeypatch.chdir(tmp_path)
    old_port = sidecar_client.get_sidecar_port()
    sidecar_client.set_sidecar_port(None)
    # The host on _PORT holds no workspace, as the caller does: a call is sent.
    sidecar_client.set_sidecar_host_selection(_PORT, {"group": None, "layers": []})
    reset_config()
    yield root
    sidecar_client.set_sidecar_port(old_port)
    sidecar_client.set_sidecar_host_selection(None, None)
    reset_config()


def _fresh():
    """Drop the config singleton and load it again."""
    reset_config()
    return get_config()


def _tool(name: str, calls: list):
    """A ``safe_tool``-wrapped handler named *name* that records each local run."""

    async def body(timeout: float = 120.0):
        calls.append(timeout)
        return {"success": True, "ran": "locally"}

    body.__name__ = name
    body.__qualname__ = name
    return safe_tool(body)


def _reply(text: str = "done") -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)])


async def _hang(*_args, **_kwargs):
    await asyncio.sleep(3600)


def _sleep_then(seconds: float, value=None):
    async def step(*_args, **_kwargs):
        await asyncio.sleep(seconds)
        return value

    return step


def _session(*, reply=None, call_tool=None):
    """A mock ``ClientSession`` whose handshake succeeds at once by default."""
    session = AsyncMock()
    session.initialize.return_value = None
    session.list_tools.return_value = MagicMock(tools=[])
    session.call_tool.return_value = reply
    if call_tool is not None:
        session.call_tool.side_effect = call_tool
    return session


@contextlib.contextmanager
def _sidecar(session, *, transport_exit=None):
    """Patch the SDK transport and session that ``call_sidecar_once`` opens.

    Args:
        session: The mock session the transport yields.
        transport_exit: The transport's ``__aexit__`` side effect: an exception
            to raise, or an async callable (a slow or blocked teardown).

    Yields:
        The patched ``streamablehttp_client``, to read its call arguments.
    """
    with (
        patch("mcp.client.streamable_http.streamablehttp_client") as transport,
        patch("mcp.ClientSession") as session_cls,
    ):
        transport_ctx = AsyncMock()
        transport_ctx.__aenter__.return_value = (AsyncMock(), AsyncMock(), None)
        transport_ctx.__aexit__.return_value = False
        if transport_exit is not None:
            transport_ctx.__aexit__.side_effect = transport_exit
        transport.return_value = transport_ctx
        session_ctx = AsyncMock()
        session_ctx.__aenter__.return_value = session
        session_ctx.__aexit__.return_value = False
        session_cls.return_value = session_ctx
        yield transport


def _client_records(caplog, level: int):
    return [
        r for r in caplog.records if r.name == _CLIENT_LOGGER and r.levelno == level
    ]


@contextlib.contextmanager
def _grace(seconds: float):
    """Set ``sidecar_handshake_timeout`` below its 2 s loader floor.

    It is both the handshake bound and the teardown grace. The client reads the
    config lazily through ``ivy_lsp.infra.config.get_config``, so patching that
    attribute reaches it.
    """
    cfg = dataclasses.replace(get_config(), sidecar_handshake_timeout=seconds)
    with patch("ivy_lsp.infra.config.get_config", return_value=cfg):
        yield


# ---------------------------------------------------------------------------
# 1. R1: the delegation deadline is the runner deadline plus the margin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, expected",
    [({"timeout": 900}, 960.0), ({}, 930.0)],
    ids=["timeout_equal_to_the_budget", "no_timeout"],
)
async def test_the_wait_is_the_runner_deadline_plus_the_margin(
    kwargs, expected, caplog
):
    caplog.set_level(logging.DEBUG, logger=_TOOLS_LOGGER)
    calls: list = []
    delegated = {"success": True, "from": "sidecar"}
    handler = _tool("ivy_verify", calls)
    sidecar_client.set_sidecar_port(_PORT)
    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value=delegated,
    ) as call:
        result = await handler(**kwargs)

    assert result is delegated
    assert calls == []
    assert call.await_args.args[3] == expected
    route = [
        r.getMessage()
        for r in caplog.records
        if r.name == _TOOLS_LOGGER and "-> sidecar" in r.getMessage()
    ]
    assert len(route) == 1
    assert f"delegation deadline {expected:g} s" in route[0]


# ---------------------------------------------------------------------------
# 2. P1(a): under tool_timeout_scale = 2 the deadline uses the scaled budget
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kwargs", [{}, {"timeout": 900}], ids=["none", "900"])
async def test_the_deadline_uses_the_scaled_budget(monkeypatch, kwargs):
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
    reset_config()
    handler = _tool("ivy_verify", [])
    sidecar_client.set_sidecar_port(_PORT)
    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value={"success": True},
    ) as call:
        await handler(**kwargs)

    assert call.await_args.args[3] == 1800.0 + 30.0


async def test_a_reply_inside_the_scaled_deadline_returns_and_a_later_one_is_lost(
    cfg_root, monkeypatch
):
    # Runner deadline 2.0 x 2 = 4.0 s; delegation deadline 4.0 + 1.0 = 5.0 s.
    # Unscaled, it would be 2.0 + 1.0 = 3.0 s, before the in-time reply. Each
    # reply is 1 s from the 5.0 s deadline, so -n 4 load cannot flip either.
    (cfg_root / ".ivy-lsp.yaml").write_text("tool_timeouts:\n  ivy_verify: 2.0\n")
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
    monkeypatch.setenv("IVY_LSP_DELEGATION_MARGIN", "1.0")
    reset_config()
    runner = _runner_deadline("ivy_verify", {})
    assert runner == 4.0
    sidecar_client.set_sidecar_port(_PORT)
    inside = _reply("inside the margin")

    async def call_tool(_name, kwargs, meta=None):
        await asyncio.sleep(kwargs["reply_after"])
        return inside if kwargs["reply_after"] < 5.0 else _reply("too late")

    with _sidecar(_session(call_tool=call_tool)):
        got_inside, got_late = await asyncio.gather(
            _try_sidecar_delegation(
                "ivy_verify", {"reply_after": 4.0}, runner, call_id="test-call-15"
            ),
            _try_sidecar_delegation(
                "ivy_verify", {"reply_after": 6.0}, runner, call_id="test-call-16"
            ),
        )

    # The reply itself, re-rendered with the route's line in front.
    assert got_inside.content[0].text.endswith("inside the margin")
    assert isinstance(got_late, CallToolResult)
    assert got_late.isError is True
    late = reply_header(got_late)["outcome"]
    assert late["status"] == "INCOMPLETE"
    assert late["reason"] == "still_computing"


# ---------------------------------------------------------------------------
# 3. R2, post-send: every failure after call_tool is invoked is lost-in-flight
# ---------------------------------------------------------------------------


async def test_the_wait_expiring_after_the_send_is_lost_in_flight(caplog):
    caplog.set_level(logging.DEBUG)
    session = _session(call_tool=_hang)
    with _sidecar(session):
        result = await call_sidecar_once(_PORT, "ivy_verify", {}, 0.2)

    assert isinstance(result, LostInFlight)
    assert result.tool == "ivy_verify"
    assert result.elapsed_s > 0
    assert result.cause == "no reply within the 0.2 s delegation deadline"
    session.call_tool.assert_awaited_once_with("ivy_verify", {})
    warnings = _client_records(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert warnings[0].getMessage().startswith("[SIDECAR-TIMEOUT] ivy_verify")
    assert "the 0.2 s delegation deadline" in warnings[0].getMessage()
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


async def test_call_tool_raising_after_the_send_is_lost_in_flight(caplog):
    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    session = _session(call_tool=RuntimeError("stream reset by peer"))
    with _sidecar(session):
        result = await call_sidecar_once(_PORT, "ivy_verify", {}, 30.0)

    assert isinstance(result, LostInFlight)
    assert result.tool == "ivy_verify"
    assert result.cause == "RuntimeError: stream reset by peer"
    warnings = _client_records(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert "[SIDECAR-LOST]" in warnings[0].getMessage()
    assert "RuntimeError: stream reset by peer" in warnings[0].getMessage()
    assert warnings[0].exc_info is None


@pytest.mark.parametrize(
    "group_cls", [ExceptionGroup, BaseExceptionGroup], ids=["eg", "beg"]
)
async def test_an_exception_group_out_of_the_transport_is_lost_in_flight(
    group_cls, caplog
):
    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    cut = httpx.RemoteProtocolError("peer closed connection")
    # anyio wraps the body's exception once per task group it crosses.
    group = group_cls(
        "unhandled errors in a TaskGroup",
        [
            group_cls(
                "unhandled errors in a TaskGroup", [cut, ConnectionResetError("reset")]
            )
        ],
    )
    with _sidecar(_session(call_tool=cut), transport_exit=group):
        result = await call_sidecar_once(_PORT, "ivy_verify", {}, 30.0)

    assert isinstance(result, LostInFlight)
    assert "RemoteProtocolError: peer closed connection" in result.cause
    assert "ConnectionResetError: reset" in result.cause
    warnings = _client_records(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert "[SIDECAR-LOST]" in warnings[0].getMessage()
    assert "RemoteProtocolError: peer closed connection" in warnings[0].getMessage()
    assert "ConnectionResetError: reset" in warnings[0].getMessage()


async def test_a_reply_that_arrived_is_returned_when_the_teardown_then_fails(caplog):
    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    reply = _reply()
    group = ExceptionGroup(
        "unhandled errors in a TaskGroup", [httpx.ReadError("GET stream closed")]
    )
    with _sidecar(_session(reply=reply), transport_exit=group):
        result = await call_sidecar_once(_PORT, "ivy_verify", {}, 30.0)

    assert result is reply
    warnings = _client_records(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert "after the reply arrived" in warnings[0].getMessage()
    assert "ReadError: GET stream closed" in warnings[0].getMessage()


# ---------------------------------------------------------------------------
# 4. R2, pre-send: a failure before call_tool is invoked falls back locally
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ["connect", "initialize", "list_tools"])
async def test_a_failure_before_the_send_returns_none(stage, caplog):
    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    session = _session(reply=_reply())
    if stage == "initialize":
        session.initialize.side_effect = httpx.ConnectError("Connection refused")
    elif stage == "list_tools":
        session.list_tools.side_effect = RuntimeError("list_tools failed")
    with _sidecar(session) as transport:
        if stage == "connect":
            transport.side_effect = ConnectionRefusedError(61, "Connection refused")
        result = await call_sidecar_once(_PORT, "ivy_verify", {}, 30.0)

    assert result is None
    session.call_tool.assert_not_awaited()
    warnings = _client_records(caplog, logging.WARNING)
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert message.startswith("[SIDECAR-ERROR] ivy_verify")
    assert "not sent" in message
    assert "locally" in message
    assert warnings[0].exc_info is None


# ---------------------------------------------------------------------------
# 5. R7: the handshake bound covers initialize + list_tools together
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slow", ["initialize", "initialize_then_list_tools"])
async def test_the_handshake_bound_expiring_falls_back_locally(
    slow, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    monkeypatch.setenv("IVY_LSP_SIDECAR_HANDSHAKE_TIMEOUT", "2")
    reset_config()
    session = _session(reply=_reply())
    if slow == "initialize":
        session.initialize.side_effect = _hang
    else:
        # Each step alone is inside the 2 s bound; together they are not.
        session.initialize.side_effect = _sleep_then(1.2)
        session.list_tools.side_effect = _sleep_then(1.2, MagicMock(tools=[]))
    with _sidecar(session):
        # The guard tells the 2 s bound from the 8 s default and the 60 s
        # delegation deadline.
        try:
            result = await asyncio.wait_for(
                call_sidecar_once(_PORT, "ivy_verify", {}, 60.0), timeout=6.0
            )
        except asyncio.TimeoutError:
            result = "still in the handshake after 6 s"

    assert result is None
    session.call_tool.assert_not_awaited()
    warnings = _client_records(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert "sidecar_handshake_timeout" in warnings[0].getMessage()
    assert "2 s" in warnings[0].getMessage()


async def test_a_failing_list_tools_on_a_warm_port_runs_the_tool_locally():
    # Every delegation opens a fresh ClientSession, whose call_tool fetches
    # list_tools to validate a reply unless the handshake already did. So the
    # handshake lists the tools on every call, warm port or not, and a failure
    # there is pre-send.
    calls: list = []
    handler = _tool("ivy_verify", calls)
    sidecar_client.set_sidecar_port(_PORT)
    delegated = _reply("from the sidecar")
    session = _session(reply=delegated)
    with _sidecar(session):
        first = await handler()
        session.list_tools.side_effect = RuntimeError("list_tools failed")
        await handler()

    assert first.content[0].text.endswith("from the sidecar")
    assert session.list_tools.await_count == 2
    assert session.call_tool.await_count == 1
    assert calls == [120.0]


# ---------------------------------------------------------------------------
# 6. R6: the transport reads with the call's delegation deadline
# ---------------------------------------------------------------------------


async def test_the_transport_reads_with_the_delegation_deadline():
    sidecar_client.set_sidecar_port(_PORT)
    reply = _reply()
    kwargs = {"timeout": 900}
    with _sidecar(_session(reply=reply)) as transport:
        result = await _try_sidecar_delegation(
            "ivy_verify",
            kwargs,
            _runner_deadline("ivy_verify", kwargs),
            call_id="test-call-17",
        )

    assert result.content[0].text.endswith(reply.content[0].text)
    assert transport.call_args.kwargs.get("sse_read_timeout") == 960.0


# ---------------------------------------------------------------------------
# 7. Through safe_tool: R3 + R8, and the pre-send fallback
# ---------------------------------------------------------------------------


async def test_a_lost_reply_is_incomplete_and_never_runs_locally():
    calls: list = []
    handler = _tool("ivy_verify", calls)
    sidecar_client.set_sidecar_port(_PORT)
    lost = LostInFlight(
        tool="ivy_verify",
        elapsed_s=612.4,
        cause="no reply within the 960 s delegation deadline",
    )
    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value=lost,
    ):
        result = await handler(timeout=900)
        # The same call answered on the delegated hop, whose dict carries the
        # fields the header does not state.
        over_http = await handler(timeout=900, mcp_ctx=http_ctx())

    assert calls == []
    assert isinstance(result, CallToolResult)
    assert result.isError is True
    message = (
        "Connection to the Ivy engine was lost 612 s into ivy_verify; the call "
        "may still complete on the engine — retrying the same call within 900 s "
        "returns its result if it does, while the engine keeps running and no "
        "Ivy file changes."
    )
    header = reply_header(result)
    assert header["message"] == message
    assert header["recoverable"] is True
    assert header["success"] is False
    assert header["outcome"]["status"] == "INCOMPLETE"
    assert header["outcome"]["reason"] == "still_computing"
    assert header["outcome"]["partial"] is True
    assert header["outcome"]["detail"] == message
    assert message in result.content[0].text
    data = over_http.structuredContent
    assert data["message"] == message
    assert data["tool"] == "ivy_verify"
    assert data["elapsed_s"] == 612.4
    assert data["recoverable"] is True
    assert data["outcome"]["status"] == "INCOMPLETE"


async def test_a_lost_reply_through_the_real_client_never_runs_locally(monkeypatch):
    # Runner deadline 1 s (the budget's floor) + a 0.5 s margin.
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_VERIFY", "1")
    monkeypatch.setenv("IVY_LSP_DELEGATION_MARGIN", "0.5")
    reset_config()
    calls: list = []
    handler = _tool("ivy_verify", calls)
    sidecar_client.set_sidecar_port(_PORT)
    session = _session(call_tool=_hang)
    with _sidecar(session):
        # Answered as on the delegated hop: its dict carries ``elapsed_s``.
        result = await handler(mcp_ctx=http_ctx())

    assert calls == []
    session.call_tool.assert_awaited_once()
    assert isinstance(result, CallToolResult)
    assert result.isError is True
    data = result.structuredContent
    assert data["outcome"]["status"] == "INCOMPLETE"
    assert data["outcome"]["reason"] == "still_computing"
    assert data["tool"] == "ivy_verify"
    match = re.fullmatch(
        re.escape(_R8).replace(r"\{n\}", r"(\d+)").replace(r"\{tool\}", "ivy_verify"),
        data["message"],
    )
    assert match is not None, data["message"]
    assert abs(int(match.group(1)) - data["elapsed_s"]) <= 1


async def test_a_pre_send_failure_runs_the_tool_locally():
    calls: list = []
    handler = _tool("ivy_verify", calls)
    sidecar_client.set_sidecar_port(_PORT)
    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value=None,
    ) as call:
        await handler()

    call.assert_awaited_once()
    assert calls == [120.0]


# ---------------------------------------------------------------------------
# 8. A cancel of the caller is never converted into lost-in-flight
# ---------------------------------------------------------------------------


def _signalling_call_tool(sent: asyncio.Event):
    async def call_tool(*_args, **_kwargs):
        sent.set()
        await asyncio.sleep(3600)

    return call_tool


async def test_a_cancel_of_the_caller_during_the_post_send_wait_propagates(caplog):
    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    sidecar_client.set_sidecar_port(_PORT)
    sent = asyncio.Event()
    with _sidecar(_session(call_tool=_signalling_call_tool(sent))):
        task = asyncio.ensure_future(
            _try_sidecar_delegation("ivy_verify", {}, 900.0, call_id="test-call-18")
        )
        await asyncio.wait_for(sent.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert _client_records(caplog, logging.WARNING) == []


async def test_a_cancelled_scope_around_the_caller_propagates_through_the_wait():
    # The shape of an MCP cancel: the SDK cancels the handler's anyio scope.
    sent = asyncio.Event()
    returned: list = []
    with _sidecar(_session(call_tool=_signalling_call_tool(sent))):
        with anyio.CancelScope() as outer:

            async def cancel_once_sent():
                await sent.wait()
                outer.cancel()

            canceller = asyncio.ensure_future(cancel_once_sent())
            returned.append(await call_sidecar_once(_PORT, "ivy_verify", {}, 900.0))
        await canceller

    assert outer.cancelled_caught
    assert returned == []


@pytest.mark.parametrize("step", ["initialize", "call_tool"])
async def test_a_cancel_of_the_caller_is_never_swallowed_by_the_teardown_grace(step):
    # The caller is cancelled during the handshake, before the call is sent, or
    # during the post-send wait, and the teardown then hangs. The 0.2 s grace cuts
    # the teardown and must not swallow the cancel.
    reached = asyncio.Event()
    session = _session()
    getattr(session, step).side_effect = _signalling_call_tool(reached)
    with _grace(0.2), _sidecar(session, transport_exit=_hang):
        task = asyncio.ensure_future(call_sidecar_once(_PORT, "ivy_verify", {}, 900.0))
        await asyncio.wait_for(reached.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5.0)
    assert session.call_tool.called is (step == "call_tool")


async def test_a_cut_by_a_scope_around_the_call_is_quick_and_says_nothing(caplog):
    # The shape of a progress poll, whose budget is a scope around the call. The
    # connection was opened in that scope and closes with it, so not even a host
    # that answers nothing holds the poll for the 8 s of the teardown's grace.
    from mcp.server.fastmcp import FastMCP

    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    app = FastMCP("host")
    frozen, thaw = threading.Event(), threading.Event()

    @app.tool()
    async def ivy_slow() -> str:
        frozen.set()
        thaw.wait(20)
        return "late"

    async with served(app) as port:
        try:
            with anyio.CancelScope() as scope:

                async def cut_once_frozen():
                    await asyncio.to_thread(frozen.wait, 10)
                    scope.cancel()
                    return time.monotonic()

                cutter = asyncio.ensure_future(cut_once_frozen())
                await call_sidecar_once(port, "ivy_slow", {}, 60.0)
            took = time.monotonic() - await cutter
        finally:
            thaw.set()

    assert frozen.is_set() and scope.cancelled_caught
    assert took < 5.0
    assert _client_records(caplog, logging.WARNING) == []


def _numbered(session, request_id: int):
    """Give the mock session the SDK's counter of requests."""
    session._request_id = request_id
    return session


async def _cancelled_after_the_send(session, sent: asyncio.Event) -> None:
    """Send a call through *session*, cancel its caller, wait for the cancel."""
    with _grace(0.3), _sidecar(session):
        task = asyncio.ensure_future(call_sidecar_once(_PORT, "ivy_verify", {}, 900.0))
        await asyncio.wait_for(sent.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5.0)


async def test_a_cancel_of_the_caller_is_forwarded_under_the_calls_id():
    sent = asyncio.Event()
    session = _numbered(_session(call_tool=_signalling_call_tool(sent)), 7)
    await _cancelled_after_the_send(session, sent)

    (notification,) = session.send_notification.await_args.args
    assert notification.root.method == "notifications/cancelled"
    assert notification.root.params.requestId == 7
    # The ping proves the sidecar read it before the connection closes.
    assert [c[0] for c in session.method_calls[-2:]] == [
        "send_notification",
        "send_ping",
    ]


@pytest.mark.parametrize(
    "answer", [_hang, RuntimeError("the stream is closed")], ids=["none", "failed"]
)
async def test_a_cancel_that_may_not_have_arrived_is_said(answer, caplog):
    sent = asyncio.Event()
    session = _numbered(_session(call_tool=_signalling_call_tool(sent)), 7)
    session.send_ping.side_effect = answer
    await _cancelled_after_the_send(session, sent)

    (warning,) = _client_records(caplog, logging.WARNING)
    assert "ivy_verify: the cancel may not have reached" in warning.getMessage()


async def test_the_deadline_forwards_no_cancel():
    """The sidecar's run goes on, and a repeat of the call is answered from it."""
    session = _numbered(_session(call_tool=_hang), 7)
    with _sidecar(session):
        assert isinstance(
            await call_sidecar_once(_PORT, "ivy_verify", {}, 0.05), LostInFlight
        )
    session.send_notification.assert_not_awaited()


@pytest.mark.parametrize("cut", ["deadline", "teardown grace"])
async def test_a_cancel_that_lands_beside_a_cut_is_not_absorbed(cut):
    """Both are due in one turn of the event loop, the cut first."""
    bound = 0.1

    async def hang_until_both_are_due(*_args, **_kwargs):
        loop = asyncio.get_running_loop()
        loop.call_later(bound + 0.05, asyncio.current_task().cancel)
        loop.call_soon(time.sleep, bound + 0.1)
        await asyncio.sleep(3600)

    if cut == "deadline":
        parts = _sidecar(_session(call_tool=hang_until_both_are_due))
    else:
        parts = _sidecar(
            _session(reply=_reply()), transport_exit=hang_until_both_are_due
        )
    with _grace(bound), parts:
        call = asyncio.ensure_future(call_sidecar_once(_PORT, "ivy_verify", {}, bound))
        with pytest.raises(asyncio.CancelledError):
            await call


# ---------------------------------------------------------------------------
# 9. Configuration: the renamed key, the deleted property, the budgets helper
# ---------------------------------------------------------------------------


def test_the_handshake_env_var_sets_the_renamed_key(monkeypatch):
    monkeypatch.setenv("IVY_LSP_SIDECAR_HANDSHAKE_TIMEOUT", "3")
    assert getattr(_fresh(), "sidecar_handshake_timeout", None) == 3.0


def test_the_handshake_key_is_read_from_the_file(cfg_root):
    (cfg_root / ".ivy-lsp.yaml").write_text("sidecar_handshake_timeout: 5\n")
    assert getattr(_fresh(), "sidecar_handshake_timeout", None) == 5.0


def test_the_old_env_var_sets_nothing(monkeypatch):
    monkeypatch.setenv("IVY_LSP_SIDECAR_TIMEOUT", "3")
    cfg = _fresh()
    assert getattr(cfg, "sidecar_handshake_timeout", None) == 8.0
    assert not hasattr(cfg, "sidecar_delegation_timeout")


def test_server_config_has_no_sse_read_timeout():
    from ivy_lsp.infra.config import ServerConfig

    assert not hasattr(ServerConfig, "sse_read_timeout")
    assert not hasattr(_fresh(), "sse_read_timeout")


def test_effective_tool_timeouts_maps_every_row_and_env_budget(monkeypatch):
    from ivy_lsp.mcp.tool_budgets import DEFAULT_TIMEOUT, TOOL_TIMEOUTS

    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_VERIFY", "1000")
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_FUTURE_TOOL", "5000")
    cfg = _fresh()

    expected = {tool: seconds * 2 for tool, seconds in TOOL_TIMEOUTS.items()}
    expected["ivy_verify"] = 1000.0  # an env budget is not scaled
    expected["ivy_assumptions"] = (cfg.compile_timeout + 60) * 2  # derived, scaled
    expected["ivy_compile"] = (cfg.compile_timeout + 60) * 2  # derived, scaled
    expected["default"] = DEFAULT_TIMEOUT * 2
    expected["ivy_future_tool"] = 5000.0  # an env budget with no table row
    assert cfg.effective_tool_timeouts() == expected


# ---------------------------------------------------------------------------
# 10. P5: once the outcome is known, the teardown gets the handshake bound
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "outcome, exit_",
    [
        ("reply", "blocked"),
        ("lost", "blocked"),
        ("reply", "slow_but_inside_the_grace"),
        # The body raised: the grace is armed on the exception path too.
        ("post_send_raises", "blocked"),
        ("pre_send_raises", "blocked"),
    ],
)
async def test_a_blocked_teardown_is_cut_after_the_grace_and_the_outcome_kept(
    outcome, exit_, caplog
):
    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    reply = _reply()
    if outcome == "reply":
        session = _session(reply=reply)
    elif outcome == "post_send_raises":
        session = _session(call_tool=RuntimeError("the send failed"))
    elif outcome == "pre_send_raises":
        session = _session()
        session.list_tools.side_effect = RuntimeError("list_tools failed")
    else:
        session = _session(call_tool=_hang)
    # A blocked exit stands for a frozen sidecar's DELETE.
    if exit_ == "blocked":
        grace, transport_exit = 0.3, _hang
    else:
        grace, transport_exit = 3.0, _sleep_then(0.2, False)
    with _grace(grace), _sidecar(session, transport_exit=transport_exit):
        try:
            result = await asyncio.wait_for(
                call_sidecar_once(_PORT, "ivy_verify", {}, 0.3), timeout=6.0
            )
        except asyncio.TimeoutError:
            result = "the teardown was never cut"

    if outcome == "reply":
        assert result is reply
    elif outcome == "pre_send_raises":
        assert result is None
    elif outcome == "post_send_raises":
        assert isinstance(result, LostInFlight)
    else:
        assert isinstance(result, LostInFlight)
        assert result.cause == "no reply within the 0.3 s delegation deadline"
    cut = [
        r.getMessage()
        for r in _client_records(caplog, logging.WARNING)
        if "teardown" in r.getMessage()
    ]
    if exit_ == "blocked":
        assert len(cut) == 1
        assert "ivy_verify" in cut[0]
        assert f"{grace:g} s" in cut[0]
    else:
        assert cut == []
