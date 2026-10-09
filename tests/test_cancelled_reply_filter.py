"""The standalone server drops replies for request ids Claude Code cancelled.

Engine Landing 33, slice C (map #9 ticket 26 ruling 8; ticket 21 ruling 2 and its
CORRECTION; plan-time ruling P1(b)). When Claude Code cancels a call it sends
``notifications/cancelled``, and the SDK still writes a reply for that id: its own
``{code: 0, "Request cancelled"}``, and sometimes a late real result. Claude Code
drops the connection on a reply for an id it already cancelled (N3, a cold
restart). ``start_mcp`` wraps the SDK's stdio streams in a
``CancelledReplyFilter``:

- the read side records each ``tools/call`` and each cancel before the SDK sees it;
- the write side drops any reply for a cancelled id, at DEBUG with the elapsed time;
- every entry is evicted once its age exceeds the request's delegation deadline,
  ``_runner_deadline(tool, arguments) + delegation_margin`` (P1(b), 61 R1); an
  untracked cancel gets the ``default`` row's bound.

The upstream streams here are buffered memory-object streams, so a test sends,
closes and drains without a concurrent reader and never waits on a wrong
implementation.
"""

from __future__ import annotations

import inspect
import io
import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from mcp.shared.message import SessionMessage
from mcp.types import (
    LATEST_PROTOCOL_VERSION,
    ErrorData,
    JSONRPCError,
    JSONRPCMessage,
    JSONRPCNotification,
    JSONRPCRequest,
    JSONRPCResponse,
)

from ivy_lsp.mcp.cancelled_reply_filter import CancelledReplyFilter

pytestmark = pytest.mark.unit

_LOGGER = "ivy_lsp.mcp.cancelled_reply_filter"

# Env names whose presence would change the budgets a test reads.
_ENV_PREFIXES = ("IVY_LSP_", "IVY_OBSERVABILITY_", "IVY_MCP_", "CLAUDE_PLUGIN_OPTION_")
_ENV_NAMES = (
    "IVY_DOCKER_IMAGE",
    "IVY_BASE_PATH",
    "IVY_CANONICAL_ROOT",
    "IVY_WORKSPACE_ROOT",
    "IVY_SESSION_ID",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch, tmp_path):
    """Built-in budgets: loader env cleared, an empty config root, a fresh load."""
    from ivy_lsp.infra.config import reset_config

    for name in list(os.environ):
        if name.startswith(_ENV_PREFIXES) or name in _ENV_NAMES:
            monkeypatch.delenv(name, raising=False)
    root = tmp_path / "cfg-root"
    root.mkdir()
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(root))
    reset_config()
    yield
    reset_config()


def _reload_config():
    from ivy_lsp.infra.config import get_config, reset_config

    reset_config()
    return get_config()


class _Clock:
    """A monotonic clock the test moves by hand."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _call(rid, tool, arguments=None) -> SessionMessage:
    params = {"name": tool}
    if arguments is not None:
        params["arguments"] = arguments
    request = JSONRPCRequest(jsonrpc="2.0", id=rid, method="tools/call", params=params)
    return SessionMessage(JSONRPCMessage(request))


def _ping(rid) -> SessionMessage:
    return SessionMessage(
        JSONRPCMessage(JSONRPCRequest(jsonrpc="2.0", id=rid, method="ping"))
    )


def _cancel(rid) -> SessionMessage:
    note = JSONRPCNotification(
        jsonrpc="2.0",
        method="notifications/cancelled",
        params={"requestId": rid, "reason": "user aborted"},
    )
    return SessionMessage(JSONRPCMessage(note))


def _result(rid, text="done") -> SessionMessage:
    response = JSONRPCResponse(
        jsonrpc="2.0",
        id=rid,
        result={"content": [{"type": "text", "text": text}], "isError": False},
    )
    return SessionMessage(JSONRPCMessage(response))


def _sdk_cancelled_error(rid) -> SessionMessage:
    """What ``RequestResponder.cancel`` writes (``mcp/shared/session.py:148-151``)."""
    error = JSONRPCError(
        jsonrpc="2.0", id=rid, error=ErrorData(code=0, message="Request cancelled")
    )
    return SessionMessage(JSONRPCMessage(error))


@asynccontextmanager
async def _harness(clock):
    """The stdio side as two buffered pairs, wrapped by a fresh filter."""
    client, upstream_read = anyio.create_memory_object_stream(64)
    upstream_write, stdout = anyio.create_memory_object_stream(64)
    filt = CancelledReplyFilter(clock=clock)
    sdk_read, sdk_write = filt.wrap(upstream_read, upstream_write)
    async with client, upstream_read, upstream_write, stdout:
        yield SimpleNamespace(
            filter=filt,
            client=client,
            sdk_read=sdk_read,
            sdk_write=sdk_write,
            stdout=stdout,
        )


async def _deliver(h, *messages):
    """The client sends each message; the SDK side pulls it. Returns what it got."""
    got = []
    with anyio.fail_after(5):
        for message in messages:
            await h.client.send(message)
            async for item in h.sdk_read:
                got.append(item)
                break
    return got


def _drain(stdout) -> list:
    """Everything the filter has let through to the stdio side so far."""
    out = []
    while True:
        try:
            out.append(stdout.receive_nowait())
        except (anyio.WouldBlock, anyio.EndOfStream):
            return out


def _filter_records(caplog):
    return [r for r in caplog.records if r.name == _LOGGER]


async def _assert_bound(h, clock, rid, bound):
    """Show that *rid*'s entry lives exactly *bound* seconds from its request.

    The request was delivered at ``clock.now``. The id is cancelled there; a
    reply one second inside the bound is dropped, one second past it passes.
    The clock is left past the bound.
    """
    start = clock.now
    await _deliver(h, _cancel(rid))
    clock.now = start + bound - 1.0
    await h.sdk_write.send(_result(rid, "inside the bound"))
    assert _drain(h.stdout) == []
    clock.now = start + bound + 1.0
    past = _result(rid, "past the bound")
    await h.sdk_write.send(past)
    assert _drain(h.stdout) == [past]


# ---------------------------------------------------------------------------
# 1. The SDK stream shape this filter is written against
# ---------------------------------------------------------------------------


async def test_stdio_server_yields_memory_object_streams_of_session_messages():
    from mcp.server.stdio import stdio_server

    line = _call(1, "ivy_status").message.model_dump_json(
        by_alias=True, exclude_none=True
    )
    stdin = anyio.wrap_file(io.StringIO(line + "\n"))
    out = io.StringIO()
    stdout = anyio.wrap_file(out)

    with anyio.fail_after(10):
        async with stdio_server(stdin=stdin, stdout=stdout) as (read, write):
            assert isinstance(read, MemoryObjectReceiveStream)
            assert isinstance(write, MemoryObjectSendStream)
            async with read, write:
                item = await read.receive()
                assert isinstance(item, SessionMessage)
                assert isinstance(item.message, JSONRPCMessage)
                assert isinstance(item.message.root, JSONRPCRequest)
                assert item.message.root.method == "tools/call"
                await write.send(_result(1))

    written = JSONRPCMessage.model_validate_json(out.getvalue().strip())
    assert isinstance(written.root, JSONRPCResponse)
    assert written.root.id == 1


def test_fastmcp_run_stdio_async_is_what_serve_stdio_mirrors():
    """``startup._serve_stdio`` copies this body; an SDK change must be re-read."""
    from mcp.server.fastmcp import FastMCP

    source = inspect.getsource(FastMCP.run_stdio_async)
    body = [ln.strip() for ln in source.splitlines()[2:] if ln.strip()]
    assert body == [
        "async with stdio_server() as (read_stream, write_stream):",
        "await self._mcp_server.run(",
        "read_stream,",
        "write_stream,",
        "self._mcp_server.create_initialization_options(),",
        ")",
    ]


# ---------------------------------------------------------------------------
# 2-3. A cancelled id's replies are dropped; a live id's reply passes
# ---------------------------------------------------------------------------


async def test_both_replies_for_a_cancelled_id_are_dropped_with_a_debug_line_each(
    caplog,
):
    clock = _Clock(1000.0)
    caplog.set_level(logging.DEBUG, logger=_LOGGER)
    async with _harness(clock) as h:
        await _deliver(h, _call(5, "ivy_verify"))
        clock.now = 1002.0
        await _deliver(h, _cancel(5))

        clock.now = 1003.0
        await h.sdk_write.send(_sdk_cancelled_error(5))
        clock.now = 1010.5
        await h.sdk_write.send(_result(5, "late real result"))
        control = SessionMessage(
            JSONRPCMessage(
                JSONRPCNotification(
                    jsonrpc="2.0",
                    method="notifications/message",
                    params={"level": "info", "data": "x"},
                )
            )
        )
        await h.sdk_write.send(control)

        assert _drain(h.stdout) == [control]

    drops = _filter_records(caplog)
    assert [r.levelno for r in drops] == [logging.DEBUG, logging.DEBUG]
    first, second = (r.getMessage() for r in drops)
    for message in (first, second):
        assert re.search(r"\b5\b", message)
        assert "ivy_verify" in message
    assert "3.0 s after the request" in first and "1.0 s after the cancel" in first
    assert "10.5 s after the request" in second and "8.5 s after the cancel" in second


async def test_a_live_ids_reply_passes_unchanged():
    clock = _Clock()
    async with _harness(clock) as h:
        await _deliver(h, _call(6, "ivy_status"))
        reply = _result(6)
        before = reply.message.model_dump_json(by_alias=True, exclude_none=True)

        await h.sdk_write.send(reply)

        passed = _drain(h.stdout)
        assert len(passed) == 1 and passed[0] is reply
        assert (
            passed[0].message.model_dump_json(by_alias=True, exclude_none=True)
            == before
        )


async def test_interleaved_cancelled_and_live_ids_do_not_interfere():
    clock = _Clock()
    async with _harness(clock) as h:
        await _deliver(h, _call(5, "ivy_verify"), _call(6, "ivy_status"), _cancel(5))

        live = _result(6)
        await h.sdk_write.send(_sdk_cancelled_error(5))
        await h.sdk_write.send(live)
        await h.sdk_write.send(_result(5, "late"))

        assert _drain(h.stdout) == [live]


# ---------------------------------------------------------------------------
# 4. The mark exists before the SDK sees the cancel
# ---------------------------------------------------------------------------


async def test_the_cancel_is_marked_before_the_sdk_side_receives_it():
    clock = _Clock()
    async with _harness(clock) as h:
        await h.client.send(_call(5, "ivy_verify"))
        await h.client.send(_cancel(5))

        seen = []
        with anyio.fail_after(5):
            async for item in h.sdk_read:
                # Answer the id the moment the SDK side holds each item.
                reply = _result(5, item.message.root.method)
                await h.sdk_write.send(reply)
                seen.append((item.message.root.method, _drain(h.stdout) == [reply]))
                if len(seen) == 2:
                    break

        assert seen == [("tools/call", True), ("notifications/cancelled", False)]


# ---------------------------------------------------------------------------
# 5. P1(b): the cancelled-id set is age-bounded by the delegation deadline
# ---------------------------------------------------------------------------


async def test_eviction_follows_the_delegation_deadline_under_scale_two(monkeypatch):
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
    cfg = _reload_config()
    assert cfg.effective_tool_timeout("ivy_verify") == 1800.0
    assert cfg.delegation_margin == 30.0

    clock = _Clock(1000.0)
    async with _harness(clock) as h:
        await _deliver(h, _call(7, "ivy_verify", {"isolate": "this"}))
        clock.now = 1001.0
        await _deliver(h, _cancel(7))

        clock.now = 1000.0 + 1829.0
        await h.sdk_write.send(_sdk_cancelled_error(7))
        assert _drain(h.stdout) == []

        clock.now = 1000.0 + 1831.0
        late = _result(7, "late")
        await h.sdk_write.send(late)
        assert _drain(h.stdout) == [late]

        await _deliver(h, _call(8, "ivy_verify", {"timeout": 900}))
        await _assert_bound(h, clock, 8, max(1800, 900 + 30) + 30)
        # A caller timeout at the scaled budget: the runner's +30 s extension is
        # inside the bound, which the bare budget + margin (1830) would not be.
        await _deliver(h, _call(9, "ivy_verify", {"timeout": 1800}))
        await _assert_bound(h, clock, 9, 1800 + 30 + 30)


async def test_a_numeric_string_timeout_is_bounded_as_safe_tool_coerces_it():
    # FastMCP's lax validation turns "900" into 900.0 before ``safe_tool`` runs,
    # so the delegation deadline is 900 + 30 + 30; the tap must agree.
    _reload_config()
    clock = _Clock(1000.0)
    async with _harness(clock) as h:
        await _deliver(h, _call(31, "ivy_verify", {"timeout": "900"}))
        await _assert_bound(h, clock, 31, 960.0)
        await _deliver(h, _call(32, "ivy_verify", {"timeout": "soon"}))
        await _assert_bound(h, clock, 32, 900.0 + 30.0)
        await _deliver(h, _call(33, "ivy_verify", {"timeout": "nan"}))
        await _assert_bound(h, clock, 33, 900.0 + 30.0)


# ---------------------------------------------------------------------------
# 6. An untracked cancel is remembered with the default row's bound
# ---------------------------------------------------------------------------


async def test_an_untracked_cancel_drops_a_later_reply_until_the_default_bound(
    caplog,
):
    cfg = _reload_config()
    default_bound = cfg.effective_tool_timeout("default") + cfg.delegation_margin
    assert default_bound == 60.0 + 30.0

    clock = _Clock(1000.0)
    caplog.set_level(logging.DEBUG, logger=_LOGGER)
    async with _harness(clock) as h:
        await _deliver(h, _cancel(11))

        clock.now = 1001.5
        await h.sdk_write.send(_sdk_cancelled_error(11))
        clock.now = 1000.0 + 89.0
        await h.sdk_write.send(_result(11, "late"))
        assert _drain(h.stdout) == []

        clock.now = 1000.0 + 91.0
        after = _result(11, "after eviction")
        await h.sdk_write.send(after)
        assert _drain(h.stdout) == [after]

    first = _filter_records(caplog)[0].getMessage()
    assert re.search(r"\b11\b", first) and "1.5 s after the cancel" in first


async def test_a_cancel_it_cannot_key_marks_nothing_and_is_forwarded():
    clock = _Clock()
    no_id = SessionMessage(
        JSONRPCMessage(
            JSONRPCNotification(
                jsonrpc="2.0", method="notifications/cancelled", params={}
            )
        )
    )
    list_id = SessionMessage(
        JSONRPCMessage(
            JSONRPCNotification(
                jsonrpc="2.0",
                method="notifications/cancelled",
                params={"requestId": [5]},
            )
        )
    )
    bare_call = SessionMessage(
        JSONRPCMessage(JSONRPCRequest(jsonrpc="2.0", id=13, method="tools/call"))
    )
    async with _harness(clock) as h:
        got = await _deliver(h, no_id, list_id, bare_call)
        assert got == [no_id, list_id, bare_call]
        stray = _result(5)
        await h.sdk_write.send(stray)
        assert _drain(h.stdout) == [stray]
        reply = _result(13)
        await h.sdk_write.send(reply)
        assert _drain(h.stdout) == [reply]


async def test_a_timeout_too_large_for_a_float_is_forwarded_with_the_budget_bound():
    """A raise in the tap would end the SDK's receive loop and the session."""
    cfg = _reload_config()
    line = (
        '{"jsonrpc":"2.0","id":21,"method":"tools/call","params":'
        '{"name":"ivy_verify","arguments":{"timeout":%s}}}' % ("9" * 400)
    )
    call = SessionMessage(JSONRPCMessage.model_validate_json(line))
    assert call.message.root.params["arguments"]["timeout"] == int("9" * 400)

    clock = _Clock()
    async with _harness(clock) as h:
        got = await _deliver(h, call)

        assert len(got) == 1 and got[0] is call
        expected = cfg.effective_tool_timeout("ivy_verify") + cfg.delegation_margin
        assert expected == 900.0 + 30.0
        await _assert_bound(h, clock, 21, expected)


# ---------------------------------------------------------------------------
# 7. Streams: items in order, exceptions as items, closing in both directions
# ---------------------------------------------------------------------------


async def test_the_read_side_forwards_in_order_and_ends_with_its_upstream():
    clock = _Clock()
    async with _harness(clock) as h:
        call = _call(5, "ivy_verify")
        broken = ValueError("a line stdin could not parse")
        await h.client.send(call)
        await h.client.send(broken)
        await h.client.aclose()

        got = []
        with anyio.fail_after(5):
            async for item in h.sdk_read:
                got.append(item)

        assert got == [call, broken]
        assert got[1] is broken


async def test_the_sdk_closing_either_stream_closes_the_stdio_side():
    clock = _Clock()
    async with _harness(clock) as h:
        await h.sdk_read.aclose()
        await h.sdk_write.aclose()

        assert h.client.statistics().open_receive_streams == 0
        assert h.stdout.statistics().open_send_streams == 0


# ---------------------------------------------------------------------------
# 8. The wiring: start_mcp serves through the filter
# ---------------------------------------------------------------------------


@pytest.mark.timeout(120)
def test_start_mcp_never_writes_a_reply_for_a_cancelled_id(monkeypatch, tmp_path):
    """The full ``start_mcp`` path, a real FastMCP server, the stdio pair faked.

    ``stdio_server`` is patched where ``startup`` looks it up (the SDK module)
    and in FastMCP's own namespace: a ``start_mcp`` that still called
    ``mcp.run(transport="stdio")`` then fails on the assertion below instead
    of reading the real stdin.
    """
    import mcp.server.fastmcp.server as fastmcp_server
    import mcp.server.stdio as sdk_stdio
    from mcp.server.fastmcp import FastMCP

    import ivy_lsp.mcp.server as server_mod
    import ivy_lsp.mcp.startup as startup

    monkeypatch.setenv("IVY_MCP_DISABLE_UPGRADE", "1")
    _reload_config()

    shared = {}
    app = FastMCP("cancelled-reply-wiring")

    @app.tool()
    async def block() -> str:
        shared["started"].set()
        await anyio.sleep(60)
        return "late real result"

    seen: list[SessionMessage] = []

    async def until_reply(stdout, rid):
        while True:
            item = await stdout.receive()
            seen.append(item)
            root = item.message.root
            if isinstance(root, (JSONRPCResponse, JSONRPCError)) and root.id == rid:
                return

    async def client(stdin, stdout):
        shared["started"] = anyio.Event()
        async with stdin, stdout:
            with anyio.fail_after(60):
                await stdin.send(
                    SessionMessage(
                        JSONRPCMessage(
                            JSONRPCRequest(
                                jsonrpc="2.0",
                                id=1,
                                method="initialize",
                                params={
                                    "protocolVersion": LATEST_PROTOCOL_VERSION,
                                    "capabilities": {},
                                    "clientInfo": {"name": "test", "version": "0"},
                                },
                            )
                        )
                    )
                )
                await until_reply(stdout, 1)
                await stdin.send(
                    SessionMessage(
                        JSONRPCMessage(
                            JSONRPCNotification(
                                jsonrpc="2.0", method="notifications/initialized"
                            )
                        )
                    )
                )
                await stdin.send(_call(5, "block", {}))
                await shared["started"].wait()
                await stdin.send(_cancel(5))
                # The SDK writes its cancel reply inline, before it reads the
                # ping, so once id 2 is answered any reply for 5 was written.
                await stdin.send(_ping(2))
                await until_reply(stdout, 2)
                await stdin.aclose()
                async for item in stdout:
                    seen.append(item)

    @asynccontextmanager
    async def fake_stdio_server(*_args, **_kwargs):
        stdin_writer, stdin_reader = anyio.create_memory_object_stream(64)
        stdout_writer, stdout_reader = anyio.create_memory_object_stream(64)
        async with anyio.create_task_group() as tg:
            tg.start_soon(client, stdin_writer, stdout_reader)
            yield stdin_reader, stdout_writer

    monkeypatch.setattr(sdk_stdio, "stdio_server", fake_stdio_server)
    monkeypatch.setattr(fastmcp_server, "stdio_server", fake_stdio_server)
    monkeypatch.setattr(startup, "create_mcp_app", lambda _ctx: app)
    monkeypatch.setattr(
        server_mod.McpServerState, "prewarm", lambda self, tool_context=None: None
    )

    startup.start_mcp(workspace_root=str(tmp_path))

    replied = [
        item.message.root.id
        for item in seen
        if isinstance(item.message.root, (JSONRPCResponse, JSONRPCError))
    ]
    assert 5 not in replied, [item.message.root for item in seen]
    assert replied == [1, 2]


# ---------------------------------------------------------------------------
# 9. 16 r1: no silent broad handler in the new module
# ---------------------------------------------------------------------------


def test_cancelled_reply_filter_has_no_silent_broad_handler():
    from _silent_handlers import find_silent_broad_handlers

    import ivy_lsp

    path = Path(ivy_lsp.__file__).resolve().parent / "mcp/cancelled_reply_filter.py"
    assert path.is_file()
    assert find_silent_broad_handlers(str(path)) == []
