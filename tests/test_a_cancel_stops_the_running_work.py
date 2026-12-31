"""A cancelled verification, compilation or implementation test leaves no process.

Each kind of run is started through its tool as the server registers it, with a
command that ignores SIGTERM in place of Ivy or PANTHER. It is cancelled as a cancel
of the handler's task, as a cancel of the scope the MCP library runs the handler in,
and by an MCP client whose server delegated the call to another one over HTTP.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
import time
from unittest.mock import AsyncMock

import anyio
import pytest

from ivy_lsp.core.ivy_run import ServerInterpreter
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.progress import progress
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import tools as tools_mod
from ivy_lsp.mcp.client import LostInFlight, call_sidecar_once
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.tools import recovery
from ivy_lsp.mcp.tools.iut_testing import register_iut_testing_tools
from ivy_lsp.mcp.tools.verification import register_verification_tools
from tests.helpers.http_host import served
from tests.helpers.iut_tool import panther_root
from tests.helpers.journal_state import (
    activate_workflow,
    journal_entries,
    journal_state_dir,
)
from tests.helpers.mcp_helpers import CapturingMcp
from tests.helpers.reply import http_ctx
from tests.helpers.stand_in_runs import STUBBORN, TIDY
from tests.helpers.verify_runs import CHECK_PATCH, check_run

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_panther_on_path")]

_FILE = {"relative_path": "entry.ivy"}
_CALLS = {
    "ivy_verify": _FILE,
    "ivy_compile": _FILE,
    "ivy_iut_test": {"protocol": "bgp", "test_name": "t", "iut_name": "frr_bgp"},
}
#: What a cancelled verify writes about itself.
_ROW = {"status": "INCOMPLETE", "reason": "cancelled"}


@pytest.fixture(autouse=True)
def _short_grace(monkeypatch):
    monkeypatch.setenv("IVY_LSP_CANCEL_GRACE", "0.3")
    monkeypatch.setenv("IVY_LSP_IUT_CANCEL_GRACE", "0.3")
    monkeypatch.setattr(ServerInterpreter, "importable", lambda _self, _module: True)
    reset_config()


@pytest.fixture
def register(tmp_path, monkeypatch):
    """Register the three tools on a server, every run of theirs being a stand-in."""

    def on(app, command, place="server"):
        root, submodule = panther_root(tmp_path / place, command.script)
        (submodule / "entry.ivy").write_text("#lang ivy1.7\n")
        ctx = ToolContext(root=str(submodule))
        with monkeypatch.context() as patched:
            patched.setattr(sys, "executable", str(command.path))
            register_verification_tools(app, ctx)
        register_iut_testing_tools(app, ctx)
        return app

    return on


@pytest.fixture
def delegate_to(monkeypatch):
    """Send this thread's calls to a host. The host, in its own thread, has none."""
    here = threading.current_thread()

    def on(port):
        monkeypatch.setattr(
            tools_mod,
            "get_sidecar_port",
            lambda: port if threading.current_thread() is here else None,
        )
        # The host holds no workspace, as this server does: a call is sent.
        sidecar_client.set_sidecar_host_selection(port, {"group": None, "layers": []})

    yield on
    sidecar_client.set_sidecar_host_selection(None, None)


@pytest.mark.parametrize("name", _CALLS)
async def test_a_cancel_of_the_task_ends_the_run(name, register, stand_in):
    command = stand_in(STUBBORN)
    tool = register(CapturingMcp(), command).tools[name]
    call = asyncio.ensure_future(tool(**_CALLS[name], mcp_ctx=http_ctx()))
    await command.started()
    call.cancel()
    reply = await call

    assert await command.left() == []
    outcome = reply.structuredContent["outcome"]
    assert (outcome["status"], outcome["reason"]) == ("INCOMPLETE", "cancelled")
    assert outcome["partial"] is True


async def _cancelled_by_its_scope(tool, started, arguments) -> float:
    """Call *tool* in a scope, and cancel the scope once *started* returns.

    Returns:
        The seconds from the cancel to the end of the call.
    """
    with anyio.CancelScope() as scope:

        async def cancel_once_started():
            await started()
            scope.cancel()
            return time.monotonic()

        canceller = asyncio.ensure_future(cancel_once_started())
        await tool(**arguments)
    return time.monotonic() - await canceller


@pytest.mark.parametrize("name", _CALLS)
async def test_a_cancel_of_the_scope_ends_the_run(name, register, stand_in):
    command = stand_in(STUBBORN)
    tool = register(CapturingMcp(), command).tools[name]
    await _cancelled_by_its_scope(tool, command.started, _CALLS[name])

    assert await command.left() == []


@pytest.mark.parametrize(
    ("name", "own", "other"),
    [
        ("ivy_iut_test", "IVY_LSP_IUT_CANCEL_GRACE", "IVY_LSP_CANCEL_GRACE"),
        ("ivy_verify", "IVY_LSP_CANCEL_GRACE", "IVY_LSP_IUT_CANCEL_GRACE"),
    ],
)
async def test_a_cancel_of_the_scope_leaves_the_run_its_own_grace(
    name, own, other, register, stand_in, monkeypatch
):
    """A cancelled scope cancels every later wait too, which must not cut it."""
    monkeypatch.setenv(own, "10")
    monkeypatch.setenv(other, "0")
    reset_config()
    command = stand_in(TIDY)
    tool = register(CapturingMcp(), command).tools[name]
    await _cancelled_by_its_scope(tool, command.started, _CALLS[name])

    assert command.tidied
    assert await command.left() == []


@pytest.mark.parametrize("name", _CALLS)
async def test_a_cancel_of_a_delegated_call_ends_the_hosts_run(
    name, register, stand_in
):
    from mcp.server.fastmcp import FastMCP

    command = stand_in(STUBBORN)
    async with served(register(FastMCP("host"), command)) as port:
        call = asyncio.ensure_future(
            call_sidecar_once(port, name, dict(_CALLS[name]), 60.0)
        )
        await command.started()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

        assert await command.left(within=8.0) == []


@contextlib.asynccontextmanager
async def _client_of(app):
    """An MCP client connected to *app* in memory."""
    from mcp.shared.memory import create_connected_server_and_client_session

    async with create_connected_server_and_client_session(app._mcp_server) as client:
        yield client


async def _cancel_as_the_client(client, call) -> None:
    """Send the cancel of *call*, the client's latest, and read its answer."""
    from mcp import types
    from mcp.shared.exceptions import McpError

    # The library numbers a session's requests; the running one is the latest.
    params = types.CancelledNotificationParams(requestId=client._request_id - 1)
    await client.send_notification(
        types.ClientNotification(types.CancelledNotification(params=params))
    )
    with pytest.raises(McpError, match="cancelled"):
        await call


@pytest.mark.parametrize("name", _CALLS)
async def test_a_clients_cancel_of_a_delegated_call_ends_the_hosts_run(
    name, register, stand_in, delegate_to
):
    """The library cancels the scope the handler runs in, and all it opened there."""
    from mcp.server.fastmcp import FastMCP

    the_hosts, its_own = stand_in(STUBBORN), stand_in(STUBBORN)
    async with served(register(FastMCP("host"), the_hosts, "host")) as port:
        delegate_to(port)
        async with _client_of(register(FastMCP("front"), its_own)) as client:
            call = asyncio.ensure_future(client.call_tool(name, dict(_CALLS[name])))
            await the_hosts.started()
            await _cancel_as_the_client(client, call)
            left = await the_hosts.left(within=8.0)
    assert left == []
    assert its_own.pids() == []


async def test_a_host_that_never_answers_holds_a_cancelled_call_for_seconds(
    monkeypatch, delegate_to
):
    """One bound covers the forwarded cancel and the end of the connection."""
    from mcp.server.fastmcp import FastMCP

    monkeypatch.setenv("IVY_LSP_SIDECAR_HANDSHAKE_TIMEOUT", "3")
    reset_config()
    frozen, thaw, ran_here = threading.Event(), threading.Event(), []
    host = FastMCP("host")

    async def ivy_slow() -> dict:
        ran_here.append("ivy_slow")
        return {"success": True}

    async def hang() -> dict:
        frozen.set()
        thaw.wait(20)  # The host's event loop stands still: it answers nothing.
        return {"success": True}

    host.tool("ivy_slow")(hang)
    async with served(host) as port:
        delegate_to(port)
        try:
            took = await _cancelled_by_its_scope(
                tools_mod.safe_tool(ivy_slow),
                lambda: asyncio.to_thread(frozen.wait, 10),
                {},
            )
        finally:
            thaw.set()
    assert frozen.is_set() and ran_here == []
    assert took < 5.0  # Two bounds in a row would take 6.


@pytest.mark.parametrize(
    ("late", "stops"),
    [(0.5, True), (4.0, False)],
    ids=["within the bound", "after the bound"],
)
async def test_a_cancel_waits_for_the_host_to_take_the_call(late, stops, monkeypatch):
    """The host reads the call *late* seconds after the send, and a cancel at once."""
    from mcp.server.fastmcp import FastMCP

    monkeypatch.setenv("IVY_LSP_SIDECAR_HANDSHAKE_TIMEOUT", "2")
    reset_config()
    host = FastMCP("host")
    sent, started, stopped = (threading.Event() for _ in range(3))
    app = host.streamable_http_app()

    @host.tool()
    async def ivy_slow() -> None:
        started.set()
        try:
            await asyncio.sleep(30)
        finally:
            stopped.set()

    async def reads_a_call_late(scope, receive, send):
        async def reading():
            message = await receive()
            if b'"tools/call"' in message.get("body", b""):
                sent.set()
                await asyncio.sleep(late)
            return message

        await app(scope, reading, send)

    monkeypatch.setattr(host, "streamable_http_app", lambda: reads_a_call_late)
    async with served(host) as port:
        call = asyncio.ensure_future(call_sidecar_once(port, "ivy_slow", {}, 60.0))
        assert await asyncio.to_thread(sent.wait, 10)
        cancelled_at = time.monotonic()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        took = time.monotonic() - cancelled_at
        assert await asyncio.to_thread(started.wait, 10)
        assert await asyncio.to_thread(stopped.wait, 5 if stops else 0.5) is stops
    assert took < 3.5  # The bound is 2; two bounds in a row would take 4.


@pytest.mark.parametrize("cancels", [True, False], ids=["cancelled", "waited-for"])
async def test_a_call_whose_host_goes_before_its_reply_ends_as_its_caller_did(cancels):
    """The connection ends with no reply begun: lost, unless the caller cancelled."""
    from mcp.server.fastmcp import FastMCP

    host, sent = FastMCP("host"), asyncio.Event()

    @host.tool()
    async def ivy_slow() -> None:
        """Never reached."""

    async def pass_on(reader, writer, call_ends=False):
        with contextlib.suppress(ConnectionError):
            while data := await reader.read(65536):
                if call_ends and b'"tools/call"' in data:
                    sent.set()
                    await asyncio.sleep(0.5)
                    break
                writer.write(data)
                await writer.drain()
        writer.close()

    async with served(host) as port:

        async def relay(reader, writer):
            from_host, to_host = await asyncio.open_connection("127.0.0.1", port)
            replies = asyncio.create_task(pass_on(from_host, writer))
            await pass_on(reader, to_host, call_ends=True)
            await replies

        async with await asyncio.start_server(relay, "127.0.0.1", 0) as between:
            seen_at = between.sockets[0].getsockname()[1]
            call = asyncio.ensure_future(
                call_sidecar_once(seen_at, "ivy_slow", {}, 60.0)
            )
            await asyncio.wait_for(sent.wait(), 10)
            if not cancels:
                assert isinstance(await call, LostInFlight)
                return
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        ({}, {"isolate": "*"}),
        ({"isolate": "iso_a", "seed": 3}, {"isolate": "iso_a", "seed": 3}),
    ],
    ids=["whole file", "one isolate"],
)
async def test_a_cancelled_verify_is_journalled_once(
    register, stand_in, tmp_path, arguments, said
):
    command = stand_in(STUBBORN)
    verify = register(CapturingMcp(), command).tools["ivy_verify"]
    (root,) = tmp_path.rglob("panther_ivy")
    state = journal_state_dir(root)
    activate_workflow(state)
    call = asyncio.ensure_future(
        verify(**_FILE, **arguments, protocol="bgp", mcp_ctx=http_ctx())
    )
    await command.started()
    call.cancel()
    reply = await call

    (row,) = [e for e in journal_entries(state) if e["type"] == "verify_result"]
    assert row["payload"] == {**_ROW, **said}
    assert reply.structuredContent["journal_event_ids"] == [row["event_id"]]


async def test_a_verify_cancelled_again_while_it_is_stopped_is_journalled_once(
    register, stand_in, tmp_path, monkeypatch
):
    """The second cancel cuts the grace short, and the call answers before its run."""
    monkeypatch.setenv("IVY_LSP_CANCEL_GRACE", "600")
    reset_config()
    command = stand_in(STUBBORN)
    verify = register(CapturingMcp(), command).tools["ivy_verify"]
    (root,) = tmp_path.rglob("panther_ivy")
    state = journal_state_dir(root)
    activate_workflow(state)
    call = asyncio.ensure_future(verify(**_FILE, protocol="bgp", mcp_ctx=http_ctx()))
    await command.started()
    call.cancel()
    await asyncio.sleep(0.2)
    assert len(await command.left(within=0.0)) == 2
    call.cancel()
    reply = await asyncio.wait_for(call, timeout=5.0)

    assert await command.left() == []
    await asyncio.sleep(0.2)  # Time for the ended run to write a row of its own.
    (row,) = [e for e in journal_entries(state) if e["type"] == "verify_result"]
    assert row["payload"] == {**_ROW, "isolate": "*"}
    assert reply.structuredContent["journal_event_ids"] == [row["event_id"]]


async def test_a_verify_that_has_ended_is_not_journalled_as_cancelled_too(
    register, stand_in, tmp_path, monkeypatch
):
    """The cancel lands after the run, while its result is kept for a repeat."""
    monkeypatch.setattr(CHECK_PATCH, AsyncMock(return_value=check_run("iso_a")))
    verify = register(CapturingMcp(), stand_in(STUBBORN)).tools["ivy_verify"]
    (root,) = tmp_path.rglob("panther_ivy")
    state = journal_state_dir(root)
    activate_workflow(state)
    keeping = asyncio.Event()

    async def keep(*_args):
        keeping.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(recovery, "keep", keep)
    call = asyncio.ensure_future(verify(**_FILE, protocol="bgp", mcp_ctx=http_ctx()))
    await asyncio.wait_for(keeping.wait(), timeout=15.0)
    rows = [e for e in journal_entries(state) if e["type"] == "verify_result"]
    call.cancel()
    reply = await call

    assert reply.structuredContent["outcome"]["reason"] == "cancelled"
    assert [row["payload"]["status"] for row in rows] == ["PASS"]
    assert [e for e in journal_entries(state) if e["type"] == "verify_result"] == rows


async def test_a_verify_cancelled_before_its_turn_writes_no_row(
    register, stand_in, tmp_path, monkeypatch
):
    monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", "1")
    reset_config()
    command = stand_in(STUBBORN)
    tools = register(CapturingMcp(), command).tools
    (root,) = tmp_path.rglob("panther_ivy")
    state = journal_state_dir(root)
    activate_workflow(state)
    first = asyncio.ensure_future(tools["ivy_compile"](**_FILE))
    await command.started()
    call = asyncio.ensure_future(tools["ivy_verify"](**_FILE, protocol="bgp"))

    def waits_for_a_slot():
        return [
            row
            for row in progress.records()
            if (row["name"], row["phase"]) == ("ivy_verify", "queued") and row["detail"]
        ]

    deadline = time.monotonic() + 15
    while not waits_for_a_slot():
        assert time.monotonic() < deadline, "the verify never waited for a slot"
        await asyncio.sleep(0.02)
    call.cancel()
    await call
    first.cancel()
    await first

    assert journal_entries(state) == []


async def test_a_cancelled_verify_does_not_hold_the_next_one(register, stand_in):
    """The key that marks a file as being verified goes with the run."""
    command = stand_in(STUBBORN)
    verify = register(CapturingMcp(), command).tools["ivy_verify"]
    for _ in range(2):
        call = asyncio.ensure_future(verify(**_FILE))
        await asyncio.wait_for(command.started(), timeout=5.0)
        call.cancel()
        await call
        command.forget()


async def test_the_session_survives_a_cancelled_call():
    """The MCP library answers a cancelled call; a second answer ends the session."""
    from mcp.server.fastmcp import FastMCP

    app = FastMCP("server")
    running = asyncio.Event()

    async def ivy_slow(seconds: int) -> dict:
        running.set()
        await asyncio.sleep(seconds)
        return {"success": True}

    app.tool()(tools_mod.safe_tool(ivy_slow))
    async with _client_of(app) as client:
        call = asyncio.ensure_future(client.call_tool("ivy_slow", {"seconds": 60}))
        await running.wait()
        await _cancel_as_the_client(client, call)
        again = await client.call_tool("ivy_slow", {"seconds": 0})
    assert not again.isError
