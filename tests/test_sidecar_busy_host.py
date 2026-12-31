"""A busy sidecar host keeps its session; a gone one is dropped.

A delegator holds the sidecar host its calls go to, re-read at each monitor
poll. A host whose port accepts the connection but whose ``/health`` does not
answer in time is a busy host: its tool loop is running a call, and the
delegator keeps holding it, up to the longest runner deadline plus the
delegation margin. A host whose port refuses the connection, or that answers
for another workspace or process, is gone and dropped at that poll.

While the held route is not the session's own and its session slot names a
port, the monitor checks that port every poll interval (2 s) and re-reads a
held workspace-slot host only once the held interval (30 s) has passed. A call
answered by another session's server, in a session that has a Language Server
of its own, carries one ``slot_host_answered:`` warning saying why.

The busy cases run against a real local socket that listens and never accepts,
so the health fetch times out as it does against a host whose loop is held.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import os
import socket
import urllib.error
from collections.abc import Callable
from unittest.mock import AsyncMock, patch

import pytest
from mcp.types import CallToolResult, TextContent

from ivy_lsp.infra.config import get_config, reset_config
from ivy_lsp.infra.observability.session import (
    CLAUDE_CONFIRMED,
    pin_session_id,
    reset_session_logger,
    reset_session_pin,
    workspace_hash,
)
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import server as server_mod
from ivy_lsp.mcp.client import ROUTE_OWN, ROUTE_SLOT, LostInFlight
from ivy_lsp.mcp.server import _next_poll_interval, _qualifying_route, _sidecar_monitor
from ivy_lsp.mcp.tools import _try_sidecar_delegation
from ivy_lsp.mcp.tools.formatters import format_tool_result
from tests.helpers.fake_urlopen import URLOPEN
from tests.helpers.reply import on_http, reply_text
from tests.helpers.sidecar_health import serve_health

pytestmark = pytest.mark.unit

_ROOT = "/a/workspace/root"
_HASH = workspace_hash(_ROOT)
_PARENT = 4242  # this delegator's parent: its Claude Code process
_PEER = 5151  # another session's Claude Code process
_OWN, _SLOT = 19860, 19861
_HOST_SESSION = "host-session"
_SERVER_LOGGER = "ivy_lsp.mcp.server"
_CODE = "slot_host_answered:"
_ENV_PREFIXES = ("IVY_LSP_TOOL_TIMEOUT_", "IVY_LSP_SIDECAR_")
_ENV_NAMES = ("IVY_LSP_DELEGATION_MARGIN", "IVY_WORKSPACE_ROOT", "IVY_SESSION_ID")


class _World:
    """The slot files, the hosts' ``/health`` answers, and which ports are real.

    A port in ``real`` is asked over the network: ``fetched`` does not count it,
    and its ``on_fetch`` never runs.
    """

    def __init__(self, directory):
        self.directory = directory
        self.health: dict[int, dict] = {}
        self.busy: set[int] = set()
        self.real: set[int] = set()
        self.fetched: list[int] = []
        # Run once, when the port is next read: something that happens meanwhile.
        self.on_fetch: dict[int, Callable[[], None]] = {}

    def own_slot(self, port: int) -> None:
        path = self.directory / f"ivy-sidecar-{_HASH}-{_PARENT}.port"
        path.write_text(str(port))

    def workspace_slot(self, port: int) -> None:
        (self.directory / f"ivy-mcp-{_HASH}.port").write_text(str(port))

    def serve(self, port: int, owner: int | None = None, **body) -> None:
        self.health[port] = {
            "workspace_root": _ROOT,
            "claude_code_pid": owner,
            "session_id": _HOST_SESSION,
            "selection": {"group": None, "layers": []},
            **body,
        }

    def stop(self, port: int) -> None:
        self.health.pop(port, None)


@pytest.fixture
def world(tmp_path, monkeypatch):
    held_before = sidecar_client.get_sidecar_route()
    sidecar_client.set_sidecar_route(None)
    the_world = _World(tmp_path)

    def answer(port):
        the_world.fetched.append(port)
        happens = the_world.on_fetch.pop(port, None)
        if happens is not None:
            happens()
        if port in the_world.busy:
            raise TimeoutError("timed out")
        return the_world.health.get(port)

    monkeypatch.setenv("IVY_LSP_RUNTIME_DIR", str(tmp_path))
    reset_config()
    serve_health(monkeypatch, answer, real_ports=the_world.real)
    monkeypatch.setattr(server_mod.os, "getppid", lambda: _PARENT)
    monkeypatch.setattr(
        server_mod, "claude_process_state", lambda _pid: CLAUDE_CONFIRMED
    )
    yield the_world
    sidecar_client.set_sidecar_route(held_before)
    sidecar_client.set_sidecar_host_session(None, None)
    sidecar_client.set_sidecar_host_selection(None, None)


@pytest.fixture
def delegator(world, monkeypatch, tmp_path):
    """A delegator whose event file is under *tmp_path*, holding no workspace."""
    for name in list(os.environ):
        if name.startswith(_ENV_PREFIXES) or name in _ENV_NAMES:
            monkeypatch.delenv(name, raising=False)
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(root))
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    # The text a reader gets is the rendered markdown, not the suite's raw JSON.
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    reset_config()
    reset_session_logger()
    reset_session_pin()
    pin_session_id("delegator-session")
    yield world
    reset_config()
    reset_session_logger()
    reset_session_pin()


@contextlib.contextmanager
def _never_accepting():
    """A local port that listens and never accepts: its ``/health`` times out."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(8)
    try:
        yield sock.getsockname()[1]
    finally:
        sock.close()


def _closed_port() -> int:
    """A local port nothing listens on: a connection to it is refused."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _bound() -> float:
    """The busy bound the config gives: the longest runner deadline plus the margin."""
    cfg = get_config()
    return max(cfg.effective_tool_timeouts().values()) + cfg.delegation_margin


async def _poll(times: int = 1) -> None:
    """Run the monitor for exactly ``times`` polls."""
    await _sidecar_monitor(
        _ROOT, _poll_interval=0.001, _held_interval=0.001, _max_iterations=times + 1
    )


def _monitor_lines(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _SERVER_LOGGER and r.levelno == logging.INFO
    ]


async def _delegate(result, tool: str = "ivy_verify"):
    """Delegate one call, answered as on the delegated hop.

    The stamped dict, whose ``warnings`` these tests read, rides only that
    hop; its text is the same reply a stdio client reads.
    """
    with (
        patch(
            "ivy_lsp.mcp.tools.call_sidecar_once",
            new_callable=AsyncMock,
            return_value=result,
        ),
        on_http(),
    ):
        return await _try_sidecar_delegation(
            tool, {"test_file": "t.ivy"}, 900.0, call_id="test-call-2"
        )


def _after(lines: list[str], marker: str) -> str:
    """The line right after the first line holding *marker*."""
    at = next(i for i, line in enumerate(lines) if marker in line)
    return lines[at + 1]


def _verify_reply() -> CallToolResult:
    outcome = {"tool": "ivy_verify", "status": "PASS", "reason": None}
    return CallToolResult(
        content=[TextContent(type="text", text="done")],
        structuredContent={"success": True, "outcome": outcome},
    )


def _coded(warnings) -> list[str]:
    return [w for w in warnings or [] if isinstance(w, str) and w.startswith(_CODE)]


class TestABusyHostIsKept:
    async def test_a_held_own_host_whose_health_times_out_keeps_its_route(
        self, world, caplog
    ):
        caplog.set_level(logging.INFO, logger=_SERVER_LOGGER)
        world.workspace_slot(_SLOT)
        world.serve(_SLOT, owner=_PEER)
        with _never_accepting() as port:
            world.real.add(port)
            world.own_slot(port)
            sidecar_client.set_sidecar_route((port, ROUTE_OWN))

            await _poll()

        assert sidecar_client.get_sidecar_route() == (port, ROUTE_OWN)
        assert any(
            f"port {port}" in line and "busy host" in line
            for line in _monitor_lines(caplog)
        )
        assert not any("(was: port" in line for line in _monitor_lines(caplog))

    async def test_a_held_own_host_whose_port_refuses_is_dropped(self, world):
        world.workspace_slot(_SLOT)
        world.serve(_SLOT, owner=_PEER)
        port = _closed_port()
        world.real.add(port)
        world.own_slot(port)
        sidecar_client.set_sidecar_route((port, ROUTE_OWN))

        await _poll()

        assert sidecar_client.get_sidecar_route() == (_SLOT, ROUTE_SLOT)

    async def test_a_held_slot_host_whose_health_times_out_keeps_its_route(self, world):
        with _never_accepting() as port:
            world.real.add(port)
            world.workspace_slot(port)
            sidecar_client.set_sidecar_route((port, ROUTE_SLOT))

            await _poll()

        assert sidecar_client.get_sidecar_route() == (port, ROUTE_SLOT)

    async def test_a_busy_own_host_that_is_not_held_is_not_adopted(self, world):
        world.workspace_slot(_SLOT)
        world.serve(_SLOT, owner=_PEER)
        with _never_accepting() as port:
            world.real.add(port)
            world.own_slot(port)

            await _poll()

        assert sidecar_client.get_sidecar_route() == (_SLOT, ROUTE_SLOT)

    async def test_a_connect_that_times_out_is_a_busy_host(self):
        reason = TimeoutError("timed out")
        with patch(URLOPEN, side_effect=urllib.error.URLError(reason)):
            check = await sidecar_client.check_sidecar_host(_OWN, _ROOT)
        assert check.verdict == sidecar_client.HOST_BUSY

    async def test_a_refused_connection_is_no_answer(self):
        reason = ConnectionRefusedError(61, "Connection refused")
        with patch(URLOPEN, side_effect=urllib.error.URLError(reason)):
            check = await sidecar_client.check_sidecar_host(_OWN, _ROOT)
        assert check.verdict == sidecar_client.HOST_GONE


class TestTheBusyBound:
    async def test_a_busy_held_host_is_dropped_past_the_bound(self, world):
        port = 19870
        world.busy.add(port)
        world.own_slot(port)
        world.workspace_slot(_SLOT)
        world.serve(_SLOT, owner=_PEER)
        held = (port, ROUTE_OWN)
        sidecar_client.set_sidecar_route(held)
        bound = _bound()

        first = await _qualifying_route(_HASH, _ROOT, _PARENT, held, now=1000.0)
        kept = await _qualifying_route(
            _HASH, _ROOT, _PARENT, held, now=1000.0 + bound - 1.0
        )
        dropped = await _qualifying_route(
            _HASH, _ROOT, _PARENT, held, now=1000.0 + bound + 1.0
        )

        assert first == held
        assert kept == held
        assert dropped == (_SLOT, ROUTE_SLOT)
        failed = (port, f"failed its last check (busy past {bound:g} s)")
        assert sidecar_client.own_host_status() == failed
        # Still busy and no longer held: the reason it failed stands.
        sidecar_client.set_sidecar_route(dropped)
        again = await _qualifying_route(
            _HASH, _ROOT, _PARENT, dropped, now=1000.0 + bound + 3.0
        )
        assert again == dropped
        assert sidecar_client.own_host_status() == failed


class TestTheCadence:
    def test_the_own_host_is_checked_every_poll_while_another_route_is_held(self):
        route = (_SLOT, ROUTE_SLOT)
        assert (
            _next_poll_interval(
                route, elapsed=500.0, base=2.0, held=30.0, own_waiting=True
            )
            == 2.0
        )
        assert (
            _next_poll_interval(
                None, elapsed=500.0, base=2.0, held=30.0, own_waiting=True
            )
            == 2.0
        )
        assert (
            _next_poll_interval(
                route, elapsed=500.0, base=2.0, held=30.0, own_waiting=False
            )
            == 30.0
        )

    async def test_a_held_slot_host_is_re_read_only_after_the_held_interval(
        self, world
    ):
        world.own_slot(_OWN)  # its host does not answer: not adopted
        world.workspace_slot(_SLOT)
        world.serve(_SLOT, owner=_PEER)
        sidecar_client.set_sidecar_route((_SLOT, ROUTE_SLOT))
        clock = iter([0.0, 2.0, 4.0, 31.0, 33.0])

        # Polled at the 0.001 s base interval while away from its own host;
        # at the 30 s held interval the five polls would not end in time.
        await asyncio.wait_for(
            _sidecar_monitor(
                _ROOT,
                _poll_interval=0.001,
                _held_interval=30.0,
                _max_iterations=6,
                _clock=lambda: next(clock),
            ),
            timeout=10.0,
        )

        assert world.fetched.count(_OWN) == 5
        assert world.fetched.count(_SLOT) == 2
        assert sidecar_client.get_sidecar_route() == (_SLOT, ROUTE_SLOT)

    async def test_an_own_host_that_starts_while_a_slot_host_is_held_is_taken_next_poll(
        self, world
    ):
        world.workspace_slot(_SLOT)
        world.serve(_SLOT, owner=_PEER)
        sidecar_client.set_sidecar_route((_SLOT, ROUTE_SLOT))

        def own_server_starts() -> None:
            world.own_slot(_OWN)
            world.serve(_OWN, owner=_PARENT)

        # The session's own Language Server writes its slot while the first
        # poll reads the slot host; no session slot named a port before.
        world.on_fetch[_SLOT] = own_server_starts
        clock = itertools.count(0.0, 2.0)
        monitor = asyncio.create_task(
            _sidecar_monitor(
                _ROOT,
                _poll_interval=0.001,
                _held_interval=30.0,
                _clock=lambda: next(clock),
            )
        )

        # The second poll comes at the 0.001 s base interval, not the 30 s
        # held one: the monitor reads the session slot at every poll.
        try:
            for _ in range(500):
                if sidecar_client.get_sidecar_route() == (_OWN, ROUTE_OWN):
                    break
                await asyncio.sleep(0.01)
        finally:
            monitor.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await monitor

        assert sidecar_client.get_sidecar_route() == (_OWN, ROUTE_OWN)


class TestTheSlotAnswerWarning:
    async def test_an_own_host_not_adopted_yet(self, delegator):
        delegator.own_slot(_OWN)  # nothing answers there yet
        delegator.workspace_slot(_SLOT)
        delegator.serve(_SLOT, owner=_PEER)
        await _poll()
        assert sidecar_client.get_sidecar_route() == (_SLOT, ROUTE_SLOT)

        result = await _delegate(_verify_reply())

        [warning] = _coded(result.structuredContent.get("warnings"))
        assert f"session {_HOST_SESSION}, port {_SLOT}" in warning
        assert f"not this session's own (port {_OWN})" in warning
        assert warning.endswith("its own Language Server is not adopted yet")
        assert reply_text(result).count(warning) == 1

    async def test_an_own_host_gone_after_it_was_held(self, delegator):
        delegator.own_slot(_OWN)
        delegator.serve(_OWN, owner=_PARENT)
        delegator.workspace_slot(_SLOT)
        delegator.serve(_SLOT, owner=_PEER)
        await _poll()
        assert sidecar_client.get_sidecar_route() == (_OWN, ROUTE_OWN)
        delegator.stop(_OWN)
        await _poll()
        assert sidecar_client.get_sidecar_route() == (_SLOT, ROUTE_SLOT)
        reply = CallToolResult(
            content=[TextContent(type="text", text="{}")],
            structuredContent={"success": True, "mode": "includes", "files": []},
        )

        result = await _delegate(reply, tool="ivy_analysis")

        [warning] = _coded(result.structuredContent.get("warnings"))
        assert warning.endswith(
            "its own Language Server failed its last check "
            "(gone: its /health gave no answer)"
        )
        # The formatter prints the warnings under the body's heading, so no line
        # is added to the reply header.
        text = reply_text(result)
        heading = "## Include Graph (full workspace)"
        assert f"\n{heading}\n\n> **Warning**: {warning}\n" in text
        assert text.count(warning) == 1

    async def test_with_the_banner_off_the_line_comes_first(
        self, delegator, monkeypatch
    ):
        monkeypatch.setenv("IVY_LSP_NO_CONTEXT_BANNER", "1")
        reset_config()
        delegator.own_slot(_OWN)
        delegator.workspace_slot(_SLOT)
        delegator.serve(_SLOT, owner=_PEER)
        await _poll()
        sent = _verify_reply().structuredContent
        text = format_tool_result("ivy_verify", sent)
        reply = CallToolResult(content=[TextContent(type="text", text=text)])

        result = await _delegate(reply)

        # With no banner, the line follows the header's outcome lines.
        lines = reply_text(result).splitlines()
        assert lines[0].startswith("**Outcome**: ")
        added = _after(lines, "**Contract**: ")
        assert added.startswith(f"> **Warning**: {_CODE}")
        assert [line for line in lines if line != added] == text.splitlines()
        assert "**Sidecar host**" not in reply_text(result)

    async def test_a_reused_port_answering_for_another_process(self, delegator):
        delegator.own_slot(_OWN)
        delegator.serve(_OWN, owner=_PEER)  # a peer's host took the port
        delegator.workspace_slot(_OWN)
        await _poll()
        assert sidecar_client.get_sidecar_route() == (_OWN, ROUTE_SLOT)

        result = await _delegate(_verify_reply())

        [warning] = _coded(result.structuredContent.get("warnings"))
        assert f"port {_OWN}), not this session's own (port {_OWN})" in warning
        assert warning.endswith(
            "its own Language Server failed its last check "
            "(it answered for another workspace or process)"
        )

    async def test_a_result_with_no_structured_dict_gets_a_line(self, delegator):
        delegator.own_slot(_OWN)
        delegator.workspace_slot(_SLOT)
        delegator.serve(_SLOT, owner=_PEER)
        await _poll()
        reply = CallToolResult(content=[TextContent(type="text", text="plain")])

        result = await _delegate(reply)

        lines = reply_text(result).splitlines()
        coded = [line for line in lines if _CODE in line]
        assert len(coded) == 1
        assert "**Sidecar host**" in lines[0]
        assert lines[1] == coded[0]
        assert coded[0].startswith(f"> **Warning**: {_CODE}")
        assert lines[-1] == "plain"

    async def test_an_error_envelope_carries_it_too(self, delegator):
        delegator.own_slot(_OWN)
        delegator.workspace_slot(_SLOT)
        delegator.serve(_SLOT, owner=_PEER)
        await _poll()
        reply = CallToolResult(
            content=[TextContent(type="text", text="boom")],
            structuredContent={"success": False, "message": "boom"},
            isError=True,
        )

        result = await _delegate(reply)

        [warning] = _coded(result.structuredContent.get("warnings"))
        assert reply_text(result).count(warning) == 1
        assert result.isError

    async def test_none_without_a_session_slot_port(self, delegator):
        delegator.workspace_slot(_SLOT)
        delegator.serve(_SLOT, owner=_PEER)
        await _poll()
        assert sidecar_client.get_sidecar_route() == (_SLOT, ROUTE_SLOT)

        result = await _delegate(_verify_reply())

        assert _coded(result.structuredContent.get("warnings")) == []
        assert _CODE not in reply_text(result)

    async def test_none_when_the_own_host_answers(self, delegator):
        delegator.own_slot(_OWN)
        delegator.serve(_OWN, owner=_PARENT)
        await _poll()
        assert sidecar_client.get_sidecar_route() == (_OWN, ROUTE_OWN)

        result = await _delegate(_verify_reply())

        assert _coded(result.structuredContent.get("warnings")) == []

    async def test_none_on_a_reply_lost_in_flight(self, delegator):
        delegator.own_slot(_OWN)
        delegator.workspace_slot(_SLOT)
        delegator.serve(_SLOT, owner=_PEER)
        await _poll()

        result = await _delegate(
            LostInFlight(tool="ivy_verify", elapsed_s=12.0, cause="the deadline")
        )

        assert _coded(result.structuredContent.get("warnings")) == []
        assert _CODE not in reply_text(result)
