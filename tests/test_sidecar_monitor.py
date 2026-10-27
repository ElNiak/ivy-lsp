"""The sidecar monitor: which Language Server a delegator hands its calls to.

A session's MCP server delegates most tool calls to a Language Server that
hosts an MCP sidecar. At every poll the monitor decides which one it holds:

- its own, when this process's parent is a confirmed Claude Code process, the
  session slot of that process names a port, and that port's ``/health``
  answers with this workspace root and that owner;
- else the workspace slot's port, when its ``/health`` answers with this
  workspace root;
- else none.

A held port whose host gives no answer, or answers for another workspace or
owner, is dropped at that poll; one whose ``/health`` times out is a busy host,
kept up to the busy bound (``test_sidecar_busy_host.py``). The slot files are
real files in ``tmp_path``; ``/health`` is answered from a table.
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import patch

import pytest

from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability.session import (
    CLAUDE_ABSENT,
    CLAUDE_CONFIRMED,
    CLAUDE_UNDETERMINED,
    workspace_hash,
)
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import server as server_mod
from ivy_lsp.mcp.client import ROUTE_OWN, ROUTE_SLOT
from ivy_lsp.mcp.server import _next_poll_interval, _sidecar_monitor

pytestmark = pytest.mark.unit

_ROOT = "/a/workspace/root"
_HASH = workspace_hash(_ROOT)
_PARENT = 4242  # this delegator's parent: its Claude Code process
_PEER = 5151  # another session's Claude Code process
_OWN_PORT, _PEER_PORT, _THIRD_PORT = 19850, 19851, 19852
_SERVER_LOGGER = "ivy_lsp.mcp.server"
_CLIENT_LOGGER = "ivy_lsp.mcp.client"


class _World:
    """The slot files, the sidecars that answer, and this process's parent."""

    def __init__(self, directory):
        self.directory = directory
        self.health: dict[int, dict] = {}
        self.parent_state = CLAUDE_CONFIRMED

    def own_slot(self, port: int) -> None:
        path = self.directory / f"ivy-sidecar-{_HASH}-{_PARENT}.port"
        path.write_text(str(port))

    def workspace_slot(self, port: int) -> None:
        (self.directory / f"ivy-mcp-{_HASH}.port").write_text(str(port))

    def serve(self, port: int, owner: int | None = None, **body) -> None:
        self.health[port] = {
            "workspace_root": _ROOT,
            "claude_code_pid": owner,
            **body,
        }

    def stop(self, port: int) -> None:
        self.health.pop(port, None)


@pytest.fixture
def world(tmp_path, monkeypatch):
    held_before = sidecar_client.get_sidecar_route()
    sidecar_client.set_sidecar_route(None)
    the_world = _World(tmp_path)

    async def _fetch_health(port):
        return the_world.health.get(port)

    monkeypatch.setattr(sidecar_client, "_runtime_dir", lambda: str(tmp_path))
    monkeypatch.setattr(sidecar_client, "_fetch_health", _fetch_health)
    monkeypatch.setattr(server_mod.os, "getppid", lambda: _PARENT)
    monkeypatch.setattr(
        server_mod, "claude_process_state", lambda _pid: the_world.parent_state
    )
    yield the_world
    sidecar_client.set_sidecar_route(held_before)


async def _poll(times: int = 1) -> None:
    """Run the monitor for exactly ``times`` polls."""
    await _sidecar_monitor(
        _ROOT, _poll_interval=0.001, _held_interval=0.001, _max_iterations=times + 1
    )


def _monitor_lines(caplog, level=logging.INFO) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _SERVER_LOGGER and r.levelno == level
    ]


@pytest.mark.asyncio
async def test_monitor_skips_when_disabled():
    """Monitor exits immediately when IVY_MCP_DISABLE_UPGRADE=1."""
    with patch.dict("os.environ", {"IVY_MCP_DISABLE_UPGRADE": "1"}):
        task = asyncio.create_task(_sidecar_monitor("/workspace"))
        await asyncio.sleep(0.1)
        assert task.done()


class TestTheRule:
    async def test_own_when_the_session_slot_qualifies(self, world):
        world.own_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PARENT)

        await _poll()

        assert sidecar_client.get_sidecar_route() == (_OWN_PORT, ROUTE_OWN)
        assert sidecar_client.get_sidecar_port() == _OWN_PORT

    async def test_the_workspace_slot_when_there_is_no_session_slot(self, world):
        world.workspace_slot(_PEER_PORT)
        world.serve(_PEER_PORT, owner=_PEER)

        await _poll()

        assert sidecar_client.get_sidecar_route() == (_PEER_PORT, ROUTE_SLOT)

    async def test_none_when_nothing_qualifies(self, world):
        await _poll()

        assert sidecar_client.get_sidecar_route() is None
        assert sidecar_client.get_sidecar_port() is None

    async def test_a_workspace_slot_for_another_root_is_not_held(self, world):
        world.workspace_slot(_PEER_PORT)
        world.serve(_PEER_PORT, owner=_PEER, workspace_root="/another/root")

        await _poll()

        assert sidecar_client.get_sidecar_route() is None

    async def test_a_host_that_reports_no_owner_can_only_be_held_as_the_slot(
        self, world
    ):
        """A host started from older code answers ``/health`` with no owner."""
        world.own_slot(_OWN_PORT)
        world.workspace_slot(_OWN_PORT)
        world.health[_OWN_PORT] = {"workspace_root": _ROOT}

        await _poll()

        assert sidecar_client.get_sidecar_route() == (_OWN_PORT, ROUTE_SLOT)


class TestOwnFirst:
    async def test_own_is_preferred_over_a_newer_workspace_slot(self, world):
        world.own_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PARENT)
        world.workspace_slot(_PEER_PORT)
        world.serve(_PEER_PORT, owner=_PEER)

        await _poll()

        assert sidecar_client.get_sidecar_route() == (_OWN_PORT, ROUTE_OWN)

    async def test_a_peer_taking_the_workspace_slot_does_not_re_point_it(
        self, world, caplog
    ):
        caplog.set_level(logging.INFO, logger=_SERVER_LOGGER)
        world.own_slot(_OWN_PORT)
        world.workspace_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PARENT)
        await _poll()
        caplog.clear()

        world.workspace_slot(_PEER_PORT)
        world.serve(_PEER_PORT, owner=_PEER)
        await _poll(3)

        assert sidecar_client.get_sidecar_route() == (_OWN_PORT, ROUTE_OWN)
        assert [ln for ln in _monitor_lines(caplog) if "Holding" in ln] == []

    async def test_an_own_server_is_adopted_over_a_held_workspace_slot(self, world):
        world.workspace_slot(_PEER_PORT)
        world.serve(_PEER_PORT, owner=_PEER)
        await _poll()
        assert sidecar_client.get_sidecar_route() == (_PEER_PORT, ROUTE_SLOT)

        world.own_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PARENT)
        await _poll()

        assert sidecar_client.get_sidecar_route() == (_OWN_PORT, ROUTE_OWN)


class TestTheHostsEngine:
    """The engine code a qualifying host reports is kept with its port."""

    _ENGINE = {"told": True, "mode": "pinned", "commit": "a" * 40, "uncommitted": 0}

    @pytest.fixture(autouse=True)
    def _no_record(self):
        sidecar_client.set_sidecar_host_engine(None, {})
        yield
        sidecar_client.set_sidecar_host_engine(None, {})

    async def test_an_own_hosts_engine_is_kept(self, world):
        world.own_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PARENT, engine=self._ENGINE)

        await _poll()

        assert sidecar_client.sidecar_host_engine(_OWN_PORT) == (
            sidecar_client.HostEngine(True, self._ENGINE)
        )

    async def test_a_workspace_slot_hosts_engine_is_kept(self, world):
        world.workspace_slot(_PEER_PORT)
        world.serve(_PEER_PORT, owner=_PEER, engine={"told": False})

        await _poll()

        assert sidecar_client.sidecar_host_engine(_PEER_PORT) == (
            sidecar_client.HostEngine(True, {"told": False})
        )

    async def test_a_host_whose_health_predates_the_field_is_kept_as_not_reported(
        self, world
    ):
        world.own_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PARENT)

        await _poll()

        assert sidecar_client.sidecar_host_engine(_OWN_PORT) == (
            sidecar_client.HostEngine(False, None)
        )


class TestFallback:
    async def test_a_killed_own_server_is_dropped_at_the_next_poll(self, world):
        """Killed outright: its session slot stays and its port refuses."""
        world.own_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PARENT)
        world.workspace_slot(_PEER_PORT)
        world.serve(_PEER_PORT, owner=_PEER)
        await _poll()
        assert sidecar_client.get_sidecar_route() == (_OWN_PORT, ROUTE_OWN)

        world.stop(_OWN_PORT)
        await _poll()

        assert sidecar_client.get_sidecar_route() == (_PEER_PORT, ROUTE_SLOT)

    async def test_a_held_port_with_no_fallback_is_dropped_to_none(self, world):
        world.workspace_slot(_PEER_PORT)
        world.serve(_PEER_PORT, owner=_PEER)
        await _poll()
        assert sidecar_client.get_sidecar_port() == _PEER_PORT

        world.stop(_PEER_PORT)
        await _poll()

        assert sidecar_client.get_sidecar_route() is None

    async def test_a_stale_session_slot_whose_port_a_peer_took_is_refused_as_own(
        self, world
    ):
        """Ports are handed out lowest-free, so a peer can take a dead host's.

        The delegator may still reach that peer through the workspace slot,
        but never as its own.
        """
        world.own_slot(_OWN_PORT)
        world.workspace_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PEER)

        await _poll()

        assert sidecar_client.get_sidecar_route() == (_OWN_PORT, ROUTE_SLOT)

    async def test_a_stale_session_slot_does_not_hide_the_workspace_slot(self, world):
        world.own_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PEER)
        world.workspace_slot(_THIRD_PORT)
        world.serve(_THIRD_PORT, owner=None)

        await _poll()

        assert sidecar_client.get_sidecar_route() == (_THIRD_PORT, ROUTE_SLOT)


class TestTheParent:
    @pytest.mark.parametrize("state", [CLAUDE_ABSENT, CLAUDE_UNDETERMINED])
    async def test_an_unconfirmed_parent_reads_no_session_slot(self, world, state):
        world.parent_state = state
        world.own_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PARENT)

        await _poll(2)

        assert sidecar_client.get_sidecar_route() is None

    async def test_an_unconfirmed_parent_still_follows_the_workspace_slot(self, world):
        world.parent_state = CLAUDE_ABSENT
        world.own_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PARENT)
        world.workspace_slot(_PEER_PORT)
        world.serve(_PEER_PORT, owner=_PEER)

        await _poll()

        assert sidecar_client.get_sidecar_route() == (_PEER_PORT, ROUTE_SLOT)

    async def test_the_parent_is_asked_again_until_it_is_confirmed(
        self, world, monkeypatch
    ):
        """A delegator can start before Claude Code has written its record."""
        answers = [CLAUDE_UNDETERMINED, CLAUDE_ABSENT, CLAUDE_CONFIRMED]
        asked = []

        def _state(pid):
            asked.append(pid)
            return answers[len(asked) - 1]

        monkeypatch.setattr(server_mod, "claude_process_state", _state)
        world.own_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PARENT)

        await _poll(5)

        assert sidecar_client.get_sidecar_route() == (_OWN_PORT, ROUTE_OWN)
        # Asked at each poll until confirmed, then never again.
        assert asked == [_PARENT, _PARENT, _PARENT]


class TestTheLines:
    async def test_the_start_names_both_polled_paths(self, world, caplog):
        caplog.set_level(logging.INFO, logger=_SERVER_LOGGER)

        await _poll()

        (start,) = [ln for ln in _monitor_lines(caplog) if "Polling" in ln]
        assert sidecar_client.session_slot_path(_HASH, _PARENT) in start
        assert sidecar_client.port_file_path(_HASH) in start

    async def test_adopting_a_port_names_the_rule_and_what_it_replaces(
        self, world, caplog
    ):
        caplog.set_level(logging.INFO, logger=_SERVER_LOGGER)
        world.workspace_slot(_PEER_PORT)
        world.serve(_PEER_PORT, owner=_PEER)
        await _poll()
        world.own_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PARENT)
        await _poll()

        first, second = [ln for ln in _monitor_lines(caplog) if "Holding" in ln]
        assert f"port {_PEER_PORT}" in first and "rule slot" in first
        assert "was: no port" in first
        assert f"port {_OWN_PORT}" in second and "rule own" in second
        assert f"was: port {_PEER_PORT} by rule slot" in second

    async def test_dropping_a_port_says_rule_none_and_what_it_held(self, world, caplog):
        caplog.set_level(logging.INFO, logger=_SERVER_LOGGER)
        world.workspace_slot(_PEER_PORT)
        world.serve(_PEER_PORT, owner=_PEER)
        await _poll()
        caplog.clear()

        world.stop(_PEER_PORT)
        await _poll()

        (line,) = [ln for ln in _monitor_lines(caplog) if "Holding" in ln]
        assert "no port" in line and "rule none" in line
        assert f"was: port {_PEER_PORT} by rule slot" in line

    async def test_an_unchanged_hold_writes_no_line(self, world, caplog):
        caplog.set_level(logging.INFO, logger=_SERVER_LOGGER)
        world.own_slot(_OWN_PORT)
        world.serve(_OWN_PORT, owner=_PARENT)
        await _poll()
        caplog.clear()

        await _poll(4)

        assert [ln for ln in _monitor_lines(caplog) if "Holding" in ln] == []

    async def test_a_budget_skew_is_warned_at_adoption_and_not_at_each_poll(
        self, world, caplog
    ):
        cfg = get_config()
        world.own_slot(_OWN_PORT)
        world.serve(
            _OWN_PORT,
            owner=_PARENT,
            budgets={
                "tool_timeout_scale": cfg.tool_timeout_scale + 7.0,
                "delegation_margin": cfg.delegation_margin,
                "effective_tool_timeouts": cfg.effective_tool_timeouts(),
            },
        )
        caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)

        await _poll(4)

        warnings = [
            r
            for r in caplog.records
            if r.name == _CLIENT_LOGGER and r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "tool_timeout_scale" in warnings[0].getMessage()


class TestCadence:
    """2 s at first, 10 s after the first minute, 30 s once a port is held."""

    def test_a_held_port_is_checked_at_the_held_interval(self):
        route = (_OWN_PORT, ROUTE_OWN)

        assert _next_poll_interval(route, elapsed=5.0, base=2.0, held=30.0) == 30.0
        assert _next_poll_interval(route, elapsed=500.0, base=2.0, held=30.0) == 30.0

    def test_with_no_port_the_first_minute_polls_at_the_base_interval(self):
        assert _next_poll_interval(None, elapsed=60.0, base=2.0, held=30.0) == 2.0

    def test_with_no_port_after_the_first_minute_it_backs_off_to_ten(self):
        assert _next_poll_interval(None, elapsed=60.5, base=2.0, held=30.0) == 10.0

    def test_dropping_a_port_returns_to_the_no_port_cadence(self):
        assert _next_poll_interval(None, elapsed=900.0, base=2.0, held=30.0) == 10.0
