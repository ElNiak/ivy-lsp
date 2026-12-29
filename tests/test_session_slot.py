"""The session slot: a per-session port file beside the workspace slot.

Every sidecar host of a workspace overwrites one file, the workspace slot, so
that file names whichever host started last. A host whose parent is a
confirmed Claude Code process also writes a session slot, keyed by that
process's pid, so that the delegator with the same parent finds its own host.

This file covers the host's side: the slot's name, who writes one, and the
reaper that removes the slots dead sessions left behind.
"""

from __future__ import annotations

import asyncio
import errno
import fnmatch
import json
import logging
import os
import socket
import threading
import types
import urllib.request

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability.session import (
    CLAUDE_ABSENT,
    CLAUDE_CONFIRMED,
    CLAUDE_UNDETERMINED,
    workspace_hash,
)
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import sidecar

pytestmark = pytest.mark.unit

_ROOT = "/a/workspace/root"
_HASH = workspace_hash(_ROOT)
_OTHER_HASH = workspace_hash("/another/workspace/root")
_PID = 4242
_PORT = 19999
_SIDECAR_LOGGER = "ivy_lsp.mcp.sidecar"


@pytest.fixture
def runtime_dir(tmp_path, monkeypatch):
    """Both slots live in ``tmp_path`` for the test."""
    monkeypatch.setenv("IVY_LSP_RUNTIME_DIR", str(tmp_path))
    reset_config()
    return tmp_path


def _states(monkeypatch, by_pid):
    """Answer ``claude_process_state`` from a table; returns the pids asked."""
    asked = []

    def _state(pid):
        asked.append(pid)
        return by_pid[pid]

    monkeypatch.setattr(sidecar, "claude_process_state", _state)
    return asked


class TestNames:
    def test_the_session_slot_carries_the_workspace_hash_and_the_pid(self, tmp_path):
        path = sidecar_client.session_slot_path(_HASH, _PID, port_dir=str(tmp_path))

        assert path == str(tmp_path / f"ivy-sidecar-{_HASH}-{_PID}.port")

    def test_the_workspace_slot_keeps_its_name(self, tmp_path):
        path = sidecar_client.port_file_path(_HASH, port_dir=str(tmp_path))

        assert path == str(tmp_path / f"ivy-mcp-{_HASH}.port")

    def test_a_session_slot_is_never_taken_for_a_workspace_slot(self, tmp_path):
        session_slot = sidecar_client.session_slot_path(_HASH, _PID, str(tmp_path))
        workspace_slot = sidecar_client.port_file_path(_HASH, str(tmp_path))

        assert session_slot != workspace_slot
        assert not fnmatch.fnmatch(os.path.basename(session_slot), "ivy-mcp-*.port")

    def test_both_default_to_the_configured_runtime_dir(self, runtime_dir):
        assert os.path.dirname(sidecar_client.session_slot_path(_HASH, _PID)) == str(
            runtime_dir
        )
        assert os.path.dirname(sidecar_client.port_file_path(_HASH)) == str(runtime_dir)


class TestRead:
    def test_a_session_slot_gives_its_port(self, runtime_dir):
        (runtime_dir / f"ivy-sidecar-{_HASH}-{_PID}.port").write_text(f"{_PORT}\n")

        assert sidecar_client.read_session_slot(_HASH, _PID) == _PORT

    @pytest.mark.parametrize("content", [None, "", "not a port"])
    def test_a_missing_or_corrupt_session_slot_gives_none(self, runtime_dir, content):
        if content is not None:
            (runtime_dir / f"ivy-sidecar-{_HASH}-{_PID}.port").write_text(content)

        assert sidecar_client.read_session_slot(_HASH, _PID) is None

    def test_the_workspace_slot_reader_is_unchanged(self, runtime_dir):
        (runtime_dir / f"ivy-mcp-{_HASH}.port").write_text(str(_PORT))

        assert sidecar_client.read_port_file(ws_hash=_HASH) == _PORT
        assert sidecar_client.read_port_file(str(runtime_dir), _HASH) == _PORT
        assert sidecar_client.read_port_file(ws_hash=None) is None


class TestList:
    def test_only_this_workspaces_session_slots_are_listed(self, runtime_dir):
        mine = runtime_dir / f"ivy-sidecar-{_HASH}-{_PID}.port"
        also_mine = runtime_dir / f"ivy-sidecar-{_HASH}-77.port"
        for path in (
            mine,
            also_mine,
            runtime_dir / f"ivy-mcp-{_HASH}.port",
            runtime_dir / f"ivy-sidecar-{_OTHER_HASH}-{_PID}.port",
            runtime_dir / f"ivy-sidecar-{_HASH}-not-a-pid.port",
            runtime_dir / f"ivy-sidecar-{_HASH}-{_PID}.port.bak",
        ):
            path.write_text(str(_PORT))

        assert sorted(sidecar_client.list_session_slots(_HASH)) == sorted(
            [(str(mine), _PID), (str(also_mine), 77)]
        )

    def test_a_missing_directory_lists_nothing(self, tmp_path):
        assert sidecar_client.list_session_slots(_HASH, str(tmp_path / "gone")) == []


class TestWrite:
    def test_the_slot_holds_the_port_alone(self, runtime_dir):
        path = sidecar._write_session_slot(_ROOT, _PORT, _PID)

        assert path == sidecar_client.session_slot_path(_HASH, _PID)
        assert open(path).read() == str(_PORT)

    def test_writing_it_leaves_the_workspace_slot_alone(self, runtime_dir):
        workspace_slot = sidecar._write_port_file(_ROOT, _PORT)

        sidecar._write_session_slot(_ROOT, _PORT + 1, _PID)

        assert open(workspace_slot).read() == str(_PORT)

    def test_a_failed_write_warns_and_still_names_the_path(
        self, tmp_path, monkeypatch, caplog
    ):
        gone = tmp_path / "gone"
        monkeypatch.setenv("IVY_LSP_RUNTIME_DIR", str(gone))
        reset_config()
        caplog.set_level(logging.WARNING, logger=_SIDECAR_LOGGER)

        path = sidecar._write_session_slot(_ROOT, _PORT, _PID)

        assert path == str(gone / f"ivy-sidecar-{_HASH}-{_PID}.port")
        assert not os.path.exists(path)
        assert any(path in record.getMessage() for record in caplog.records)


class TestConfirmedParent:
    """A host serves its parent only when Claude Code's record confirms it."""

    @pytest.fixture(autouse=True)
    def _parent(self, monkeypatch):
        monkeypatch.setattr(sidecar.os, "getppid", lambda: _PID)

    def _script(self, monkeypatch, answers):
        remaining = list(answers)
        asked = []

        def _state(pid):
            asked.append(pid)
            return remaining.pop(0)

        monkeypatch.setattr(sidecar, "claude_process_state", _state)
        return asked

    def test_a_confirmed_parent_is_the_owner(self, monkeypatch):
        asked = self._script(monkeypatch, [CLAUDE_CONFIRMED])

        assert sidecar._confirmed_claude_parent() == _PID
        assert asked == [_PID]

    def test_a_parent_that_is_not_claude_code_is_no_owner(self, monkeypatch, caplog):
        asked = self._script(monkeypatch, [CLAUDE_ABSENT])
        caplog.set_level(logging.INFO, logger=_SIDECAR_LOGGER)

        assert sidecar._confirmed_claude_parent() is None
        assert asked == [_PID]
        (line,) = [r.getMessage() for r in caplog.records]
        assert str(_PID) in line and CLAUDE_ABSENT in line

    def test_an_undetermined_answer_is_asked_once_more(self, monkeypatch):
        asked = self._script(monkeypatch, [CLAUDE_UNDETERMINED, CLAUDE_CONFIRMED])

        assert sidecar._confirmed_claude_parent() == _PID
        assert asked == [_PID, _PID]

    def test_twice_undetermined_is_no_owner_and_says_so(self, monkeypatch, caplog):
        asked = self._script(monkeypatch, [CLAUDE_UNDETERMINED, CLAUDE_UNDETERMINED])
        caplog.set_level(logging.INFO, logger=_SIDECAR_LOGGER)

        assert sidecar._confirmed_claude_parent() is None
        assert asked == [_PID, _PID]
        (line,) = [r.getMessage() for r in caplog.records]
        assert str(_PID) in line and CLAUDE_UNDETERMINED in line


class TestReaper:
    """A starting host removes the slots dead sessions of its workspace left."""

    def _slot(self, runtime_dir, pid, ws_hash=_HASH):
        path = runtime_dir / f"ivy-sidecar-{ws_hash}-{pid}.port"
        path.write_text(str(_PORT))
        return path

    def test_a_dead_owners_slot_is_removed(self, runtime_dir, monkeypatch):
        dead = self._slot(runtime_dir, 11)
        _states(monkeypatch, {11: CLAUDE_ABSENT})

        assert sidecar._reap_session_slots(_ROOT, keep=None) == (1, 0, 0)
        assert not dead.exists()

    def test_a_live_owners_slot_is_left(self, runtime_dir, monkeypatch):
        live = self._slot(runtime_dir, 12)
        _states(monkeypatch, {12: CLAUDE_CONFIRMED})

        assert sidecar._reap_session_slots(_ROOT, keep=None) == (0, 0, 0)
        assert live.exists()

    def test_a_slot_ps_could_not_judge_is_left_and_counted(
        self, runtime_dir, monkeypatch
    ):
        unknown = self._slot(runtime_dir, 13)
        _states(monkeypatch, {13: CLAUDE_UNDETERMINED})

        assert sidecar._reap_session_slots(_ROOT, keep=None) == (0, 1, 0)
        assert unknown.exists()

    def test_the_hosts_own_slot_is_never_asked_about(self, runtime_dir, monkeypatch):
        own = self._slot(runtime_dir, _PID)
        asked = _states(monkeypatch, {})

        assert sidecar._reap_session_slots(_ROOT, keep=str(own)) == (0, 0, 0)
        assert own.exists()
        assert asked == []

    def test_the_workspace_slot_and_other_workspaces_are_never_touched(
        self, runtime_dir, monkeypatch
    ):
        workspace_slot = runtime_dir / f"ivy-mcp-{_HASH}.port"
        workspace_slot.write_text(str(_PORT))
        other_workspace = self._slot(runtime_dir, 11, ws_hash=_OTHER_HASH)
        asked = _states(monkeypatch, {})

        assert sidecar._reap_session_slots(_ROOT, keep=None) == (0, 0, 0)
        assert workspace_slot.exists() and other_workspace.exists()
        assert asked == []

    def test_slots_past_the_time_bound_are_left_and_counted(
        self, runtime_dir, monkeypatch
    ):
        first, second = self._slot(runtime_dir, 11), self._slot(runtime_dir, 12)
        asked = _states(monkeypatch, {11: CLAUDE_ABSENT, 12: CLAUDE_ABSENT})

        assert sidecar._reap_session_slots(_ROOT, keep=None, budget_s=0.0) == (0, 0, 2)
        assert first.exists() and second.exists()
        assert asked == []

    def test_one_line_says_what_the_pass_did(self, runtime_dir, monkeypatch, caplog):
        self._slot(runtime_dir, 11)
        self._slot(runtime_dir, 13)
        _states(monkeypatch, {11: CLAUDE_ABSENT, 13: CLAUDE_UNDETERMINED})
        caplog.set_level(logging.INFO, logger=_SIDECAR_LOGGER)

        sidecar._reap_session_slots(_ROOT, keep=None)

        (line,) = [r.getMessage() for r in caplog.records]
        assert "removed 1" in line
        assert "1 left undetermined" in line
        assert "0 not reached" in line

    def test_a_pass_with_nothing_to_judge_says_nothing(
        self, runtime_dir, monkeypatch, caplog
    ):
        _states(monkeypatch, {})
        caplog.set_level(logging.INFO, logger=_SIDECAR_LOGGER)

        assert sidecar._reap_session_slots(_ROOT, keep=None) == (0, 0, 0)
        assert caplog.records == []


def _free_port() -> int:
    """A port no socket holds at the moment of the call."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _bind_errno(port: int) -> int | None:
    """Bind *port* from a fresh socket, as a peer would; the errno, or None."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            return exc.errno
    return None


def _hold_consecutive_ports(count: int) -> list[socket.socket]:
    """Bind *count* consecutive free ports, as other servers would hold them.

    The run starts at a port the system hands out, so no port another process
    on this machine expects is ever taken. The caller closes the sockets.
    """
    for _ in range(50):
        first = _free_port()
        if first + count > 65536:
            continue
        held: list[socket.socket] = []
        try:
            for port in range(first, first + count):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                held.append(sock)
                sock.bind(("127.0.0.1", port))
        except OSError:
            for sock in held:
                sock.close()
            continue
        return held
    raise RuntimeError(f"no run of {count} free consecutive ports found")


def _record_sidecar_binds(monkeypatch) -> list:
    """Record every address the sidecar module binds; the record.

    Only the sidecar module's ``socket`` is replaced, so a test's own probes,
    which bind through the real module, stay out of the record.
    """
    bound: list = []

    class _RecordingSocket(socket.socket):
        def bind(self, address):
            bound.append(address)
            super().bind(address)

    spy = types.SimpleNamespace(**vars(socket))
    spy.socket = _RecordingSocket
    monkeypatch.setattr(sidecar, "socket", spy)
    return bound


def _fake_start(monkeypatch, serve, seen: dict, root: str = _ROOT) -> None:
    """Fake everything ``start_mcp_http_thread`` reaches but the bind and slots.

    The bind is the real one, on a port the system picks, so a test sees the
    socket the start hands its sidecar. The fakes record into *seen*. *root*
    is the root the Language Server hands over; ``""`` is an indexer with no
    root yet.
    """
    seen["reaped"] = threading.Event()

    def _fake_reap(root, keep):
        seen["reap"] = (root, keep)
        seen["reaped"].set()

    import ivy_lsp.mcp.context as context_mod
    import ivy_lsp.mcp.server as server_mod

    monkeypatch.setattr(
        context_mod.ToolContext,
        "from_lsp_server",
        staticmethod(lambda _server: types.SimpleNamespace(root=root)),
    )
    monkeypatch.setattr(server_mod, "create_mcp_app", lambda _ctx: object())
    monkeypatch.setattr(sidecar, "_serve_mcp_http", serve)
    monkeypatch.setattr(sidecar, "_reap_session_slots", _fake_reap)


def _started_lines(caplog) -> list[str]:
    """The sidecar's own "started" lines: the INFO line and the milestone."""
    return [
        r.getMessage()
        for r in caplog.records
        if "sidecar started on" in r.getMessage()
        or "sidecar thread started" in r.getMessage()
    ]


class TestStartWritesTheSlots:
    """``start_mcp_http_thread``, with the server faked."""

    @pytest.fixture
    def started(self, runtime_dir, monkeypatch):
        seen: dict = {}

        async def _fake_serve(
            mcp_app, sock, workspace_root, ctx=None, start=None, owner_pid=None
        ):
            # No slot may exist before the port answers.
            seen["slots_at_bind"] = sorted(os.listdir(runtime_dir))
            seen["port"] = sock.getsockname()[1]
            seen["owner_pid"] = owner_pid
            # The port is held from the choice on: no peer can take it.
            seen["peer_bind"] = _bind_errno(seen["port"])
            start.serving()

        _fake_start(monkeypatch, _fake_serve, seen)
        return seen

    def test_a_confirmed_host_writes_both_slots_after_the_bind(
        self, started, runtime_dir, monkeypatch
    ):
        monkeypatch.setattr(sidecar, "_confirmed_claude_parent", lambda: _PID)

        thread, port, port_file, session_slot = sidecar.start_mcp_http_thread(object())
        thread.join(timeout=10)

        assert port == started["port"]
        assert port_file == sidecar_client.port_file_path(_HASH)
        assert session_slot == sidecar_client.session_slot_path(_HASH, _PID)
        assert open(port_file).read() == str(port)
        assert open(session_slot).read() == str(port)
        assert started["slots_at_bind"] == []
        assert started["owner_pid"] == _PID

    def test_with_eleven_consecutive_ports_held_the_system_picks_the_port(
        self, started, runtime_dir, monkeypatch
    ):
        # However many ports other servers hold, the start asks the system for
        # one, so it always serves and both slots carry what it bound.
        monkeypatch.setattr(sidecar, "_confirmed_claude_parent", lambda: _PID)
        held = _hold_consecutive_ports(11)
        held_ports = {sock.getsockname()[1] for sock in held}
        bound = _record_sidecar_binds(monkeypatch)
        try:
            thread, port, port_file, session_slot = sidecar.start_mcp_http_thread(
                object()
            )
            thread.join(timeout=10)
        finally:
            for sock in held:
                sock.close()

        assert bound == [("127.0.0.1", 0)]
        assert port == started["port"]
        assert port != 0
        assert port not in held_ports
        assert open(port_file).read() == str(port)
        assert open(session_slot).read() == str(port)

    def test_no_peer_can_bind_the_port_before_the_sidecar_serves(
        self, started, monkeypatch
    ):
        monkeypatch.setattr(sidecar, "_confirmed_claude_parent", lambda: None)

        thread, *_ = sidecar.start_mcp_http_thread(object())
        thread.join(timeout=10)

        assert started["peer_bind"] == errno.EADDRINUSE

    def test_the_started_lines_name_the_bound_port(self, started, monkeypatch, caplog):
        monkeypatch.setattr(sidecar, "_confirmed_claude_parent", lambda: None)
        caplog.set_level(logging.INFO, logger=_SIDECAR_LOGGER)

        thread, port, *_ = sidecar.start_mcp_http_thread(object())
        thread.join(timeout=10)

        [line] = [m for m in _started_lines(caplog) if "sidecar started on" in m]
        assert line.startswith(f"MCP HTTP sidecar started on 127.0.0.1:{port} ")

    def test_a_host_with_no_owner_writes_the_workspace_slot_only(
        self, started, runtime_dir, monkeypatch
    ):
        monkeypatch.setattr(sidecar, "_confirmed_claude_parent", lambda: None)

        thread, _port, port_file, session_slot = sidecar.start_mcp_http_thread(object())
        thread.join(timeout=10)

        assert session_slot is None
        assert sorted(os.listdir(runtime_dir)) == [os.path.basename(port_file)]
        assert started["owner_pid"] is None

    @pytest.mark.parametrize("owner", [_PID, None], ids=["owner", "no-owner"])
    def test_every_start_reaps_and_spares_its_own_slot(
        self, started, runtime_dir, monkeypatch, owner
    ):
        monkeypatch.setattr(sidecar, "_confirmed_claude_parent", lambda: owner)

        thread, _port, _port_file, session_slot = sidecar.start_mcp_http_thread(
            object()
        )
        thread.join(timeout=10)

        assert started["reaped"].wait(timeout=10)
        assert started["reap"] == (_ROOT, session_slot)


class TestTheSlotsAreNamedByTheResolvedRoot:
    """A root spelled through a symlink names the slots the delegator polls.

    The delegator's monitor hashes the root workspace detection gives it, which
    is the real path. Until the sidecar resolved its own root, one handed over
    through a symlink (``/tmp`` on macOS) or with a trailing slash named both
    slots with a hash no delegator polls, so every delegable call stayed local.
    """

    @pytest.fixture
    def link(self, tmp_path):
        """A workspace directory and a symlink to it."""
        real = tmp_path / "workspace" / "real"
        real.mkdir(parents=True)
        link = tmp_path / "workspace" / "link"
        link.symlink_to(real, target_is_directory=True)
        return link

    @staticmethod
    def _polled_hash(spelling: str) -> str:
        """The hash the delegator polls for a root given as *spelling*."""
        from ivy_lsp.core.workspace.detection import detect_ivy_workspace

        detected = detect_ivy_workspace(start_dir=spelling, explicit_workspace=spelling)
        return workspace_hash(detected.workspace_root)

    def _start(self, monkeypatch, root: str) -> tuple[dict, str, str]:
        """Start with *root* from the Language Server; the slots and what was reaped."""
        seen: dict = {}

        async def _fake_serve(
            mcp_app, sock, workspace_root, ctx=None, start=None, owner_pid=None
        ):
            start.serving()

        _fake_start(monkeypatch, _fake_serve, seen, root=root)
        monkeypatch.setattr(sidecar, "_confirmed_claude_parent", lambda: _PID)
        thread, _port, port_file, session_slot = sidecar.start_mcp_http_thread(object())
        thread.join(timeout=10)
        assert seen["reaped"].wait(timeout=10)
        return seen, port_file, session_slot

    @pytest.mark.parametrize("suffix", ["", "/"], ids=["link", "link-slash"])
    @pytest.mark.usefixtures("runtime_dir")
    def test_a_root_from_the_environment_names_the_polled_slots(
        self, link, monkeypatch, suffix
    ):
        """Red before the fix: the slots carried the hash of the spelling itself."""
        spelling = str(link) + suffix
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", spelling)

        seen, port_file, session_slot = self._start(monkeypatch, root="")

        polled = self._polled_hash(spelling)
        assert session_slot == sidecar_client.session_slot_path(polled, _PID)
        assert port_file == sidecar_client.port_file_path(polled)
        assert seen["reap"] == (os.path.realpath(link), session_slot)

    @pytest.mark.usefixtures("runtime_dir")
    def test_a_root_from_the_language_server_names_the_polled_slots(
        self, link, monkeypatch
    ):
        """Red before the fix: a root given through a symlink was hashed as given."""
        _seen, port_file, session_slot = self._start(monkeypatch, root=str(link))

        polled = self._polled_hash(str(link))
        assert session_slot == sidecar_client.session_slot_path(polled, _PID)
        assert port_file == sidecar_client.port_file_path(polled)

    @pytest.mark.usefixtures("runtime_dir")
    def test_the_fallback_line_names_both_spellings(self, link, monkeypatch, caplog):
        """Red before the fix: the line named the spelling only."""
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(link))
        caplog.set_level(logging.INFO, logger=_SIDECAR_LOGGER)

        self._start(monkeypatch, root="")

        [line] = [
            r.getMessage()
            for r in caplog.records
            if r.getMessage().startswith("Sidecar using workspace root from env")
        ]
        assert str(link) in line
        assert os.path.realpath(link) in line


async def _returns(sock):
    """The serve logs its error and returns, as when uvicorn is missing."""


async def _crashes(sock):
    """A crash before serving, as a FastMCP without a Streamable HTTP app."""
    raise AttributeError("streamable_http_app")


async def _exits(sock):
    """A lost bind, as uvicorn reports one: ``sys.exit(1)``."""
    raise SystemExit(1)


class TestAStartThatDoesNotServeWritesNoSlot:
    """A sidecar that never serves leaves no slot naming its port."""

    @pytest.mark.parametrize(
        "end", [_returns, _crashes, _exits], ids=["returns", "crashes", "exits"]
    )
    def test_a_sidecar_that_ends_before_serving(
        self, runtime_dir, monkeypatch, caplog, end
    ):
        seen: dict = {}

        async def _fake_serve(
            mcp_app, sock, workspace_root, ctx=None, start=None, owner_pid=None
        ):
            seen["port"] = sock.getsockname()[1]
            await end(sock)

        _fake_start(monkeypatch, _fake_serve, seen)
        monkeypatch.setattr(sidecar, "_confirmed_claude_parent", lambda: _PID)
        caplog.set_level(logging.INFO, logger=_SIDECAR_LOGGER)

        with pytest.raises(
            sidecar.SidecarNotServingError, match="ended before serving"
        ):
            sidecar.start_mcp_http_thread(object())

        assert os.listdir(runtime_dir) == []
        assert _started_lines(caplog) == []
        assert not any("MCP-HTTP-READY" in r.getMessage() for r in caplog.records)
        assert not seen["reaped"].is_set()
        assert _bind_errno(seen["port"]) is None

    def test_a_sidecar_not_serving_in_time_is_told_to_exit(
        self, runtime_dir, monkeypatch
    ):
        seen: dict = {"told": threading.Event()}

        async def _fake_serve(
            mcp_app, sock, workspace_root, ctx=None, start=None, owner_pid=None
        ):
            # Serves only after the start gave up on it.
            while not seen.get("gave_up"):
                await asyncio.sleep(0.01)
            seen["stays"] = start.serving()
            seen["told"].set()

        _fake_start(monkeypatch, _fake_serve, seen)
        monkeypatch.setattr(sidecar, "_confirmed_claude_parent", lambda: _PID)
        with pytest.raises(sidecar.SidecarNotServingError, match="not serving within"):
            sidecar.start_mcp_http_thread(object(), ready_timeout_s=0.2)
        seen["gave_up"] = True

        assert seen["told"].wait(timeout=10)
        assert seen["stays"] is False
        assert os.listdir(runtime_dir) == []
        assert not seen["reaped"].is_set()


class TestARealStart:
    """uvicorn itself, on the socket the start bound."""

    @pytest.fixture
    def real_app(self, monkeypatch):
        """A real FastMCP app behind the start; nothing else faked but the reaper."""
        from mcp.server.fastmcp import FastMCP

        import ivy_lsp.mcp.context as context_mod
        import ivy_lsp.mcp.server as server_mod

        monkeypatch.setattr(
            context_mod.ToolContext,
            "from_lsp_server",
            staticmethod(lambda _server: types.SimpleNamespace(root=_ROOT)),
        )
        monkeypatch.setattr(
            server_mod, "create_mcp_app", lambda _ctx: FastMCP("real-start")
        )
        monkeypatch.setattr(sidecar, "_reap_session_slots", lambda _root, _keep: None)
        monkeypatch.setattr(sidecar, "_confirmed_claude_parent", lambda: _PID)

    @pytest.mark.usefixtures("real_app")
    def test_a_uvicorn_that_exits_at_startup_says_nothing_ready(
        self, runtime_dir, monkeypatch, caplog
    ):
        import uvicorn

        class _ExitsAtStartup(uvicorn.Server):
            async def startup(self, sockets=None):
                # What uvicorn does when its own bind fails.
                raise SystemExit(1)

        monkeypatch.setattr(uvicorn, "Server", _ExitsAtStartup)
        caplog.set_level(logging.INFO, logger=_SIDECAR_LOGGER)

        with pytest.raises(sidecar.SidecarNotServingError):
            sidecar.start_mcp_http_thread(object())

        messages = [r.getMessage() for r in caplog.records]
        assert not any("MCP-HTTP-READY" in m or "HTTP ready" in m for m in messages)
        assert _started_lines(caplog) == []
        assert os.listdir(runtime_dir) == []

    @pytest.mark.usefixtures("real_app")
    def test_it_serves_health_on_the_port_its_slots_name(
        self, runtime_dir, monkeypatch, caplog
    ):
        import uvicorn

        servers = []
        peer_binds = []

        class _Recorded(uvicorn.Server):
            def __init__(self, config):
                super().__init__(config)
                servers.append(self)

            async def startup(self, sockets=None):
                # A peer tries the port where uvicorn would have bound it.
                peer_binds.append(_bind_errno(self.config.port))
                await super().startup(sockets)

        monkeypatch.setattr(uvicorn, "Server", _Recorded)
        caplog.set_level(logging.INFO, logger=_SIDECAR_LOGGER)

        thread, port, port_file, session_slot = sidecar.start_mcp_http_thread(object())
        try:
            url = f"http://127.0.0.1:{port}/health"
            with urllib.request.urlopen(url, timeout=10) as response:
                status, body = response.status, json.loads(response.read())
        finally:
            servers[0].should_exit = True
            thread.join(timeout=10)

        assert not thread.is_alive()
        assert peer_binds == [errno.EADDRINUSE]
        assert open(port_file).read() == str(port)
        assert open(session_slot).read() == str(port)
        assert (status, body["status"], body["claude_code_pid"]) == (200, "ok", _PID)
        messages = [r.getMessage() for r in caplog.records]
        ready = messages.index(
            f"[MCP-HTTP-READY] Serving on http://127.0.0.1:{port}/mcp"
        )
        [started] = [i for i, m in enumerate(messages) if "sidecar started on" in m]
        assert ready < started
