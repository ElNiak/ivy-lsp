"""The session slot: a per-session port file beside the workspace slot.

Every sidecar host of a workspace overwrites one file, the workspace slot, so
that file names whichever host started last. A host whose parent is a
confirmed Claude Code process also writes a session slot, keyed by that
process's pid, so that the delegator with the same parent finds its own host.

This file covers the host's side: the slot's name, who writes one, and the
reaper that removes the slots dead sessions left behind.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import threading
import types

import pytest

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
    monkeypatch.setattr(sidecar_client, "_runtime_dir", lambda: str(tmp_path))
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
        monkeypatch.setattr(sidecar_client, "_runtime_dir", lambda: str(gone))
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


class TestStartWritesTheSlots:
    """``start_mcp_http_thread``, with the bind and the server faked."""

    @pytest.fixture
    def started(self, runtime_dir, monkeypatch):
        seen: dict = {"reaped": threading.Event()}

        async def _fake_serve(
            mcp_app, port, workspace_root, ctx=None, ready_event=None, owner_pid=None
        ):
            # No slot may exist before the port answers.
            seen["slots_at_bind"] = sorted(os.listdir(runtime_dir))
            seen["owner_pid"] = owner_pid
            ready_event.set()

        def _fake_reap(root, keep):
            seen["reap"] = (root, keep)
            seen["reaped"].set()

        import ivy_lsp.mcp.context as context_mod
        import ivy_lsp.mcp.server as server_mod

        monkeypatch.setattr(
            context_mod.ToolContext,
            "from_lsp_server",
            staticmethod(lambda _server: types.SimpleNamespace(root=_ROOT)),
        )
        monkeypatch.setattr(server_mod, "create_mcp_app", lambda _ctx: object())
        monkeypatch.setattr(sidecar, "_find_available_port", lambda _start: _PORT)
        monkeypatch.setattr(sidecar, "_serve_mcp_http", _fake_serve)
        monkeypatch.setattr(sidecar, "_reap_session_slots", _fake_reap)
        return seen

    def test_a_confirmed_host_writes_both_slots_after_the_bind(
        self, started, runtime_dir, monkeypatch
    ):
        monkeypatch.setattr(sidecar, "_confirmed_claude_parent", lambda: _PID)

        thread, port, port_file, session_slot = sidecar.start_mcp_http_thread(object())
        thread.join(timeout=10)

        assert port == _PORT
        assert port_file == sidecar_client.port_file_path(_HASH)
        assert session_slot == sidecar_client.session_slot_path(_HASH, _PID)
        assert open(port_file).read() == str(_PORT)
        assert open(session_slot).read() == str(_PORT)
        assert started["slots_at_bind"] == []
        assert started["owner_pid"] == _PID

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
