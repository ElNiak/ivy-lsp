"""The MCP port file is removed by its owner, by exact path, while it is its own.

Engine-landing ticket 05, under ticket 43's rulings 1 and 4. The sidecar host
(the LSP-mode process) is the only writer of ``/tmp/ivy-mcp-<hash>.port``;
the ``--mcp`` delegator only reads it. So:

- ``start_mcp_http_thread`` returns the exact path it wrote, the server keeps
  it, and every removal -- the signal path, atexit, and ``_stop_mcp_sidecar``
  -- unlinks that path, never one re-derived from a workspace root;
- every removal is guarded: several hosts of one workspace overwrite the same
  file, so ``_remove_port_file(path, port)`` unlinks it only while it still
  names this sidecar's port. It runs inside the signal handler, so it never
  logs, and it reads bytes so a corrupt file cannot raise past ``OSError``;
- the delegator never removes the file.

The real ``_write_port_file`` is never exercised: it hard-codes ``/tmp``.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import types

import pytest
from _silent_handlers import find_silent_broad_handlers

from tests.test_signal_handler import CHILD_PORT, run_lsp_child, spy_calls

pytestmark = pytest.mark.unit

_PORT = 19999
_OTHER_PORT = 19998


class TestRemovePortFile:
    @pytest.mark.parametrize("content", [f"{_PORT}", f"{_PORT}\n"])
    def test_removes_a_file_naming_its_port(self, tmp_path, content):
        from ivy_lsp.mcp.sidecar import _remove_port_file

        path = tmp_path / "ivy-mcp-x.port"
        path.write_text(content)

        assert _remove_port_file(str(path), _PORT) is True
        assert not path.exists()

    def test_leaves_a_file_naming_another_port(self, tmp_path):
        from ivy_lsp.mcp.sidecar import _remove_port_file

        path = tmp_path / "ivy-mcp-x.port"
        path.write_text(str(_OTHER_PORT))

        assert _remove_port_file(str(path), _PORT) is False
        assert path.read_text() == str(_OTHER_PORT)

    def test_missing_file_returns_false(self, tmp_path):
        from ivy_lsp.mcp.sidecar import _remove_port_file

        assert _remove_port_file(str(tmp_path / "absent.port"), _PORT) is False

    def test_non_utf8_bytes_return_false_without_raising(self, tmp_path):
        from ivy_lsp.mcp.sidecar import _remove_port_file

        path = tmp_path / "ivy-mcp-x.port"
        path.write_bytes(b"\xff\xfe\x00\x81garbage")

        assert _remove_port_file(str(path), _PORT) is False
        assert path.exists()

    def test_emits_no_log_records(self, tmp_path, caplog):
        """It runs inside the signal handler, where logging can deadlock."""
        from ivy_lsp.mcp.sidecar import _remove_port_file

        own = tmp_path / "own.port"
        own.write_text(str(_PORT))
        other = tmp_path / "other.port"
        other.write_text(str(_OTHER_PORT))
        garbage = tmp_path / "garbage.port"
        garbage.write_bytes(b"\xff\xfe")
        caplog.set_level(logging.DEBUG)

        for path in (own, other, garbage, tmp_path / "absent.port"):
            _remove_port_file(str(path), _PORT)

        assert caplog.records == []


@pytest.fixture
def fake_sidecar(tmp_path, monkeypatch):
    """Fake ``start_mcp_http_thread``: it writes a tmp_path port file.

    ``IVY_WORKSPACE_ROOT`` names another directory, so a removal that
    re-derived its path from a root would miss this file.
    """
    port_file = tmp_path / "ivy-mcp-fake.port"

    def _fake_start_mcp_http_thread(lsp_server, port=0):
        port_file.write_text(str(_PORT))
        return threading.Thread(target=lambda: None), _PORT, str(port_file), None

    monkeypatch.setattr(
        "ivy_lsp.mcp.sidecar.start_mcp_http_thread", _fake_start_mcp_http_thread
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(elsewhere))
    return port_file


@pytest.fixture
def fake_sidecar_with_owner(tmp_path, monkeypatch):
    """Fake ``start_mcp_http_thread`` for a host with a confirmed owner.

    It writes a port file and a session slot, both in ``tmp_path``, and
    returns both paths, as the real start does when the host's parent is a
    confirmed Claude Code process.
    """
    port_file = tmp_path / "ivy-mcp-fake.port"
    session_slot = tmp_path / "ivy-sidecar-fake-4242.port"

    def _fake_start_mcp_http_thread(lsp_server, port=0):
        port_file.write_text(str(_PORT))
        session_slot.write_text(str(_PORT))
        return (
            threading.Thread(target=lambda: None),
            _PORT,
            str(port_file),
            str(session_slot),
        )

    monkeypatch.setattr(
        "ivy_lsp.mcp.sidecar.start_mcp_http_thread", _fake_start_mcp_http_thread
    )
    return port_file, session_slot


class TestServerKeepsTheExactPath:
    def test_no_port_file_before_the_sidecar_starts(self):
        from ivy_lsp.lsp.server import IvyLanguageServer

        assert IvyLanguageServer().mcp_sidecar_port_file is None

    def test_a_failed_sidecar_start_records_no_port_file(self, monkeypatch):
        from ivy_lsp.lsp.server import IvyLanguageServer

        def _failing_start(lsp_server, port=0):
            raise RuntimeError("No available port found")

        monkeypatch.setattr("ivy_lsp.mcp.sidecar.start_mcp_http_thread", _failing_start)
        server = IvyLanguageServer()

        server.start_mcp_sidecar()

        assert server.mcp_sidecar_port_file is None

    def test_a_sidecar_that_does_not_serve_is_named_once_and_never_started(
        self, monkeypatch, caplog
    ):
        from ivy_lsp.lsp.server import IvyLanguageServer
        from ivy_lsp.mcp.sidecar import SidecarNotServingError

        def _not_serving(lsp_server, port=0):
            raise SidecarNotServingError("the sidecar thread ended before serving")

        monkeypatch.setattr("ivy_lsp.mcp.sidecar.start_mcp_http_thread", _not_serving)
        caplog.set_level(logging.INFO, logger="ivy_lsp.lsp.server")
        server = IvyLanguageServer()

        server.start_mcp_sidecar()

        records = [r for r in caplog.records if r.name == "ivy_lsp.lsp.server"]
        assert [(r.levelno, r.getMessage(), r.exc_info) for r in records] == [
            (
                logging.WARNING,
                "MCP sidecar not started (the sidecar thread ended before serving) "
                "— MCP tools will not be served via HTTP; no port slot written",
                None,
            )
        ]
        assert server.mcp_sidecar_port_file is None
        assert server.mcp_sidecar_session_slot is None

    def test_start_records_the_written_path_and_port(self, fake_sidecar):
        from ivy_lsp.lsp.server import IvyLanguageServer

        server = IvyLanguageServer()

        server.start_mcp_sidecar()

        assert server.mcp_sidecar_port_file == (str(fake_sidecar), _PORT)

    def test_stop_removes_exactly_the_stored_path(self, fake_sidecar, tmp_path):
        from ivy_lsp.lsp.server import IvyLanguageServer

        server = IvyLanguageServer()
        server.start_mcp_sidecar()
        assert server.mcp_sidecar_port_file == (str(fake_sidecar), _PORT)
        # The indexer's root names yet another directory.
        indexer_root = tmp_path / "indexer-root"
        indexer_root.mkdir()
        server._indexer = types.SimpleNamespace(_workspace_root=str(indexer_root))

        server._stop_mcp_sidecar()

        assert not fake_sidecar.exists()
        assert server.mcp_sidecar_port_file is None
        assert server._mcp_sidecar_thread is None
        assert server._mcp_sidecar_port == 0

    def test_stop_leaves_a_file_another_host_overwrote(self, fake_sidecar):
        from ivy_lsp.lsp.server import IvyLanguageServer

        server = IvyLanguageServer()
        server.start_mcp_sidecar()
        assert server.mcp_sidecar_port_file == (str(fake_sidecar), _PORT)
        fake_sidecar.write_text(str(_OTHER_PORT))

        server._stop_mcp_sidecar()

        assert fake_sidecar.read_text() == str(_OTHER_PORT)
        assert server.mcp_sidecar_port_file is None


class TestServerKeepsTheSessionSlot:
    """The session slot is the host's to remove, under the port file's guard."""

    def test_no_session_slot_before_the_sidecar_starts(self):
        from ivy_lsp.lsp.server import IvyLanguageServer

        assert IvyLanguageServer().mcp_sidecar_session_slot is None

    def test_a_failed_sidecar_start_records_no_session_slot(self, monkeypatch):
        from ivy_lsp.lsp.server import IvyLanguageServer

        def _failing_start(lsp_server, port=0):
            raise RuntimeError("No available port found")

        monkeypatch.setattr("ivy_lsp.mcp.sidecar.start_mcp_http_thread", _failing_start)
        server = IvyLanguageServer()

        server.start_mcp_sidecar()

        assert server.mcp_sidecar_session_slot is None

    def test_a_host_with_no_owner_records_no_session_slot(self, fake_sidecar):
        from ivy_lsp.lsp.server import IvyLanguageServer

        server = IvyLanguageServer()

        server.start_mcp_sidecar()

        assert server.mcp_sidecar_port_file == (str(fake_sidecar), _PORT)
        assert server.mcp_sidecar_session_slot is None

    def test_start_records_the_session_slot_and_port(self, fake_sidecar_with_owner):
        from ivy_lsp.lsp.server import IvyLanguageServer

        port_file, session_slot = fake_sidecar_with_owner
        server = IvyLanguageServer()

        server.start_mcp_sidecar()

        assert server.mcp_sidecar_port_file == (str(port_file), _PORT)
        assert server.mcp_sidecar_session_slot == (str(session_slot), _PORT)

    def test_stop_removes_both_files(self, fake_sidecar_with_owner):
        from ivy_lsp.lsp.server import IvyLanguageServer

        port_file, session_slot = fake_sidecar_with_owner
        server = IvyLanguageServer()
        server.start_mcp_sidecar()

        server._stop_mcp_sidecar()

        assert not port_file.exists()
        assert not session_slot.exists()
        assert server.mcp_sidecar_session_slot is None

    def test_stop_leaves_a_session_slot_a_later_host_rewrote(
        self, fake_sidecar_with_owner
    ):
        from ivy_lsp.lsp.server import IvyLanguageServer

        port_file, session_slot = fake_sidecar_with_owner
        server = IvyLanguageServer()
        server.start_mcp_sidecar()
        session_slot.write_text(str(_OTHER_PORT))

        server._stop_mcp_sidecar()

        assert session_slot.read_text() == str(_OTHER_PORT)
        assert not port_file.exists()
        assert server.mcp_sidecar_session_slot is None


class TestOwnershipInAChild:
    """Ruling 1: the host removes its port file; the delegator never does."""

    def test_sidecar_host_leaves_no_port_file_on_normal_exit(self, tmp_path):
        returncode, files, _pid = run_lsp_child(tmp_path, hold="return")

        assert returncode == 0, files["stderr"].read_text(errors="replace")
        assert not files["port_file"].exists()

    @pytest.mark.parametrize(
        "sig", [None, signal.SIGINT], ids=["normal-exit", "SIGINT"]
    )
    def test_sidecar_host_calls_the_remover_with_the_exact_path(self, tmp_path, sig):
        """The spy works: the host calls it, once, with the path it wrote."""
        _returncode, files, _pid = run_lsp_child(
            tmp_path, hold="return" if sig is None else "loop", sig=sig, spy=True
        )

        assert spy_calls(files) == [[str(files["port_file"]), CHILD_PORT]]

    @pytest.mark.parametrize(
        "sig", [None, signal.SIGINT], ids=["normal-exit", "SIGINT"]
    )
    def test_delegator_never_calls_the_remover(self, tmp_path, sig):
        returncode, files, _pid = run_lsp_child(
            tmp_path,
            hold="return" if sig is None else "loop",
            sig=sig,
            delegator=True,
            spy=True,
        )

        # The one handler is registered before the mode split, so a signalled
        # delegator exits through it too (engine-landing ticket 43).
        expected = 0 if sig is None else 128 + signal.SIGINT
        assert returncode == expected, files["stderr"].read_text(errors="replace")
        assert spy_calls(files) == []


class TestSessionSlotOwnershipInAChild:
    """A host with a session slot removes it wherever it removes its port file."""

    def test_sidecar_host_leaves_neither_file_on_normal_exit(self, tmp_path):
        returncode, files, _pid = run_lsp_child(
            tmp_path, hold="return", session_slot=True
        )

        assert returncode == 0, files["stderr"].read_text(errors="replace")
        assert not files["port_file"].exists()
        assert not files["session_slot"].exists()

    @pytest.mark.parametrize(
        "sig", [None, signal.SIGINT], ids=["normal-exit", "SIGINT"]
    )
    def test_sidecar_host_calls_the_remover_once_for_each_file(self, tmp_path, sig):
        _returncode, files, _pid = run_lsp_child(
            tmp_path,
            hold="return" if sig is None else "loop",
            sig=sig,
            spy=True,
            session_slot=True,
        )

        # The exit path runs its removals last-registered first and the
        # signal path first-registered first, so only the set is compared.
        assert sorted(spy_calls(files)) == sorted(
            [
                [str(files["port_file"]), CHILD_PORT],
                [str(files["session_slot"]), CHILD_PORT],
            ]
        )

    @pytest.mark.parametrize(
        "sig", [None, signal.SIGINT], ids=["normal-exit", "SIGINT"]
    )
    def test_delegator_never_calls_the_remover(self, tmp_path, sig):
        _returncode, files, _pid = run_lsp_child(
            tmp_path,
            hold="return" if sig is None else "loop",
            sig=sig,
            delegator=True,
            spy=True,
            session_slot=True,
        )

        assert spy_calls(files) == []


class TestNoSilentBroadHandlers:
    """Ticket 16 ruling 1: no silent broad ``except`` in a file 05 touches."""

    @pytest.mark.parametrize(
        "relpath",
        [("mcp", "sidecar.py"), ("lsp", "server.py")],
        ids=["sidecar.py", "server.py"],
    )
    def test_file_has_no_silent_broad_handlers(self, relpath):
        path = os.path.join(os.path.dirname(__file__), "..", "ivy_lsp", *relpath)
        assert find_silent_broad_handlers(path) == []
