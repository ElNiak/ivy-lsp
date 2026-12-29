"""Only their owner can read a Session folder, the files in it and the logs in /tmp.

A Session folder has mode 0700 and every log and record in it 0600, whichever writer
comes first and after a rotation too. A folder or a log that was open before is closed
when the engine next opens it; a rotated copy from before keeps its mode. A folder
above the Session folder keeps its mode. A log that cannot be opened stops no server.
"""

from __future__ import annotations

import errno
import logging
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability import (
    get_session_logger,
    get_tracer,
    init_tracer,
    reset_session_logger,
)
from ivy_lsp.infra.observability.handlers import reset_tracer
from ivy_lsp.infra.utils.private_files import PrivateRotatingFileHandler, close_to_owner
from ivy_lsp.mcp.tools import full_output, whole_result
from tests.helpers.entry_point import read_or_unreadable, run_lsp_child
from tests.helpers.kept_wholes import session_files, session_folder
from tests.helpers.mcp_child import ivy_lsp_root
from tests.helpers.mcp_helpers import get_mcp_app

pytestmark = pytest.mark.unit

_SESSION = "private-session"


@pytest.fixture(autouse=True)
def _usual_umask():
    """The mask that leaves a plain new file readable by everyone."""
    before = os.umask(0o022)
    yield
    os.umask(before)


@pytest.fixture
def folder(monkeypatch, tmp_path):
    """This process's Session folder, not made yet."""
    for _root in session_folder(monkeypatch, tmp_path):
        yield session_files(tmp_path)
        reset_tracer()


def _modes(root: Path) -> dict[str, str]:
    """The mode of *root* and of everything under it, by its path from *root*."""
    return {
        str(path.relative_to(root)): oct(stat.S_IMODE(path.lstat().st_mode))
        for path in (root, *root.rglob("*"))
    }


def _log_row(**payload) -> None:
    get_session_logger().log_event(
        channel="core", event_type="x", name="x", status="ok", payload=payload
    )


async def _clear_selection(root: Path) -> None:
    await get_mcp_app(workspace_root=str(root)).call_tool(
        "ivy_workspace", {"action": "clear"}
    )


async def test_each_writer_makes_a_closed_folder_and_a_closed_file(
    folder, tmp_path, monkeypatch
):
    async def _event():
        _log_row()
        # No event row of a later writer closes what that writer left open.
        monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "0")
        reset_config()
        reset_session_logger()

    async def _trace():
        init_tracer()

    async def _selection():
        await _clear_selection(tmp_path)

    async def _output():
        full_output.write_once(folder, b"the checker's output")

    async def _whole():
        whole_result.keep(
            "ivy_search", {"n": 1}, folder=folder, max_file_bytes=999, total_bytes=999
        )

    writers = {
        "events.jsonl": _event,
        "debug-trace.log": _trace,
        "workspace.json": _selection,
        "verify-output-": _output,
        "ivy_search-result-": _whole,
    }
    for name, write in writers.items():
        await write()
        modes = _modes(folder)
        assert modes.pop(".") == "0o700", name
        assert any(path.startswith(name) for path in modes), (name, modes)
        assert set(modes.values()) == {"0o600"}, (name, modes)
        for path in folder.iterdir():
            path.unlink()
        folder.rmdir()


def test_the_folders_above_the_session_folder_keep_their_mode(folder, tmp_path):
    (tmp_path / "obs").mkdir()
    (tmp_path / "obs" / "of-someone-else").mkdir()
    _log_row()
    assert stat.S_IMODE((tmp_path / "obs").stat().st_mode) == 0o755
    assert stat.S_IMODE((tmp_path / "obs" / "sessions").stat().st_mode) == 0o755
    assert (tmp_path / "obs" / "of-someone-else").stat().st_mode & 0o055 == 0o055


def test_a_rotated_log_and_the_new_one_are_closed(folder):
    megabytes = "x" * (3 * 1024 * 1024)
    tracer = init_tracer()
    for _ in range(3):
        _log_row(text=megabytes)
        tracer.trace_mcp_call("t", {"text": megabytes}, None, 1.0)
    modes = _modes(folder)
    assert {"events.jsonl.1", "debug-trace.log.1"} <= set(modes)
    assert modes.pop(".") == "0o700"
    assert set(modes.values()) == {"0o600"}, modes


def test_an_open_folder_and_its_logs_are_closed_at_the_next_write(folder):
    folder.mkdir(parents=True)
    for name in ("events.jsonl", "debug-trace.log"):
        (folder / name).write_text("{}\n")
    assert set(_modes(folder).values()) == {"0o755", "0o644"}
    _log_row()
    init_tracer()
    assert _modes(folder) == {
        ".": "0o700",
        "events.jsonl": "0o600",
        "debug-trace.log": "0o600",
    }


def test_a_refused_mode_stops_no_write_and_is_told_once(folder):
    """In a process of its own: the refusal is told once in each process."""
    folder.mkdir(parents=True)
    program = """
import os
def refuse(*_args, **_kwargs):
    raise PermissionError(1, "no modes here")
os.chmod = refuse
from ivy_lsp.infra.observability import get_session_logger, init_tracer
for name in ("one", "two"):
    get_session_logger().log_event(
        channel="core", event_type="x", name=name, status="ok"
    )
init_tracer()
"""
    ran = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "PYTHONPATH": ivy_lsp_root(), "IVY_SESSION_ID": folder.name},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ran.returncode == 0, ran.stderr
    assert (folder / "events.jsonl").read_text().count("\n") == 2
    assert "TRACE STARTED" in (folder / "debug-trace.log").read_text()
    assert ran.stderr.count("no modes here") == 1
    assert len(ran.stderr.splitlines()) == 1


def test_a_device_keeps_its_mode(monkeypatch):
    """A log path may name /dev/null, and root could close it to everyone else."""
    changed = []
    monkeypatch.setattr(os, "chmod", lambda path, mode: changed.append(path))
    PrivateRotatingFileHandler("/dev/null").close()
    close_to_owner("/dev/null")
    assert changed == []


# --- The server's own log ---------------------------------------------------------


def test_the_servers_log_and_its_folder_are_closed(tmp_path):
    returncode, files, _pid = run_lsp_child(
        tmp_path,
        hold="return",
        env={
            "IVY_LSP_LOG_FILE": None,
            "IVY_SESSION_ID": _SESSION,
            # The log alone: no event row makes or closes the folder.
            "IVY_OBSERVABILITY_ENABLED": "0",
        },
    )
    assert returncode == 0, read_or_unreadable(files["stderr"])
    modes = _modes(tmp_path / "child" / "obs" / "sessions" / _SESSION)
    assert modes.pop(".") == "0o700"
    assert any(name.endswith(".log") for name in modes), modes
    assert set(modes.values()) == {"0o600"}, modes


def test_a_server_whose_logs_cannot_be_opened_goes_on_with_stderr(tmp_path):
    absent = tmp_path / "absent"
    returncode, files, _pid = run_lsp_child(
        tmp_path,
        hold="return",
        env={
            "IVY_LSP_LOG_FILE": str(absent / "ivy-lsp.log"),
            "IVY_LSP_DEBUG_LOG": "1",
            "IVY_LSP_DEBUG_LOG_PATH": str(absent / "debug-trace.log"),
        },
    )
    told = read_or_unreadable(files["stderr"])
    assert returncode == 0, told
    assert told.count(f"{absent}/ivy-lsp.log cannot be opened") == 1
    assert told.count(f"{absent}/debug-trace.log cannot be opened") == 1
    assert "Rotating log configured" not in told
    # An INFO line: with no file, stderr keeps its level.
    assert "Observability paths ready" in told
    assert not absent.exists()


def test_a_server_without_a_log_is_profiled_in_the_temporary_folder(tmp_path):
    """The log names the profile; the engine's environment holds no profiler."""
    fakes, temporary = tmp_path / "fakes", tmp_path / "temporary"
    fakes.mkdir()
    temporary.mkdir()
    (fakes / "memray.py").write_text(
        "class Tracker:\n"
        "    def __init__(self, path, native_traces):\n"
        "        open(path, 'w').close()\n"
        "    def __enter__(self):\n"
        "        return self\n"
        "    def __exit__(self, *exc_info):\n"
        "        return False\n"
    )
    returncode, files, pid = run_lsp_child(
        tmp_path,
        hold="return",
        env={
            "IVY_LSP_LOG_FILE": str(tmp_path / "absent" / "ivy-lsp.log"),
            "IVY_LSP_PROFILE": "memray",
            "PYTHONPATH": os.pathsep.join((str(fakes), ivy_lsp_root())),
            "TMPDIR": str(temporary),
        },
    )
    assert returncode == 0, read_or_unreadable(files["stderr"])
    (profile,) = temporary.glob("*.memray.bin")
    assert profile.name.endswith(f"-{pid}.memray.bin")


def test_the_last_resort_log_cannot_be_opened(tmp_path):
    """The Session folder cannot be made and /tmp refuses the fixed name."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(
        "import os\n"
        "_open = os.open\n"
        "def _refuse(path, *args, **kwargs):\n"
        "    if str(path) == '/tmp/ivy-lsp.log':\n"
        "        raise PermissionError(13, 'Permission denied', path)\n"
        "    return _open(path, *args, **kwargs)\n"
        "os.open = _refuse\n"
    )
    blocker = tmp_path / "a-file"
    blocker.write_text("")
    returncode, files, _pid = run_lsp_child(
        tmp_path,
        hold="return",
        env={
            "IVY_LSP_LOG_FILE": None,
            "IVY_OBSERVABILITY_DIR": str(blocker),
            "PYTHONPATH": os.pathsep.join((str(site), ivy_lsp_root())),
        },
    )
    told = read_or_unreadable(files["stderr"])
    assert returncode == 0, told
    assert told.count("; trying /tmp/ivy-lsp.log") == 1
    assert told.count("/tmp/ivy-lsp.log cannot be opened") == 1


def test_a_trace_file_in_tmp_that_cannot_be_opened_leaves_tracing_off(
    monkeypatch, caplog, tmp_path
):
    """With no session the file is one fixed path in /tmp, opened with mode 0600."""
    # A tracer that runs does not stay in use.
    init_tracer(log_path=str(tmp_path / "earlier.log"))
    assert get_tracer() is not None
    for name in (
        "IVY_SESSION_ID",
        "CLAUDE_SESSION_ID",
        "CLAUDE_CODE_SESSION_ID",
        "IVY_WORKSPACE_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/nonexistent")
    asked = []
    real_open = os.open

    def _refuse(path, flags, mode=0o777, **kwargs):
        # The temporary folder of the other tests can lie in /tmp too.
        if str(path).startswith("/tmp/ivy-lsp"):
            asked.append((str(path), oct(mode)))
            raise PermissionError(errno.EACCES, "Permission denied", path)
        return real_open(path, flags, mode, **kwargs)

    monkeypatch.setattr(os, "open", _refuse)
    with caplog.at_level(logging.WARNING):
        assert init_tracer(workspace_root="/some/root") is None
    assert get_tracer() is None
    ((path, mode),) = asked
    # The first eight hex digits of the root's SHA-256.
    assert path == "/tmp/ivy-lsp-debug-3325d90f.log"
    assert mode == "0o600"
    (record,) = caplog.records
    assert path in record.getMessage() and "tracing is off" in record.getMessage()


def test_a_refusal_that_cannot_be_told_stops_no_write(folder, monkeypatch):
    """A signal that interrupts a write to stderr makes the next one raise."""

    class _Busy:
        def write(self, _text):
            raise RuntimeError("reentrant call")

    def _refuse(*_args, **_kwargs):
        raise PermissionError(1, "no modes here")

    folder.mkdir(parents=True)
    monkeypatch.setattr(os, "chmod", _refuse)
    monkeypatch.setattr(sys, "stderr", _Busy())
    _log_row()
    assert (folder / "events.jsonl").read_text().count("\n") == 1
