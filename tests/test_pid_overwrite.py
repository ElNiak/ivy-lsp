"""A server writes its own PID over the one its launcher left in ``IVY_PID_FILE``.

The launcher writes the PID of the wrapper it starts, which is gone once the wrapper
has started the server. Each test runs the real ``ivy_lsp.__main__.main()`` in a
child and reads what the file held once the server was up.
"""

import os
import subprocess
import sys

import pytest

from tests.helpers.entry_point import run_lsp_child

pytestmark = pytest.mark.unit

_RECLAIM_PREFIX = "Reclaimed stale PID file"


def _dead_pid() -> int:
    """A PID that has certainly exited (its process is reaped)."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _reclaim_lines(files) -> list[str]:
    """The log's lines on a reclaimed file, each without its date and time."""
    return [
        line.split(" ", 2)[2]
        for line in files["log"].read_text().splitlines()
        if _RECLAIM_PREFIX in line
    ]


def test_pid_overwrite_noop_when_no_env(tmp_path):
    """Without ``IVY_PID_FILE`` the server starts and touches no PID file."""
    returncode, files, _pid = run_lsp_child(
        tmp_path, hold="return", pid_text="99999", env={"IVY_PID_FILE": None}
    )

    assert returncode == 0
    assert files["pid_file"].read_text() == "99999"


def test_pid_overwrite_handles_missing_file(tmp_path):
    """When the PID file does not exist, the server creates it."""
    _returncode, files, pid = run_lsp_child(tmp_path, hold="return", pid_text=None)

    assert files["ready"].read_text() == str(pid)


def test_pid_overwrite_logs_a_reclaimed_stale_pid(tmp_path):
    """The file of a process that is gone is reclaimed, and one INFO line says so."""
    dead = _dead_pid()

    _returncode, files, pid = run_lsp_child(tmp_path, hold="return", pid_text=str(dead))

    assert files["ready"].read_text() == str(pid)
    assert _reclaim_lines(files) == [
        f"ivy_lsp.__main__ INFO: Reclaimed stale PID file {files['pid_file']} "
        f"(PID {dead} was not running)"
    ]


@pytest.mark.parametrize(
    "content",
    [str(os.getpid()), "1", "not-a-pid"],
    ids=["own-pid", "pid-1-not-ours", "unparseable"],
)
def test_pid_overwrite_does_not_log_a_live_or_unreadable_pid(tmp_path, content):
    """A live PID (PermissionError included) or unparseable content: no line."""
    _returncode, files, pid = run_lsp_child(tmp_path, hold="return", pid_text=content)

    assert files["ready"].read_text() == str(pid)
    assert _reclaim_lines(files) == []
