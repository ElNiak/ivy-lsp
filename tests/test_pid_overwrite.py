"""Test that the ivy_lsp process overwrites the PID file with its own PID."""

import logging
import os
import subprocess
import sys

import pytest

_RECLAIM_PREFIX = "Reclaimed stale PID file"


def test_pid_overwrite_writes_current_pid(tmp_path, monkeypatch):
    """When IVY_PID_FILE is set, __main__ should overwrite it with os.getpid()."""
    pid_file = tmp_path / "test.pid"
    pid_file.write_text("99999")  # Simulate stale wrapper PID

    monkeypatch.setenv("IVY_PID_FILE", str(pid_file))

    from ivy_lsp.__main__ import _overwrite_pid_file

    result = _overwrite_pid_file()

    assert pid_file.read_text().strip() == str(os.getpid())
    assert result == str(pid_file)


def test_pid_overwrite_noop_when_no_env(monkeypatch):
    """When IVY_PID_FILE is not set, _overwrite_pid_file should return None."""
    monkeypatch.delenv("IVY_PID_FILE", raising=False)

    from ivy_lsp.__main__ import _overwrite_pid_file

    assert _overwrite_pid_file() is None


def test_pid_overwrite_handles_missing_file(tmp_path, monkeypatch):
    """When the PID file doesn't exist, overwrite should create it."""
    pid_file = tmp_path / "nonexistent.pid"
    monkeypatch.setenv("IVY_PID_FILE", str(pid_file))

    from ivy_lsp.__main__ import _overwrite_pid_file

    result = _overwrite_pid_file()

    assert pid_file.read_text().strip() == str(os.getpid())
    assert result == str(pid_file)


def _dead_pid() -> int:
    """A PID that has certainly exited (its process is reaped)."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _reclaim_records(caplog) -> list:
    return [
        r
        for r in caplog.records
        if r.name == "ivy_lsp.__main__" and r.getMessage().startswith(_RECLAIM_PREFIX)
    ]


def test_pid_overwrite_logs_a_reclaimed_stale_pid(tmp_path, monkeypatch, caplog):
    """Engine-landing ticket 43, ruling 3: a dead PID's file is reclaimed at INFO."""
    pid_file = tmp_path / "stale.pid"
    dead = _dead_pid()
    pid_file.write_text(str(dead))
    monkeypatch.setenv("IVY_PID_FILE", str(pid_file))
    caplog.set_level(logging.INFO, logger="ivy_lsp.__main__")

    from ivy_lsp.__main__ import _overwrite_pid_file

    _overwrite_pid_file()

    records = _reclaim_records(caplog)
    assert [r.levelno for r in records] == [logging.INFO]
    assert records[0].getMessage() == (
        f"Reclaimed stale PID file {pid_file} (PID {dead} was not running)"
    )
    assert pid_file.read_text().strip() == str(os.getpid())


@pytest.mark.parametrize(
    "content",
    [str(os.getpid()), "1", "not-a-pid"],
    ids=["own-pid", "pid-1-not-ours", "unparseable"],
)
def test_pid_overwrite_does_not_log_a_live_or_unreadable_pid(
    tmp_path, monkeypatch, caplog, content
):
    """A live PID (PermissionError included) or unparseable content: no line."""
    pid_file = tmp_path / "live.pid"
    pid_file.write_text(content)
    monkeypatch.setenv("IVY_PID_FILE", str(pid_file))
    caplog.set_level(logging.INFO, logger="ivy_lsp.__main__")

    from ivy_lsp.__main__ import _overwrite_pid_file

    _overwrite_pid_file()

    assert _reclaim_records(caplog) == []
    assert pid_file.read_text().strip() == str(os.getpid())
