"""Whether a pid is a live Claude Code process: yes, no, or cannot tell.

``read_claude_session_record`` answers ``None`` both when the process is gone
and when ``ps`` gave no answer. A caller that deletes on "no" needs the two
kept apart: a file is removed only on a definite no, never because ``ps`` was
slow or could not run.
"""

from __future__ import annotations

import json
import subprocess

import pytest

from ivy_lsp.infra.observability import session as session_mod
from ivy_lsp.infra.observability.session import (
    CLAUDE_ABSENT,
    CLAUDE_CONFIRMED,
    CLAUDE_UNDETERMINED,
    claude_process_state,
    process_start_utc,
)

pytestmark = pytest.mark.unit

_PID = 4242
_STARTED = "Mon Oct  5 10:12:49 2026"


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    """An empty Claude Code config dir of the test's own."""
    config = tmp_path / "claude-config"
    (config / "sessions").mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config))
    return config / "sessions"


def _write_record(sessions_dir, pid=_PID, **overrides):
    data = {"pid": pid, "sessionId": "a-session-id", "procStart": _STARTED}
    data.update(overrides)
    (sessions_dir / f"{pid}.json").write_text(json.dumps(data))


def _fake_ps(monkeypatch, *, returncode=0, stdout="", stderr="", raises=None):
    """Replace ``ps``; returns the list of commands it was asked to run."""
    calls = []

    def _run(cmd, **_kwargs):
        calls.append(cmd)
        if raises is not None:
            raise raises
        return subprocess.CompletedProcess(
            cmd, returncode, stdout=stdout, stderr=stderr
        )

    monkeypatch.setattr(session_mod.subprocess, "run", _run)
    return calls


class TestConfirmed:
    def test_a_record_whose_start_is_the_live_start(self, sessions_dir, monkeypatch):
        _write_record(sessions_dir)
        _fake_ps(monkeypatch, stdout=f"{_STARTED}\n")

        assert claude_process_state(_PID) == CLAUDE_CONFIRMED

    def test_the_start_is_compared_whitespace_normalised(
        self, sessions_dir, monkeypatch
    ):
        _write_record(sessions_dir, procStart="Mon Oct 5 10:12:49 2026")
        _fake_ps(monkeypatch, stdout=f"  {_STARTED}  \n")

        assert claude_process_state(_PID) == CLAUDE_CONFIRMED


class TestAbsent:
    def test_no_record_and_ps_is_not_asked(self, sessions_dir, monkeypatch):
        calls = _fake_ps(monkeypatch, stdout=f"{_STARTED}\n")

        assert claude_process_state(_PID) == CLAUDE_ABSENT
        assert calls == []

    def test_a_record_that_names_another_pid(self, sessions_dir, monkeypatch):
        _write_record(sessions_dir, pid=_PID)
        (sessions_dir / f"{_PID}.json").rename(sessions_dir / "7.json")
        _fake_ps(monkeypatch, stdout=f"{_STARTED}\n")

        assert claude_process_state(7) == CLAUDE_ABSENT

    @pytest.mark.parametrize(
        "overrides",
        [{"sessionId": ""}, {"sessionId": "unknown"}, {"procStart": ""}],
        ids=["no-session-id", "unknown-session-id", "no-start"],
    )
    def test_a_record_that_cannot_name_a_process(
        self, sessions_dir, monkeypatch, overrides
    ):
        _write_record(sessions_dir, **overrides)
        _fake_ps(monkeypatch, stdout=f"{_STARTED}\n")

        assert claude_process_state(_PID) == CLAUDE_ABSENT

    def test_a_record_that_is_not_json(self, sessions_dir, monkeypatch):
        (sessions_dir / f"{_PID}.json").write_text("{not json")
        _fake_ps(monkeypatch, stdout=f"{_STARTED}\n")

        assert claude_process_state(_PID) == CLAUDE_ABSENT

    def test_ps_reports_no_such_process(self, sessions_dir, monkeypatch):
        _write_record(sessions_dir)
        _fake_ps(monkeypatch, returncode=1)

        assert claude_process_state(_PID) == CLAUDE_ABSENT

    def test_the_pid_was_reused_by_a_later_process(self, sessions_dir, monkeypatch):
        _write_record(sessions_dir)
        _fake_ps(monkeypatch, stdout="Tue Oct  6 08:00:00 2026\n")

        assert claude_process_state(_PID) == CLAUDE_ABSENT


class TestUndetermined:
    @pytest.mark.parametrize(
        "error",
        [
            subprocess.TimeoutExpired(cmd="ps", timeout=2),
            PermissionError("operation not permitted: ps"),
            FileNotFoundError("ps"),
        ],
        ids=["timeout", "refused", "no-ps"],
    )
    def test_ps_gave_no_answer(self, sessions_dir, monkeypatch, error):
        _write_record(sessions_dir)
        _fake_ps(monkeypatch, raises=error)

        assert claude_process_state(_PID) == CLAUDE_UNDETERMINED

    def test_ps_failed_and_said_why(self, sessions_dir, monkeypatch):
        _write_record(sessions_dir)
        _fake_ps(monkeypatch, returncode=1, stderr="ps: operation not permitted\n")

        assert claude_process_state(_PID) == CLAUDE_UNDETERMINED

    def test_ps_succeeded_and_printed_nothing(self, sessions_dir, monkeypatch):
        _write_record(sessions_dir)
        _fake_ps(monkeypatch, returncode=0, stdout="\n")

        assert claude_process_state(_PID) == CLAUDE_UNDETERMINED

    def test_the_record_cannot_be_read(self, sessions_dir, monkeypatch):
        # A directory where the record should be: an OSError that is not
        # "no such file".
        (sessions_dir / f"{_PID}.json").mkdir()
        calls = _fake_ps(monkeypatch, stdout=f"{_STARTED}\n")

        assert claude_process_state(_PID) == CLAUDE_UNDETERMINED
        assert calls == []


class TestProcessStartKeepsItsAnswers:
    """``process_start_utc`` still answers ``None`` for "gone" and "no answer"."""

    def test_the_start_text_whitespace_normalised(self, monkeypatch):
        _fake_ps(monkeypatch, stdout=f"  {_STARTED}\n")

        assert process_start_utc(_PID) == "Mon Oct 5 10:12:49 2026"

    @pytest.mark.parametrize(
        "ps",
        [
            {"returncode": 1},
            {"returncode": 1, "stderr": "ps: operation not permitted\n"},
            {"returncode": 0, "stdout": "\n"},
            {"raises": subprocess.TimeoutExpired(cmd="ps", timeout=2)},
            {"raises": PermissionError("operation not permitted: ps")},
        ],
        ids=["gone", "failed", "empty", "timeout", "refused"],
    )
    def test_none_otherwise(self, monkeypatch, ps):
        _fake_ps(monkeypatch, **ps)

        assert process_start_utc(_PID) is None
