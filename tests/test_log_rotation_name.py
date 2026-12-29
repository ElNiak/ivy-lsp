"""The engine names its own log as the launcher would.

``start-ivy-server.sh`` names the main log ``ivy-<mode>-<ts>-<pid>.log`` and
hands it over as ``IVY_LSP_LOG_FILE``. A spawn with no environment, as Serena's
``IvyLanguageServer`` makes, names no file, and the engine then uses the launcher's
name in the session's directory, so every session directory reads the same way.

Each test runs the real ``ivy_lsp.__main__.main()`` in a child and looks at the files
it left.
"""

from __future__ import annotations

import os
import re

import pytest

from tests.helpers.entry_point import ivy_lsp_root, read_or_unreadable, run_lsp_child

pytestmark = pytest.mark.unit

_SESSION = "session-name"
_START_LINE = "Rotating log configured"
_LAST_RESORT = "/tmp/ivy-lsp.log"

# Python runs it before the child's own code. It opens the last resort's file under
# the test's folder instead, so that the test neither reads nor leaves one in /tmp.
_REDIRECT = f"""
import logging.handlers
import os

_open = logging.handlers.RotatingFileHandler.__init__


def _redirected(self, filename, *args, **kwargs):
    if filename == {_LAST_RESORT!r}:
        filename = os.environ["TEST_LAST_RESORT"]
    _open(self, filename, *args, **kwargs)


logging.handlers.RotatingFileHandler.__init__ = _redirected
"""


def _session_logs(tmp_path) -> list[str]:
    """The names of the log files in the child's session directory."""
    session_dir = tmp_path / "child" / "obs" / "sessions" / _SESSION
    return sorted(p.name for p in session_dir.glob("*.log"))


@pytest.mark.parametrize("delegator, mode", [(True, "mcp"), (False, "lsp")])
def test_the_fallback_name_matches_the_launcher(tmp_path, delegator, mode):
    returncode, files, pid = run_lsp_child(
        tmp_path,
        hold="return",
        delegator=delegator,
        env={"IVY_LSP_LOG_FILE": None, "IVY_SESSION_ID": _SESSION},
    )

    assert returncode == 0, read_or_unreadable(files["stderr"])
    (name,) = _session_logs(tmp_path)
    assert re.fullmatch(rf"ivy-{mode}-\d{{4}}-\d{{2}}-\d{{2}}T\d{{6}}-{pid}\.log", name)


def test_an_explicit_log_file_still_wins(tmp_path):
    _returncode, files, _pid = run_lsp_child(
        tmp_path, hold="return", env={"IVY_SESSION_ID": _SESSION}
    )

    assert _START_LINE in files["log"].read_text()
    assert _session_logs(tmp_path) == []


def test_an_unresolved_session_logs_to_the_tempdir_and_names_no_session_dir(tmp_path):
    """A process that cannot say whose it is names no session directory at all."""
    temp = tmp_path / "temp"
    temp.mkdir()
    returncode, files, pid = run_lsp_child(
        tmp_path,
        hold="return",
        env={
            "IVY_LSP_LOG_FILE": None,
            "IVY_WORKSPACE_ROOT": None,
            "IVY_SESSION_ID": None,
            "CLAUDE_SESSION_ID": None,
            "CLAUDE_CODE_SESSION_ID": None,
            # No record of Claude Code's names this child's parent there.
            "CLAUDE_CONFIG_DIR": str(tmp_path / "no-claude"),
            "TMPDIR": str(temp),
        },
    )

    assert returncode == 0, read_or_unreadable(files["stderr"])
    assert _START_LINE in (temp / f"ivy-lsp-{pid}.log").read_text()
    assert not (tmp_path / "child" / "obs").exists()


def test_a_session_folder_that_cannot_be_made_logs_to_the_last_resort(tmp_path):
    """The server starts all the same, and its first lines say where it logs and why."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(_REDIRECT)
    blocked = tmp_path / "a-file"
    blocked.write_text("")
    last_resort = tmp_path / "last-resort.log"

    returncode, files, _pid = run_lsp_child(
        tmp_path,
        hold="return",
        env={
            "IVY_LSP_LOG_FILE": None,
            "IVY_SESSION_ID": _SESSION,
            "IVY_OBSERVABILITY_DIR": str(blocked),
            "PYTHONPATH": os.pathsep.join([str(site), ivy_lsp_root()]),
            "TEST_LAST_RESORT": str(last_resort),
        },
    )

    stderr = read_or_unreadable(files["stderr"])
    assert returncode == 0, stderr
    lines = last_resort.read_text().splitlines()
    (started,) = [line for line in lines if _START_LINE in line]
    assert f'"log_file": "{_LAST_RESORT}"' in started
    assert "Session log path resolution failed (NotADirectoryError" in stderr
    assert f"; trying {_LAST_RESORT}" in stderr
