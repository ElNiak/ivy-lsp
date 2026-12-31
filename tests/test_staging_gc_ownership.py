"""The staging GC must not reclaim a directory a live process is using.

_cleanup_stale_dirs() runs at the top of every prepare() and rmtree'd any
ivy-lsp-stage-* directory older than an hour, judged purely by the
directory's own mtime -- no ownership, PID, or liveness check. startup.py
creates the MCP server's staging directory once and never refreshes it, so a
running server's staging was deleted out from under it after an hour.

Observed live: ivy_status reported staging_dir ivy-lsp-stage-7gqe1o2q while
that directory no longer existed on disk. Include resolution then fails, the
Tier-1 parse raises, and the index builder silently degrades the file to the
lexer tier -- the suspected source of the 39 pinned QUIC entries.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time

import pytest

from ivy_lsp.core.staging.flat import (
    _OWNER_FILENAME,
    _STALE_THRESHOLD_SECS,
    FlatStagingStrategy,
)

pytestmark = pytest.mark.unit


def _make_stage_dir(parent, name: str, *, age_secs: float, owner_pid=None) -> str:
    """Create an ivy-lsp-stage-* dir aged *age_secs*, optionally owner-marked."""
    path = os.path.join(str(parent), f"ivy-lsp-stage-{name}")
    os.makedirs(path, exist_ok=True)
    if owner_pid is not None:
        with open(os.path.join(path, _OWNER_FILENAME), "w") as fh:
            json.dump({"pid": owner_pid, "created": time.time() - age_secs}, fh)
    # Age the directory *after* writing the marker, which touches its mtime.
    old = time.time() - age_secs
    os.utime(path, (old, old))
    return path


def _dead_pid() -> int:
    """A PID that has certainly exited."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


@pytest.fixture
def isolated_tmp(tmp_path, monkeypatch):
    """Point tempfile at tmp_path so the GC never scans the real temp dir."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


class TestStagingGCRespectsOwnership:
    def test_live_owner_dir_survives(self, isolated_tmp):
        """A stale-looking dir owned by a running process must be kept."""
        victim = _make_stage_dir(
            isolated_tmp,
            "live",
            age_secs=_STALE_THRESHOLD_SECS + 60,
            owner_pid=os.getpid(),
        )

        FlatStagingStrategy()._cleanup_stale_dirs()

        assert os.path.isdir(victim), "GC deleted a live server's staging dir"

    def test_dead_owner_dir_is_reclaimed(self, isolated_tmp):
        """A stale dir whose owner has exited is still garbage."""
        path = _make_stage_dir(
            isolated_tmp,
            "dead",
            age_secs=_STALE_THRESHOLD_SECS + 60,
            owner_pid=_dead_pid(),
        )

        FlatStagingStrategy()._cleanup_stale_dirs()

        assert not os.path.exists(path)

    def test_unmarked_stale_dir_is_reclaimed(self, isolated_tmp):
        """Dirs predating the owner marker keep the old mtime behaviour."""
        path = _make_stage_dir(
            isolated_tmp, "legacy", age_secs=_STALE_THRESHOLD_SECS + 60
        )

        FlatStagingStrategy()._cleanup_stale_dirs()

        assert not os.path.exists(path)

    def test_fresh_dir_survives(self, isolated_tmp):
        """Unchanged behaviour: a recent dir is never touched."""
        path = _make_stage_dir(isolated_tmp, "fresh", age_secs=5)

        FlatStagingStrategy()._cleanup_stale_dirs()

        assert os.path.isdir(path)

    def test_own_staging_dir_is_never_reclaimed(self, isolated_tmp):
        """Belt and braces: never delete the dir this instance is using."""
        strategy = FlatStagingStrategy()
        own = _make_stage_dir(isolated_tmp, "own", age_secs=_STALE_THRESHOLD_SECS + 60)
        strategy._staging_dir = own

        strategy._cleanup_stale_dirs()

        assert os.path.isdir(own)


class TestPrepareMarksOwnership:
    def test_prepare_writes_an_owner_marker(self, isolated_tmp):
        (isolated_tmp / "types.ivy").write_text("#lang ivy1.7\ntype t\n")
        strategy = FlatStagingStrategy()

        result = strategy.prepare([str(isolated_tmp / "types.ivy")], str(isolated_tmp))

        marker = os.path.join(result.staging_dir, _OWNER_FILENAME)
        assert os.path.isfile(marker), "staging dir carries no owner marker"
        with open(marker) as fh:
            assert json.load(fh)["pid"] == os.getpid()
