"""Engine Landing ticket 13 (map #9 ticket 03 rulings 4/4a): the ``.build.lock``.

``write_locked_pickle`` used to try the lock once, skip silently at DEBUG, and
open the lock file with ``"w"`` -- which truncates it, so a waiter erased the
holder's pid. It now blocks up to ``BUILD_LOCK_TIMEOUT_S`` (polling), writes the
holder's pid only after it acquires, and on expiry skips with a WARNING naming
the file and the holder's pid.

The holder is a separate process started with ``subprocess``: the sandbox
refuses ``multiprocessing`` and ``ProcessPoolExecutor``. Its environment drops
every ``COV_*`` / ``COVERAGE_*`` variable, or the suite's coverage combine
raises INTERNALERROR. The holder takes a raw ``flock`` and imports nothing from
``ivy_lsp``, so it does not depend on the code under test.
"""

from __future__ import annotations

import gzip
import logging
import os
import pickle
import subprocess
import sys
import threading
import time

import pytest

from ivy_lsp.infra.utils import serialization

pytestmark = pytest.mark.unit

_HOLDER = """
import fcntl, os, sys, time
index_dir, ready, release = sys.argv[1:4]
fd = os.open(os.path.join(index_dir, ".build.lock"), os.O_RDWR | os.O_CREAT, 0o644)
fcntl.flock(fd, fcntl.LOCK_EX)
os.ftruncate(fd, 0)
os.write(fd, str(os.getpid()).encode())
open(ready, "w").close()
deadline = time.time() + 60
while not os.path.exists(release) and time.time() < deadline:
    time.sleep(0.02)
fcntl.flock(fd, fcntl.LOCK_UN)
os.close(fd)
"""

_LOGGER = logging.getLogger("test_build_lock")


def _clean_env() -> dict[str, str]:
    return {
        k: v for k, v in os.environ.items() if not k.startswith(("COV_", "COVERAGE_"))
    }


class _Holder:
    def __init__(self, index_dir) -> None:
        self.ready = index_dir / "holder.ready"
        self.release_flag = index_dir / "holder.release"
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _HOLDER,
                str(index_dir),
                str(self.ready),
                str(self.release_flag),
            ],
            env=_clean_env(),
        )
        deadline = time.time() + 20
        while not self.ready.exists():
            if time.time() > deadline or self.proc.poll() is not None:
                self.stop()
                raise AssertionError("the lock-holder child never took the lock")
            time.sleep(0.02)

    def release(self) -> None:
        self.release_flag.write_text("go")
        self.proc.wait(timeout=20)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.release_flag.write_text("go")
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


@pytest.fixture
def index_dir(tmp_path):
    directory = tmp_path / ".ivy-index"
    directory.mkdir()
    return directory


@pytest.fixture
def holder(index_dir):
    started = _Holder(index_dir)
    yield started
    started.stop()


def _load(path):
    with gzip.open(str(path), "rb") as f:
        return pickle.load(f)  # noqa: S301


def test_the_timeout_is_a_patchable_constant():
    assert getattr(serialization, "BUILD_LOCK_TIMEOUT_S", None) == 30.0


def test_a_writer_blocks_while_the_lock_is_held_then_writes(index_dir, holder):
    target = index_dir / "model.pickle.gz"
    outcome: dict[str, object] = {}

    def _write() -> None:
        outcome["wrote"] = serialization.write_locked_pickle(
            str(index_dir), "model.pickle.gz", {"written": "after release"}, _LOGGER
        )

    writer = threading.Thread(target=_write, name="lock-waiter")
    writer.start()
    try:
        writer.join(timeout=1.0)
        assert writer.is_alive(), "the writer returned while the child held the lock"
        assert not target.exists()

        holder.release()
        writer.join(timeout=20)
        assert not writer.is_alive(), "the writer never woke after the release"
    finally:
        holder.stop()
        writer.join(timeout=20)

    assert outcome["wrote"] is True
    assert _load(target) == {"written": "after release"}


def test_expiry_skips_the_write_and_warns_with_the_file_and_the_holder_pid(
    index_dir, holder, monkeypatch, caplog
):
    monkeypatch.setattr(serialization, "BUILD_LOCK_TIMEOUT_S", 0.5, raising=False)
    target = index_dir / "model.pickle.gz"
    target.write_bytes(b"old contents")

    started = time.monotonic()
    with caplog.at_level(logging.DEBUG, logger=_LOGGER.name):
        wrote = serialization.write_locked_pickle(
            str(index_dir), "model.pickle.gz", {"new": True}, _LOGGER
        )
    elapsed = time.monotonic() - started

    assert wrote is False
    assert target.read_bytes() == b"old contents"
    assert elapsed >= 0.4, "the writer skipped without waiting out the timeout"
    assert elapsed < 15
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "model.pickle.gz" in m and str(holder.proc.pid) in m for m in warnings
    ), warnings


def test_a_waiter_never_erases_the_holders_pid(index_dir, holder, monkeypatch):
    monkeypatch.setattr(serialization, "BUILD_LOCK_TIMEOUT_S", 0.3, raising=False)
    lock_file = index_dir / ".build.lock"
    assert lock_file.read_text() == str(holder.proc.pid)

    serialization.write_locked_pickle(
        str(index_dir), "model.pickle.gz", {"new": True}, _LOGGER
    )

    assert lock_file.read_text() == str(holder.proc.pid)


def test_the_acquiring_writer_records_its_own_pid_while_it_holds_the_lock(
    index_dir, monkeypatch
):
    seen = {}
    real = serialization.write_atomic_stream

    def _spy(path, write_fn, **kwargs):
        seen["pid"] = (index_dir / ".build.lock").read_text()
        return real(path, write_fn, **kwargs)

    monkeypatch.setattr(serialization, "write_atomic_stream", _spy)

    assert serialization.write_locked_pickle(
        str(index_dir), "model.pickle.gz", {"a": 1}, _LOGGER
    )

    assert seen["pid"] == str(os.getpid())


def test_a_released_lock_does_not_name_a_past_holder(index_dir):
    assert serialization.write_locked_pickle(
        str(index_dir), "model.pickle.gz", {"a": 1}, _LOGGER
    )

    assert (index_dir / ".build.lock").read_text() == ""


def test_the_lock_is_released_after_a_failed_write(index_dir, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(
            "ivy_lsp.infra.utils.serialization.os.replace",
            lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full")),
        )
        assert not serialization.write_locked_pickle(
            str(index_dir), "model.pickle.gz", {"a": 1}, _LOGGER
        )

    assert serialization.write_locked_pickle(
        str(index_dir), "model.pickle.gz", {"a": 2}, _LOGGER
    )
    assert _load(index_dir / "model.pickle.gz") == {"a": 2}


def test_a_lock_that_is_a_link_is_not_written_through(index_dir, tmp_path, caplog):
    """A link in the folder can have come with the workspace."""
    own = tmp_path / "of-the-user"
    own.write_text("keep me\n")
    (index_dir / ".build.lock").symlink_to(own)

    assert not serialization.write_locked_pickle(
        str(index_dir), "model.pickle.gz", {"a": 1}, _LOGGER
    )

    assert own.read_text() == "keep me\n"
    assert "Cannot open" in caplog.text
