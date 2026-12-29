"""``compile_sync`` waits for delivery; its safety net counts from the start.

The queue's own clocks (the stall clock, the compile budget) bound a
submission's wait, so ``compile_sync`` returns whatever the submission
delivers. Its own bound, ``timeout`` plus ``_OCCUPANT_GRACE_S``, runs only
from the moment the compile starts. Four deliveries never start a compile: a
cache hit, a stall (``queue_timeout``), a supersession while queued and a
withdrawal behind a newer submission. The subprocess is faked with the
compile-queue tests' harness.
"""

from __future__ import annotations

import logging
import threading
import time

import pytest

from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.progress import progress
from tests.helpers.compile_queue import (
    WAIT,
    ChildConn,
    ParentConn,
    ResultCollector,
    as_stored,
    compile_queue,
    hold_in_start,
    on_disk,
    wait_started,
)

pytestmark = pytest.mark.unit

GRACE = 0.05  # seconds: _OCCUPANT_GRACE_S in these tests


class _SyncCall:
    """Run one ``compile_sync`` on its own thread and time it."""

    def __init__(self, mgr, source: str, filepath: str) -> None:
        self.result = None
        self.submitted = time.monotonic()
        self.returned = None
        self._thread = threading.Thread(
            target=self._run, args=(mgr, source, filepath), daemon=True
        )
        self._thread.start()

    def _run(self, mgr, source: str, filepath: str) -> None:
        self.result = mgr.compile_sync(source, filepath)
        self.returned = time.monotonic()

    def join(self, timeout: float = WAIT):
        self._thread.join(timeout)
        assert not self._thread.is_alive(), "compile_sync never returned"
        return self.result


@pytest.fixture(autouse=True)
def _empty_registry():
    """No job of an earlier test's submission of the same path is read here."""
    progress.clear()
    yield
    progress.clear()


def _wait_queued(filepath: str) -> None:
    """Wait until *filepath*'s ``compile:<file>`` job reads queued."""
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        view = progress.get(f"compile:{filepath}")
        if view is not None and view["phase"] == "queued":
            return
        time.sleep(0.01)
    raise AssertionError(f"{filepath} was never queued")


def test_a_cache_hit_returns_at_once():
    with compile_queue(timeout=5.0) as (mgr, h):
        h.plan("/w/a.ivy", finish_after=0.0)
        first = _SyncCall(mgr, "type t\n", "/w/a.ivy").join()
        assert first.success is True

        again_call = _SyncCall(mgr, "type t\n", "/w/a.ivy")
        again = again_call.join(timeout=1.0)  # a hang fails here, not the run

        assert again_call.returned - again_call.submitted < 0.5
        assert as_stored(again) == as_stored(first)
        assert len(h.procs_for("/w/a.ivy")) == 1  # no second compile


def test_a_superseded_running_compile_is_delivered():
    with compile_queue(timeout=5.0, queue_timeout=5.0) as (mgr, h):
        got = ResultCollector()
        call = _SyncCall(mgr, "type a\n", "/w/a.ivy")  # its child never answers
        wait_started(h, "/w/a.ivy")
        h.plan("/w/a.ivy", finish_after=0.0)
        mgr.compile_async("type a2\n", "/w/a.ivy", got.callback("a2"))

        ir = call.join()

        assert ir.marker == "superseded"
        assert ir.errors == ("Compilation superseded by a newer submission",)
        assert got.one("a2").success is True


class _BrokenSemaphore:
    """A compile semaphore whose acquire raises."""

    def acquire(self, timeout=None):
        raise RuntimeError("semaphore broke")

    def release(self):
        pass


def test_a_waiter_that_raises_delivers_a_crash(caplog, monkeypatch):
    caplog.set_level(logging.WARNING, logger="ivy_lsp.core.compilation")
    closed = []
    monkeypatch.setattr(ParentConn, "close", lambda self: closed.append("parent"))
    monkeypatch.setattr(ChildConn, "close", lambda self: closed.append("child"))
    with compile_queue(timeout=5.0) as (mgr, h):
        mgr._semaphore = _BrokenSemaphore()

        ir = _SyncCall(mgr, "type t\n", "/w/a.ivy").join()

        assert ir.success is False
        assert ir.cause == "crashed"
        assert "semaphore broke" in ir.errors[0]
        job = progress.get("compile:/w/a.ivy")
        assert (job["phase"], job["detail"]) == ("failed", "crashed")  # not queued
        assert sorted(closed) == ["child", "parent"]  # no pipe end leaked
    (warning,) = [r for r in caplog.records if "semaphore broke" in r.getMessage()]
    assert warning.levelno == logging.WARNING
    assert warning.exc_info is not None


# -- a manager with no cache stores nothing ----------------------------------


def test_a_zero_ttl_manager_stores_no_result(tmp_path):
    a = on_disk(tmp_path, "a.ivy", "type t\n")
    with compile_queue(timeout=5.0, cache_ttl=0.0) as (mgr, h):
        h.plan(a, finish_after=0.0)
        assert _SyncCall(mgr, "type t\n", a).join().success is True

        assert mgr.get_stats()["cachedFiles"] == 0
        assert mgr.get_cached(a) is None
        h.plan(a, finish_after=0.0)
        assert _SyncCall(mgr, "type t\n", a).join().success is True
        assert len(h.procs_for(a)) == 2  # compiled again


def test_a_positive_ttl_manager_still_caches(tmp_path):
    a = on_disk(tmp_path, "a.ivy", "type t\n")
    with compile_queue(timeout=5.0, cache_ttl=600.0) as (mgr, h):
        h.plan(a, finish_after=0.0)
        first = _SyncCall(mgr, "type t\n", a).join()

        assert mgr.get_stats()["cachedFiles"] == 1
        assert mgr.get_cached(a) == as_stored(first)


def test_a_long_queue_wait_still_returns_the_real_result(monkeypatch):
    """Queued behind a live occupant past ``timeout + grace``, never cut short."""
    monkeypatch.setattr(cm, "_OCCUPANT_GRACE_S", GRACE)
    timeout = 0.4
    with compile_queue(timeout=timeout, max_concurrent=1, queue_timeout=5.0) as (
        mgr,
        h,
    ):
        got = ResultCollector()
        h.plan("/w/a.ivy", finish_after=0.3)  # inside its budget
        mgr.compile_async("type a\n", "/w/a.ivy", got.callback("a"))
        h.plan("/w/b.ivy", finish_after=0.3)
        call = _SyncCall(mgr, "type b\n", "/w/b.ivy")

        ir = call.join()

        assert call.returned - call.submitted > timeout + GRACE
        assert ir.success is True
        assert ir.errors == ()
        assert got.one("a").success is True


def test_a_stall_returns_queue_timeout(monkeypatch):
    monkeypatch.setattr(cm, "_OCCUPANT_GRACE_S", GRACE)
    with compile_queue(timeout=0.1, max_concurrent=1, queue_timeout=0.2) as (mgr, h):
        got = ResultCollector()
        hold_in_start(mgr, h, got, "/w/a.ivy")  # holds its slot past budget

        ir = _SyncCall(mgr, "type b\n", "/w/b.ivy").join()

        assert ir.success is False
        assert ir.cause == "queue_timeout"
        assert ir.errors != ("Compilation did not complete",)


def test_a_supersession_while_queued_returns_its_marker():
    with compile_queue(timeout=5.0, max_concurrent=1, queue_timeout=5.0) as (mgr, h):
        got = ResultCollector()
        occupant = hold_in_start(mgr, h, got, "/w/a.ivy")
        call = _SyncCall(mgr, "type b\n", "/w/b.ivy")
        _wait_queued("/w/b.ivy")

        h.plan("/w/b.ivy", finish_after=0.0)
        mgr.compile_async("type b2\n", "/w/b.ivy", got.callback("b2"))
        occupant.finish()
        occupant.start_gate.set()

        ir = call.join()

        assert ir.marker == "superseded"
        assert ir.errors == ("Compilation superseded before it started",)


def test_a_started_compile_never_delivered_times_out_from_its_start(monkeypatch):
    """The safety net fires ``timeout + grace`` after the START, not submission."""
    monkeypatch.setattr(cm, "_OCCUPANT_GRACE_S", GRACE)
    timeout = 0.3
    hold = 0.5  # how long the submission waits in the queue before it starts
    with compile_queue(timeout=timeout, max_concurrent=1, queue_timeout=5.0) as (
        mgr,
        h,
    ):
        got = ResultCollector()
        occupant = hold_in_start(mgr, h, got, "/w/a.ivy")
        h.plan("/w/b.ivy", start_gate=threading.Event())  # never opened
        call = _SyncCall(mgr, "type b\n", "/w/b.ivy")
        _wait_queued("/w/b.ivy")

        time.sleep(hold)
        released = time.monotonic()
        occupant.finish()
        occupant.start_gate.set()

        # Long enough for a bound counted from submission to show as one.
        ir = call.join(timeout=15.0)

        assert ir.success is False
        assert ir.errors == ("Compilation did not complete",)
        assert call.returned - call.submitted >= hold + timeout + GRACE - 0.02
        assert call.returned - released < timeout + GRACE + 1.0


def test_the_safety_net_leaves_room_for_a_longer_cancel_grace(monkeypatch):
    """A compile past its budget may take the whole grace to end."""
    monkeypatch.setattr(cm, "_OCCUPANT_GRACE_S", GRACE)
    monkeypatch.setenv("IVY_LSP_CANCEL_GRACE", "5.6")  # 0.6 s above the default
    reset_config()
    with compile_queue(timeout=0.2) as (mgr, h):
        h.plan("/w/a.ivy", start_gate=threading.Event())  # never opened
        call = _SyncCall(mgr, "type a\n", "/w/a.ivy")
        ir = call.join()

    assert ir.errors == ("Compilation did not complete",)
    assert 0.8 <= call.returned - call.submitted < 2.5
