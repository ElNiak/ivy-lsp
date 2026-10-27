"""A compiler manager's shutdown withdraws its compiles (ivy-lsp Performance 23).

Performance 18's R1, R4 and R6: the shutdown marks every compile it holds
``cancelled`` before it kills any, so a running one reads ``cancelled`` and a
queued one never starts; a submission made after it is refused ``cancelled``
and starts no child; a bulk run counts such a result ``stale``; and a second
shutdown does nothing but say who called it.

The compiles run in the manager's real spawn children, on a one-line source.
A shutdown made as soon as a compile reads ``running`` meets a child still
starting its interpreter, which cannot have sent a result yet.
"""

from __future__ import annotations

import logging
import multiprocessing.context
import os
import threading
import time
from contextlib import contextmanager

import pytest
from test_bulk_t3_summary import (
    _assert_rendered,
    _Notifications,
    _pipeline,
    _t3_records,
)
from test_compile_queue_manager import (
    _Collector,
    _join_waiters,
    _on_disk,
    _queue,
    _wait_started,
)

from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.infra.config import reset_config

pytestmark = pytest.mark.unit

WAIT = 60.0  # seconds: the bound on every wait for a real child
SOURCE = "type cid\n"


def _source_file(tmp_path, name="a.ivy"):
    path = tmp_path / name
    path.write_text(SOURCE)
    return str(path)


def _wait_state(mgr, filepath, state):
    """Return once *filepath*'s submission reads *state* in ``submissions()``."""
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        if any(
            r["filepath"] == filepath and r["state"] == state for r in mgr.submissions()
        ):
            return
        time.sleep(0.002)
    raise AssertionError(f"{filepath} never read {state!r}")


def _delivered(got, tag):
    """Return *tag*'s one delivery, waiting up to WAIT for a real child."""
    ((_, ir, _thread),) = got.wait(tag, timeout=WAIT)
    return ir


@contextmanager
def _records():
    """Collect the message of every ``log_phase`` record the manager writes."""
    messages = []
    real = cm.log_phase

    def spy(logger, **record):
        messages.append(record["message"])
        return real(logger, **record)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cm, "log_phase", spy)
        yield messages


@contextmanager
def _counted_starts():
    """Yield the list of every spawn child the manager starts meanwhile."""
    starts = []
    real = multiprocessing.context.SpawnProcess.start

    def start(self):
        starts.append(self)
        return real(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(multiprocessing.context.SpawnProcess, "start", start)
        yield starts


@pytest.fixture
def manager():
    mgr = CompilerManager(staging_dir=None, timeout=WAIT)
    try:
        yield mgr
    finally:
        mgr.shutdown()
        _join_waiters(WAIT)


def test_a_running_compile_is_delivered_cancelled_by_the_shutdown(tmp_path, manager):
    a = _source_file(tmp_path)
    got = _Collector()
    with _records() as messages:
        manager.compile_async(SOURCE, a, got.callback("a"))
        _wait_state(manager, a, "running")
        manager.shutdown()
        ir = _delivered(got, "a")

    assert ir.success is False
    assert ir.marker == "cancelled"
    assert ir.cause is None
    assert ir.errors == ("Compilation cancelled by the compiler manager's shutdown",)
    assert any(m.startswith("Compilation cancelled: staging=") for m in messages)
    assert not any(m.startswith("Compilation completed") for m in messages)


def test_a_queued_compile_is_delivered_cancelled_and_never_starts(tmp_path, manager):
    a, b = _source_file(tmp_path, "a.ivy"), _source_file(tmp_path, "b.ivy")
    got = _Collector()
    with _counted_starts() as starts, _records() as messages:
        manager.compile_async(SOURCE, a, got.callback("a"))
        _wait_state(manager, a, "running")
        manager.compile_async(SOURCE, b, got.callback("b"))
        _wait_state(manager, b, "queued")
        manager.shutdown()
        ir_a, ir_b = _delivered(got, "a"), _delivered(got, "b")

    assert ir_b.success is False
    assert ir_b.marker == "cancelled"
    assert ir_b.cause is None
    assert ir_b.errors == ("Compilation cancelled before it started",)
    # A's child only: B's never started, so no scratch file was written for it.
    assert len(starts) == 1
    assert ir_a.marker == "cancelled"
    assert sum(m.startswith("Compilation cancelled: staging=") for m in messages) == 2
    assert not any(m.startswith("Compilation completed") for m in messages)


def test_a_submission_after_the_shutdown_is_refused_and_starts_no_child(
    tmp_path, manager
):
    a = _source_file(tmp_path)
    got = _Collector()
    manager.shutdown()
    caller = threading.current_thread().name
    with _counted_starts() as starts, _records() as messages:
        manager.compile_async(SOURCE, a, got.callback("a"))
        ((_, ir, thread),) = got.wait("a", timeout=WAIT)
        late = manager.compile_sync(SOURCE, a)
        # Room for a second delivery, which must not come.
        time.sleep(0.2)

    assert ir.success is False
    assert ir.marker == "cancelled"
    assert ir.cause is None
    assert ir.errors == ("Compilation cancelled before it started",)
    assert starts == []
    assert len(got.of("a")) == 1
    # Off the caller's thread: a bulk run reads a callback on its own thread
    # as a cache hit.
    assert thread != caller and thread.startswith("ivy-compile-")
    assert late.marker == "cancelled"
    assert late.errors == ("Compilation cancelled before it started",)
    assert manager.submissions() == []
    assert sum(m.startswith("Compilation cancelled: staging=") for m in messages) == 2


def test_a_second_shutdown_only_names_its_caller(caplog):
    mgr = CompilerManager(staging_dir=None, timeout=WAIT)
    mgr.shutdown()
    assert not os.path.exists(mgr._scratch_dir)
    with caplog.at_level(logging.INFO, logger=cm.logger.name):
        mgr.shutdown()

    records = [r for r in caplog.records if r.name == cm.logger.name]
    # No "Could not remove scratch dir" WARNING: the second call removes nothing.
    assert [r.levelno for r in records] == [logging.INFO]
    assert records[0].getMessage() == (
        f"Compiler manager shutdown called again by {__name__}."
        "test_a_second_shutdown_only_names_its_caller; nothing to do"
    )


def _wait_running_and_queued(mgr):
    """Return once one submission reads ``running`` and one reads ``queued``."""
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        states = sorted(r["state"] for r in mgr.submissions())
        if states == ["queued", "running"]:
            return
        time.sleep(0.002)
    raise AssertionError(f"never one running and one queued: {mgr.submissions()}")


@pytest.fixture
def window_of_two(monkeypatch):
    """A bulk run keeps at most two submissions outstanding."""
    monkeypatch.setenv("IVY_LSP_COMPILE_BULK_WINDOW", "2")
    reset_config()
    yield
    monkeypatch.delenv("IVY_LSP_COMPILE_BULK_WINDOW")
    reset_config()


class _HeldDeliveries:
    """The manager, with each result handed to the run only once released.

    The result still arrives on the manager's waiter thread, so the run never
    reads it as a cache hit.
    """

    def __init__(self, mgr):
        self._mgr = mgr
        self.release = threading.Event()

    def compile_async(self, source, filepath, callback):
        def held(ir):
            assert self.release.wait(WAIT), "the results were never released"
            callback(ir)

        self._mgr.compile_async(source, filepath, held)

    def __getattr__(self, name):
        return getattr(self._mgr, name)


@pytest.mark.usefixtures("window_of_two")
def test_a_bulk_run_cut_by_the_shutdown_counts_its_compiles_stale(tmp_path, manager):
    paths = [_source_file(tmp_path, f"t{i}.ivy") for i in range(3)]
    cancel = threading.Event()
    held = _HeldDeliveries(manager)
    pipeline = _pipeline(held, _Notifications())
    with _t3_records() as records:
        run = threading.Thread(
            target=pipeline.run_bulk_tier3,
            args=(paths,),
            kwargs={"cancel_event": cancel},
            daemon=True,
        )
        run.start()
        _wait_running_and_queued(manager)
        # As the server's shutdown does: the run's cancel, then the manager.
        cancel.set()
        manager.shutdown()
        # The results reach the run only after its submission has ended, so
        # the last one ends the run and its line reads "(stale final)"; a
        # result that beat the submission's end would leave the end to the
        # submission loop, whose line carries no marker.
        run.join(WAIT)
        assert not run.is_alive()
        held.release.set()
        deadline = time.monotonic() + WAIT
        while not records and time.monotonic() < deadline:
            time.sleep(0.01)

    (rec,) = records
    data = rec["data"]
    assert data["by_cause"] == {"stale": 2}
    assert data["cancelled"] is True
    assert data["stale_final"] is True
    assert (data["attempted"], data["total"], data["succeeded"]) == (2, 3, 0)
    assert rec["message"].startswith(
        "Bulk T3 compilation finished (stale final): 0 ok, 2 failed (stale 2) "
        "of 2 of 3 attempted (cache_hits 0) in "
    )
    _assert_rendered(rec)


def test_a_real_result_read_after_the_shutdown_is_delivered_unmarked_and_uncached(
    tmp_path,
):
    # A real child cannot time this: the subprocess is faked, as in
    # test_compile_queue_manager.py. The child has exited (its kill fails)
    # and its real result is read only after the shutdown's mark.
    got = _Collector()
    with _queue() as (mgr, harness):
        a = _on_disk(tmp_path, "a.ivy", "type t\n")
        harness.plan(a, kill_error=ProcessLookupError())
        mgr.compile_async("type t\n", a, got.callback("a"))
        _wait_started(harness, a)
        mgr.shutdown()
        harness.procs_for(a)[0].channel.finish()
        ir = got.one("a")
        _join_waiters()

        assert ir.success is True
        assert ir.marker is None
        assert mgr.get_stats()["cachedFiles"] == 0
        assert mgr.get_cached(a) is None
