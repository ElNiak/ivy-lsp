"""The compile queue (Engine Landing 27, Task 1; map #9 ticket 30, landing 69).

Covers the stall clock (30 r1 and its Correction), the per-submission record
(30 r5, 69 R2), the superseded marker (30 r4, 69 Q2/Q3), crashes never cached
(30 r4) and one callback per submission (69 Q4).  The subprocess is faked: each
submission's pipe is a ``Channel`` the test finishes when it chooses.

The per-submission record is a ``compile:<file>`` job in the progress registry.
"""

from __future__ import annotations

import dataclasses
import logging
import pickle
import re
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

import ivy_lsp.infra.progress as progress_mod
from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation import ir as ir_mod
from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.infra.observability import LogCategory
from ivy_lsp.infra.progress import progress
from tests.helpers.compile_queue import (
    WAIT,
    ResultCollector,
    as_stored,
    compile_queue,
    hold_in_start,
    join_waiters,
    on_disk,
    wait_started,
)

pytestmark = pytest.mark.unit

QUEUE_BUDGET = 0.2  # seconds: the stall budget the timing tests run under
STALL_TIMEOUT = 0.1  # seconds: the compile budget of the tests that stall
STALL_GRACE = 0.05  # seconds: _OCCUPANT_GRACE_S in the tests that stall

# A queued compile job's detail.
_QUEUED_DETAIL = r"queue position (?P<position>\d+), last moved (?P<moved>\d+) s ago"


# -- 1. the stall ------------------------------------------------------------


def test_a_stall_fails_the_waiter_once_uncached_and_leaks_no_slot(monkeypatch):
    monkeypatch.setattr(cm, "_OCCUPANT_GRACE_S", STALL_GRACE)
    got = ResultCollector()
    with compile_queue(
        timeout=STALL_TIMEOUT, max_concurrent=2, queue_timeout=QUEUE_BUDGET
    ) as (mgr, h):
        for name in ("/w/a.ivy", "/w/b.ivy"):
            # Holds its slot inside start(), past its compile budget.
            hold_in_start(mgr, h, got, name)

        began = time.monotonic()
        mgr.compile_async("type c\n", "/w/c.ivy", got.callback("c"))
        ir = got.one("c")
        waited = time.monotonic() - began

        assert ir.success is False
        assert ir.cause == "queue_timeout"
        assert ir.marker is None
        assert ir.errors == (
            "Compilation queue stalled: no slot released for 0.2 s and no "
            "compile inside its 0.1 s budget",
        )
        assert waited >= QUEUE_BUDGET
        assert QUEUE_BUDGET <= ir.compile_duration < WAIT
        assert h.procs_for("/w/c.ivy")[0].channel.start_count == 0

        # Not cached: the same source again constructs a new process, which
        # still finds no slot -- the stall path never released one.
        mgr.compile_async("type c\n", "/w/c.ivy", got.callback("c-again"))
        again = got.one("c-again")
        assert again.cause == "queue_timeout"
        # A stall carries its order too, in asking order.
        assert ir.submission_order < again.submission_order
        assert len(h.procs_for("/w/c.ivy")) == 2
        assert all(p.channel.start_count == 0 for p in h.procs_for("/w/c.ivy"))
        assert len(got.of("c")) == 1
        # Only the two holders ever took a slot.
        assert [ch.filepath for ch in h.channels if ch.start_entered.is_set()] == [
            "/w/a.ivy",
            "/w/b.ivy",
        ]
        assert [r for r in h.records if r["message"] == "Compiler semaphore timeout"]
    # Unwinding let the two holders through; nothing else ever started.
    assert sum(ch.start_count for ch in h.channels) == 2


def test_a_stall_keeps_its_warning_record(monkeypatch):
    monkeypatch.setattr(cm, "_OCCUPANT_GRACE_S", STALL_GRACE)
    got = ResultCollector()
    with compile_queue(
        timeout=STALL_TIMEOUT, max_concurrent=1, queue_timeout=QUEUE_BUDGET
    ) as (mgr, h):
        hold_in_start(mgr, h, got, "/w/a.ivy")
        mgr.compile_async("type t\n", "/w/b.ivy", got.callback("b"))
        got.one("b")
    (rec,) = [r for r in h.records if r["message"] == "Compiler semaphore timeout"]
    assert (rec["category"], rec["level"], rec["phase"]) == (
        LogCategory.DIAGNOSTIC,
        logging.WARNING,
        "compile",
    )
    assert set(rec["data"]) == {"filepath", "wait_ms"}
    assert rec["data"]["filepath"] == "/w/b.ivy"


# -- 2. slow, not stuck ------------------------------------------------------


def test_one_slow_slot_while_the_other_keeps_moving_is_not_a_stall():
    got = ResultCollector()
    tail = [f"/w/b{i}.ivy" for i in range(8)]
    with compile_queue(timeout=10.0, max_concurrent=2, queue_timeout=QUEUE_BUDGET) as (
        mgr,
        h,
    ):
        h.plan("/w/slow.ivy", finish_after=2 * QUEUE_BUDGET)  # live, in budget
        mgr.compile_async("type s\n", "/w/slow.ivy", got.callback("/w/slow.ivy"))
        wait_started(h, "/w/slow.ivy")
        for name in tail:
            h.plan(name, finish_after=0.06)
            mgr.compile_async("type t\n", name, got.callback(name))

        results = [got.one(name) for name in tail + ["/w/slow.ivy"]]
    # The tail's last waiter queued for longer than the budget, yet the
    # queue kept moving, so no waiter failed.
    assert [ir.cause for ir in results] == [None] * len(results)
    assert all(ir.success for ir in results)
    assert "Compiler semaphore timeout" not in h.messages()


# -- 3. two slow slots (the Correction's test) -------------------------------


def test_two_live_in_budget_occupants_are_not_a_stall():
    got = ResultCollector()
    with compile_queue(timeout=10.0, max_concurrent=2, queue_timeout=QUEUE_BUDGET) as (
        mgr,
        h,
    ):
        for name in ("/w/a.ivy", "/w/b.ivy"):
            h.plan(name, finish_after=2 * QUEUE_BUDGET)
            mgr.compile_async("type t\n", name, got.callback(name))
            wait_started(h, name)
        h.plan("/w/c.ivy", finish_after=0.0)
        mgr.compile_async("type c\n", "/w/c.ivy", got.callback("c"))

        ir = got.one("c")
        # The other occupant may still be finishing when c is delivered.
        first_free = min(
            p.channel.finished_mono
            for p in h.procs_for("/w/a.ivy") + h.procs_for("/w/b.ivy")
            if p.channel.finished_mono is not None
        )
        c_channel = h.procs_for("/w/c.ivy")[0].channel
    assert ir.success is True
    assert ir.cause is None
    assert c_channel.start_count == 1
    # It waited out twice the budget and started once a slot freed.
    assert c_channel.started_mono >= first_free
    assert "Compiler semaphore timeout" not in h.messages()
    assert h.max_running == 2


def test_two_in_budget_occupants_that_are_not_alive_are_not_a_stall():
    # A slot holder whose process reports not alive is still on its way to
    # the release: it has not started yet, has sent its result, or was just
    # killed.  It counts for as long as it is inside its budget.
    got = ResultCollector()
    with compile_queue(timeout=10.0, max_concurrent=2, queue_timeout=QUEUE_BUDGET) as (
        mgr,
        h,
    ):
        for name in ("/w/a.ivy", "/w/b.ivy"):
            h.plan(name, dead=True, finish_after=2 * QUEUE_BUDGET)
            mgr.compile_async("type t\n", name, got.callback(name))
            wait_started(h, name)
        h.plan("/w/c.ivy", finish_after=0.0)
        mgr.compile_async("type c\n", "/w/c.ivy", got.callback("c"))

        ir = got.one("c")
        c_channel = h.procs_for("/w/c.ivy")[0].channel
    assert ir.success is True
    assert ir.cause is None
    assert c_channel.start_count == 1
    assert "Compiler semaphore timeout" not in h.messages()


def test_two_occupants_at_their_compile_budget_are_not_a_stall():
    # started_mono is stamped before spawn's start(); poll()'s budget clock
    # starts after it, and the slot frees only after kill + drain + join.
    # Both occupants start together, so they reach the budget together and a
    # queued waiter's check can land between expiry and release.
    got = ResultCollector()
    with compile_queue(timeout=1.0, max_concurrent=2, queue_timeout=QUEUE_BUDGET) as (
        mgr,
        h,
    ):
        for name in ("/w/a.ivy", "/w/b.ivy"):
            gate = threading.Event()
            h.plan(name, start_gate=gate)  # alive until the budget kill
            mgr.compile_async("type t\n", name, got.callback(name))
            timer = threading.Timer(0.05, gate.set)  # spawn's start(), widened
            timer.daemon = True
            timer.start()
        for name in ("/w/c.ivy", "/w/d.ivy"):
            h.plan(name, finish_after=0.0)
            mgr.compile_async("type c\n", name, got.callback(name))
        causes = [
            got.one(n).cause for n in ("/w/a.ivy", "/w/b.ivy", "/w/c.ivy", "/w/d.ivy")
        ]
    assert causes == ["timed_out", "timed_out", None, None]
    assert "Compiler semaphore timeout" not in h.messages()


def test_a_moving_queue_is_not_a_stall_even_with_no_occupant_in_budget(monkeypatch):
    # The grace is patched so that no slot holder is ever inside its budget,
    # so only the idle branch (a slot released inside the budget) can re-arm
    # a waiter.  The budget is 0.5 s against a ~0.06 s release cadence; the
    # 16-file tail (~0.96 s on one slot) keeps its later waiters queued past
    # the budget.
    monkeypatch.setattr(cm, "_OCCUPANT_GRACE_S", -10.0)
    got = ResultCollector()
    budget = 0.5
    tail = [f"/w/d{i}.ivy" for i in range(16)]
    with compile_queue(timeout=10.0, max_concurrent=2, queue_timeout=budget) as (
        mgr,
        h,
    ):
        h.plan("/w/held.ivy", finish_after=2 * budget)
        mgr.compile_async("type h\n", "/w/held.ivy", got.callback("/w/held.ivy"))
        wait_started(h, "/w/held.ivy")
        for name in tail:
            h.plan(name, finish_after=0.06)
            mgr.compile_async("type t\n", name, got.callback(name))

        results = [got.one(name) for name in tail + ["/w/held.ivy"]]
    assert [ir.cause for ir in results] == [None] * len(results)
    assert "Compiler semaphore timeout" not in h.messages()


# -- 4. crashes are never cached ---------------------------------------------


def test_a_crash_is_delivered_once_and_never_cached(tmp_path):
    a = on_disk(tmp_path, "a.ivy", "type t\n")
    got = ResultCollector()
    with compile_queue(timeout=10.0) as (mgr, h):
        h.plan(a, finish_after=0.0, payload=EOFError())
        mgr.compile_async("type t\n", a, got.callback("first"))
        first = got.one("first")
        assert first.cause == "crashed"
        assert first.marker is None
        assert mgr.get_cached(a) is None

        h.plan(a, finish_after=0.0)
        mgr.compile_async("type t\n", a, got.callback("second"))
        second = got.one("second")
        assert second.success is True
        assert len(h.procs_for(a)) == 2
        join_waiters()
        assert len(got.of("first")) == 1


@pytest.mark.parametrize(
    "payload",
    [RuntimeError("unpickling failed"), "not an IR"],
    ids=["receive-exception", "non-ir-object"],
)
def test_the_other_crash_shapes_are_not_cached(payload, tmp_path):
    a = on_disk(tmp_path, "a.ivy", "type t\n")
    got = ResultCollector()
    with compile_queue(timeout=10.0) as (mgr, h):
        h.plan(a, finish_after=0.0, payload=payload)
        mgr.compile_async("type t\n", a, got.callback("a"))
        assert got.one("a").cause == "crashed"
        assert mgr.get_cached(a) is None


# -- 5. superseded while running ---------------------------------------------


def test_superseding_a_running_compile_delivers_superseded_not_crashed(
    caplog, tmp_path
):
    a = on_disk(tmp_path, "a.ivy", "type new\n")
    got = ResultCollector()
    caplog.set_level(logging.DEBUG, logger=cm.logger.name)
    with compile_queue(timeout=10.0) as (mgr, h):
        mgr.compile_async("type old\n", a, got.callback("old"))
        wait_started(h, a)
        mgr.compile_async("type new\n", a, got.callback("new"))

        old = got.one("old")
        assert h.procs_for(a)[0].channel.killed is True
        assert old.success is False
        assert old.marker == "superseded"
        assert old.cause is None
        assert old.errors == ("Compilation superseded by a newer submission",)
        # Nothing cached for it (the new submission is still running).
        assert mgr.get_stats()["cachedFiles"] == 0
        assert mgr.get_cached(a) is None

        h.procs_for(a)[1].channel.finish()
        assert got.one("new").success is True
        join_waiters()
        assert len(got.of("old")) == 1
        records = list(h.records)

        # The old text is not served: compiling it again starts a process.
        h.plan(a, finish_after=0.0)
        mgr.compile_async("type old\n", a, got.callback("old-again"))
        got.one("old-again")
        assert len(h.procs_for(a)) == 3

    marked = [r for r in records if r["message"].startswith("Compilation superseded")]
    assert len(marked) == 1
    (rec,) = marked
    assert rec["message"] == "Compilation superseded: staging=source_dir"
    assert rec["data"] == {
        "filepath": a,
        "marker": "superseded",
        "staging": "source_dir",
    }
    assert (rec["category"], rec["phase"], rec["level"]) == (
        LogCategory.PERFORMANCE,
        "compile",
        logging.INFO,
    )
    completed = [r for r in records if r["message"].startswith("Compilation completed")]
    assert len(completed) == 1  # the new submission's only
    assert completed[0]["data"]["success"] is True
    # A self-inflicted kill is not a crash.
    assert not [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and "crash" in r.getMessage()
    ]


# -- 6. superseded while queued ----------------------------------------------


def test_a_superseded_queued_submission_never_starts_and_frees_its_slot():
    got = ResultCollector()
    with compile_queue(timeout=10.0, max_concurrent=1, queue_timeout=5.0) as (mgr, h):
        mgr.compile_async("type h\n", "/w/hold.ivy", got.callback("hold"))
        wait_started(h, "/w/hold.ivy")
        mgr.compile_async("type old\n", "/w/q.ivy", got.callback("old"))
        h.plan("/w/q.ivy", finish_after=0.0)
        mgr.compile_async("type new\n", "/w/q.ivy", got.callback("new"))

        h.procs_for("/w/hold.ivy")[0].channel.finish()
        old = got.one("old")
        new = got.one("new")

        old_proc, new_proc = h.procs_for("/w/q.ivy")
        assert old_proc.channel.start_count == 0
        assert old_proc.channel.killed is False
        assert old.marker == "superseded"
        assert old.cause is None
        assert old.errors == ("Compilation superseded before it started",)
        assert old.compile_duration == 0.0
        assert new_proc.channel.start_count == 1
        assert new.success is True

        # The slot came back: one more compile still runs with one slot.
        h.plan("/w/r.ivy", finish_after=0.0)
        mgr.compile_async("type r\n", "/w/r.ivy", got.callback("r"))
        assert got.one("r").success is True

        # The old text is not served: compiling it again starts a process.
        h.plan("/w/q.ivy", finish_after=0.0)
        mgr.compile_async("type old\n", "/w/q.ivy", got.callback("old-again"))
        got.one("old-again")
        assert len(h.procs_for("/w/q.ivy")) == 3
    assert h.max_running == 1
    assert "Compilation superseded: staging=source_dir" in h.messages()


def test_a_resubmission_during_start_kills_the_superseded_compile(tmp_path):
    # The resubmission lands while spawn's start() runs, so it finds no
    # live process and cannot kill it.
    a = on_disk(tmp_path, "a.ivy", "type new\n")
    got = ResultCollector()
    gate = threading.Event()
    with compile_queue(timeout=10.0, max_concurrent=1, queue_timeout=QUEUE_BUDGET) as (
        mgr,
        h,
    ):
        h.plan(a, start_gate=gate)
        mgr.compile_async("type old\n", a, got.callback("old"))
        deadline = time.monotonic() + WAIT
        while not h.procs_for(a) and time.monotonic() < deadline:
            time.sleep(0.01)
        old_channel = h.procs_for(a)[0].channel
        assert old_channel.start_entered.wait(WAIT)
        mgr.compile_async("type new\n", a, got.callback("new"))
        gate.set()

        old = got.one("old")
        assert old_channel.killed is True
        assert old.marker == "superseded"
        assert old.cause is None
        assert mgr.get_stats()["cachedFiles"] == 0
        assert mgr.get_cached(a) is None

        # The newer submission takes the freed slot instead of stalling
        # behind a live, untracked compile.
        wait_started(h, a, index=1)
        assert got.of("new") == []
        h.procs_for(a)[1].channel.finish()
        new = got.one("new")
        assert new.success is True
        assert new.cause is None
        assert mgr.get_cached(a) == as_stored(new)

        # The old text is not served: compiling it again starts a process.
        h.plan(a, finish_after=0.0)
        mgr.compile_async("type old\n", a, got.callback("old-again"))
        got.one("old-again")
        assert len(h.procs_for(a)) == 3
    assert "Compiler semaphore timeout" not in h.messages()
    assert h.max_running == 1


def test_a_superseded_compile_that_survives_its_kill_holds_its_slot_uncached(
    tmp_path,
):
    # Review I1(b): the kill fails, so the superseded compile keeps running
    # outside _active. It still holds a slot and counts as an occupant;
    # its real result is delivered unmarked but never cached (R-7 amended).
    a = on_disk(tmp_path, "a.ivy", "type new\n")
    got = ResultCollector()
    with compile_queue(timeout=10.0, max_concurrent=1, queue_timeout=QUEUE_BUDGET) as (
        mgr,
        h,
    ):
        h.plan(a, kill_error=OSError("kill refused"))
        mgr.compile_async("type old\n", a, got.callback("old"))
        wait_started(h, a)
        mgr.compile_async("type new\n", a, got.callback("new"))
        old_channel, new_channel = (p.channel for p in h.procs_for(a))
        assert old_channel.killed is False

        time.sleep(2 * QUEUE_BUDGET + 0.05)
        assert got.of("new") == []  # no queue_timeout while the old one lives

        old_channel.finish()
        old = got.one("old")
        assert (old.success, old.cause, old.marker) == (True, None, None)
        assert mgr.get_stats()["cachedFiles"] == 0
        assert mgr.get_cached(a) is None

        wait_started(h, a, index=1)
        new_channel.finish()
        new = got.one("new")
        assert new.success is True
        assert mgr.get_cached(a) == as_stored(new)
    assert "Compiler semaphore timeout" not in h.messages()


# -- 7. one callback per submission ------------------------------------------


def test_a_raising_callback_is_called_once_and_logged(caplog):
    caplog.set_level(logging.WARNING, logger=cm.logger.name)
    calls: List[str] = []
    got = ResultCollector()

    def explode(ir: CompiledModuleIR) -> None:
        calls.append(threading.current_thread().name)
        raise RuntimeError("callback bug")

    with compile_queue(timeout=10.0) as (mgr, h):
        h.plan("/w/a.ivy", finish_after=0.0)
        mgr.compile_async("type t\n", "/w/a.ivy", explode)
        join_waiters()
        assert len(calls) == 1
        assert calls[0].startswith("ivy-compile-")

        h.plan("/w/b.ivy", finish_after=0.0)
        mgr.compile_async("type t\n", "/w/b.ivy", got.callback("b"))
        assert got.one("b").success is True
        join_waiters()
    assert len(calls) == 1
    (warning,) = [
        r for r in caplog.records if r.getMessage().startswith("Compile callback")
    ]
    assert warning.levelno == logging.WARNING
    assert warning.getMessage() == (
        "Compile callback for /w/a.ivy raised; it is not called again"
    )
    assert warning.exc_info is not None


def test_a_compile_timeout_is_delivered_once_on_the_waiter_thread(caplog, tmp_path):
    a = on_disk(tmp_path, "a.ivy", "type t\n")
    caplog.set_level(logging.DEBUG, logger=cm.logger.name)
    got = ResultCollector()
    with compile_queue(timeout=0.1) as (mgr, h):
        mgr.compile_async("type t\n", a, got.callback("a"))
        ir = got.one("a")
        join_waiters()
        assert ir.cause == "timed_out"
        assert h.procs_for(a)[0].channel.killed is True
        assert len(got.of("a")) == 1
        assert mgr.get_cached(a) is None
    # The end of pipe after the kill is expected: DEBUG, never a warning.
    messages = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert (
        logging.DEBUG,
        f"Compilation pipe for {a} ended after the kill",
    ) in messages
    assert not [m for lvl, m in messages if m.startswith("Could not drain")]


def test_a_start_failure_still_yields_one_crashed_result(tmp_path):
    a = on_disk(tmp_path, "a.ivy", "type t\n")
    got = ResultCollector()
    with compile_queue(timeout=10.0) as (mgr, h):
        h.plan(a, start_error=OSError("cannot spawn"))
        mgr.compile_async("type t\n", a, got.callback("a"))
        ir = got.one("a")
        join_waiters()
        assert ir.cause == "crashed"
        assert ir.errors == ("cannot spawn",)
        assert ir.compile_duration == 0.0
        assert len(got.of("a")) == 1
        assert mgr.get_cached(a) is None


# -- 8. the per-submission job record ----------------------------------------


@pytest.fixture
def jobs():
    """The progress registry, empty when the test starts and when it ends."""
    progress.clear()
    yield
    progress.clear()


def _job(filepath: str) -> Optional[Dict[str, Any]]:
    """Return the poll view of *filepath*'s ``compile:<file>`` job, or None."""
    return progress.get(f"compile:{filepath}")


def _queued_at(filepath: str) -> re.Match:
    """Parse *filepath*'s queued detail; fail unless it reads one."""
    view = _job(filepath)
    assert view is not None and view["phase"] == "queued", view
    match = re.fullmatch(_QUEUED_DETAIL, view["detail"] or "")
    assert match, view["detail"]
    return match


@pytest.mark.usefixtures("jobs")
def test_job_records_read_queued_by_position_then_running_then_done(monkeypatch):
    # One clock, moved by hand, for the manager and the registry alike: the
    # readings below are exact, where a loaded machine would move a real one's.
    clock = SimpleNamespace(now=1000.0)
    fake = SimpleNamespace(monotonic=lambda: clock.now, time=time.time)
    monkeypatch.setattr(cm, "time", fake)
    monkeypatch.setattr(progress_mod, "time", fake)
    got = ResultCollector()
    with compile_queue(timeout=10.0, max_concurrent=1, queue_timeout=5.0) as (mgr, h):
        mgr.compile_async("type h\n", "/w/hold.ivy", got.callback("hold"))
        wait_started(h, "/w/hold.ivy")
        mgr.compile_async("type q\n", "/w/q.ivy", got.callback("q"))
        mgr.compile_async("type r\n", "/w/r.ivy", got.callback("r"))

        hold = _job("/w/hold.ivy")
        assert (hold["kind"], hold["name"]) == ("job", "compile")
        assert (hold["phase"], hold["detail"]) == ("running", None)
        assert hold["budget_s"] == 10.0
        orders = {}
        for name, position in (("/w/q.ivy", 1), ("/w/r.ivy", 2)):
            assert int(_queued_at(name)["position"]) == position
            assert mgr.queue_position(name) == position
            orders[name] = _job(name)["extra"]["submission_order"]
            assert _job(name)["extra"]["staging"] == "source_dir"
            # The compile budget runs from the start, not while queued.
            assert _job(name)["budget_remaining_s"] is None
        assert orders["/w/q.ivy"] < orders["/w/r.ivy"]
        assert hold["extra"] == {
            "staging": "source_dir",
            "submission_order": orders["/w/q.ivy"] - 1,
            "queued_s": hold["extra"]["queued_s"],
        }
        assert hold["budget_remaining_s"] is not None
        assert mgr.queue_position("/w/hold.ivy") is None  # running
        assert mgr.queue_position("/w/never.ivy") is None

        # "Last moved" counts from the last slot release, here the
        # manager's construction.
        clock.now += 1.1
        assert int(_queued_at("/w/r.ivy")["moved"]) == 1

        h.procs_for("/w/hold.ivy")[0].channel.finish()
        got.one("hold")
        # Ended before its delivery, so a caller handed the result reads it.
        assert _job("/w/hold.ivy")["phase"] == "done"
        assert _job("/w/hold.ivy")["detail"] is None
        # Whichever queued waiter the semaphore wakes first takes the slot;
        # the other moves up.
        deadline = time.monotonic() + WAIT
        running_now: List[str] = []
        while not running_now and time.monotonic() < deadline:
            running_now = [
                name
                for name in ("/w/q.ivy", "/w/r.ivy")
                if _job(name)["phase"] == "running"
            ]
            time.sleep(0.01)
        (running,) = running_now
        started = _job(running)
        assert started["detail"] is None
        # Two clocks: the queue's in queued_s, the compile's from its start.
        assert started["extra"]["queued_s"] == 1.1
        assert started["elapsed_s"] == 0.0
        assert started["budget_remaining_s"] == 10.0
        (waiting,) = {"/w/q.ivy", "/w/r.ivy"} - {running}
        moved = _queued_at(waiting)
        assert (int(moved["position"]), int(moved["moved"])) == (1, 0)
        assert mgr.queue_position(waiting) == 1
        assert _job(waiting)["budget_remaining_s"] is None


def _refused(*_args, **_kwargs):
    raise RuntimeError("the registry refused")


@pytest.mark.usefixtures("jobs")
def test_a_job_begin_that_raises_leaves_no_registration_behind(monkeypatch):
    """Never an active entry no waiter will ever end."""
    monkeypatch.setattr(progress, "begin", _refused)
    got = ResultCollector()
    with compile_queue(timeout=10.0, max_concurrent=1, queue_timeout=5.0) as (mgr, _h):
        with pytest.raises(RuntimeError, match="the registry refused"):
            mgr.compile_async("type a\n", "/w/a.ivy", got.callback("a"))

        assert mgr.get_stats()["activeProcesses"] == 0
        assert got.of("a") == []


@pytest.mark.usefixtures("jobs")
def test_a_job_finish_that_raises_still_delivers_the_result(monkeypatch):
    """Never a waiter left waiting for a result that never comes."""
    raised: list[BaseException] = []
    monkeypatch.setattr(
        threading, "excepthook", lambda args: raised.append(args.exc_value)
    )
    finish = progress.finish

    def finish_but_the_compiles(record_id, phase, **kwargs):
        if record_id == "compile:/w/a.ivy":
            _refused()
        return finish(record_id, phase, **kwargs)

    monkeypatch.setattr(progress, "finish", finish_but_the_compiles)
    got = ResultCollector()
    with compile_queue(timeout=10.0, max_concurrent=1, queue_timeout=5.0) as (mgr, h):
        mgr.compile_async("type a\n", "/w/a.ivy", got.callback("a"))
        wait_started(h, "/w/a.ivy")
        h.procs_for("/w/a.ivy")[0].channel.finish()

        assert got.one("a").errors == ()
    assert [str(exc) for exc in raised] == ["the registry refused"]


@pytest.mark.usefixtures("jobs")
def test_a_compile_error_ends_its_job_failed_with_its_cause():
    failed = CompiledModuleIR(success=False, source_file="/w/a.ivy", errors=("e",))
    with compile_queue(timeout=10.0) as (mgr, h):
        h.plan("/w/a.ivy", payload=failed, finish_after=0.0)
        assert mgr.compile_sync("type a\n", "/w/a.ivy").cause == "compile_error"

        view = _job("/w/a.ivy")
        assert (view["phase"], view["detail"]) == ("failed", "compile_error")


@pytest.mark.usefixtures("jobs")
def test_a_stall_ends_its_job_failed_queue_timeout(monkeypatch):
    monkeypatch.setattr(cm, "_OCCUPANT_GRACE_S", STALL_GRACE)
    got = ResultCollector()
    with compile_queue(
        timeout=STALL_TIMEOUT, max_concurrent=1, queue_timeout=QUEUE_BUDGET
    ) as (mgr, h):
        hold_in_start(mgr, h, got, "/w/a.ivy")
        assert mgr.compile_sync("type b\n", "/w/b.ivy").cause == "queue_timeout"

        view = _job("/w/b.ivy")
        assert (view["phase"], view["detail"]) == ("failed", "queue_timeout")


@pytest.mark.usefixtures("jobs")
def test_the_shutdown_ends_a_running_and_a_queued_job_cancelled():
    got = ResultCollector()
    with compile_queue(timeout=10.0, max_concurrent=1, queue_timeout=5.0) as (mgr, h):
        mgr.compile_async("type a\n", "/w/a.ivy", got.callback("a"))
        wait_started(h, "/w/a.ivy")
        mgr.compile_async("type b\n", "/w/b.ivy", got.callback("b"))
        assert _job("/w/b.ivy")["phase"] == "queued"
        mgr.shutdown()

        assert got.one("a").marker == "cancelled"
        assert got.one("b").marker == "cancelled"
        for name in ("/w/a.ivy", "/w/b.ivy"):
            view = _job(name)
            assert (view["phase"], view["detail"]) == ("cancelled", None)
        assert mgr.queue_position("/w/b.ivy") is None


@pytest.mark.usefixtures("jobs")
def test_a_served_cache_hit_is_a_done_job_marked_cache_hit():
    with compile_queue(timeout=5.0) as (mgr, h):
        h.plan("/w/a.ivy", finish_after=0.0)
        assert mgr.compile_sync("type t\n", "/w/a.ivy").success is True
        assert "cache_hit" not in _job("/w/a.ivy")["extra"]

        again = mgr.compile_sync("type t\n", "/w/a.ivy")

        assert len(h.procs_for("/w/a.ivy")) == 1  # served, not compiled
        view = _job("/w/a.ivy")
        assert (view["phase"], view["detail"]) == ("done", None)
        assert view["extra"] == {
            "cache_hit": True,
            "staging": "source_dir",
            "submission_order": again.submission_order,
        }


@pytest.mark.usefixtures("jobs")
def test_a_newer_submission_replaces_the_job_and_the_older_ones_end_leaves_it():
    got = ResultCollector()
    with compile_queue(timeout=10.0, queue_timeout=5.0) as (mgr, h):
        mgr.compile_async("type a\n", "/w/a.ivy", got.callback("old"))
        wait_started(h, "/w/a.ivy")
        old_order = _job("/w/a.ivy")["extra"]["submission_order"]
        mgr.compile_async("type a2\n", "/w/a.ivy", got.callback("new"))

        assert got.one("old").marker == "superseded"
        # The older submission's late end never touches the newer record.
        view = _job("/w/a.ivy")
        assert view["phase"] in ("queued", "running"), view
        assert view["detail"] != "superseded"
        assert view["extra"]["submission_order"] == old_order + 1
        # One record per file, replaced, never two.
        assert [v["id"] for v in progress.records()] == ["compile:/w/a.ivy"]

        wait_started(h, "/w/a.ivy", index=1)
        h.procs_for("/w/a.ivy")[1].channel.finish()
        assert got.one("new").success is True
        assert _job("/w/a.ivy")["phase"] == "done"


@pytest.mark.usefixtures("jobs")
def test_a_withdrawn_submission_registers_no_job():
    got = ResultCollector()
    with compile_queue(timeout=10.0) as (mgr, h):
        mgr.shutdown()
        mgr.compile_async("type a\n", "/w/a.ivy", got.callback("a"))
        assert got.one("a").marker == "cancelled"

        assert _job("/w/a.ivy") is None


# -- 9. the queue_timeout keyword --------------------------------------------


def test_queue_timeout_defaults_to_60_and_is_stored():
    mgr = CompilerManager(staging_dir=None)
    other = CompilerManager(staging_dir=None, queue_timeout=0.3)
    try:
        assert mgr._queue_timeout == 60.0
        assert other._queue_timeout == 0.3
    finally:
        mgr.shutdown()
        other.shutdown()


def test_queue_timeout_is_the_stall_budget(monkeypatch):
    monkeypatch.setattr(cm, "_OCCUPANT_GRACE_S", STALL_GRACE)
    got = ResultCollector()
    with compile_queue(timeout=STALL_TIMEOUT, max_concurrent=1, queue_timeout=0.3) as (
        mgr,
        h,
    ):
        hold_in_start(mgr, h, got, "/w/a.ivy")
        began = time.monotonic()
        mgr.compile_async("type t\n", "/w/b.ivy", got.callback("b"))
        ir = got.one("b")
        assert time.monotonic() - began >= 0.3
    assert ir.cause == "queue_timeout"
    assert ir.errors == (
        "Compilation queue stalled: no slot released for 0.3 s and no "
        "compile inside its 0.1 s budget",
    )


def test_a_release_without_an_acquire_raises():
    mgr = CompilerManager(staging_dir=None, max_concurrent=2)
    try:
        with pytest.raises(ValueError):
            mgr._semaphore.release()
    finally:
        mgr.shutdown()


# -- 10. the IR marker -------------------------------------------------------


def test_compile_markers_are_record_only_and_causes_stay_closed():
    assert ir_mod.COMPILE_MARKERS == ("superseded", "cancelled")
    assert ir_mod.COMPILE_CAUSES == (
        "queue_timeout",
        "compile_error",
        "crashed",
        "timed_out",
        "stale",
    )
    assert not set(ir_mod.COMPILE_MARKERS) & set(ir_mod.COMPILE_CAUSES)
    names = [f.name for f in dataclasses.fields(CompiledModuleIR)]
    assert names[-3:] == ["marker", "closure_changed", "submission_order"]


def test_ir_marker_defaults_to_none():
    assert CompiledModuleIR(success=True).marker is None
    assert CompiledModuleIR.empty("a.ivy").marker is None


def test_a_changed_closure_is_record_only_and_a_success_stays_one():
    assert CompiledModuleIR(success=True).closure_changed is False
    assert CompiledModuleIR.empty("a.ivy").closure_changed is False
    ir = CompiledModuleIR(success=True, closure_changed=True)
    assert (ir.success, ir.cause, ir.marker) == (True, None, None)
    assert pickle.loads(pickle.dumps(ir)).closure_changed is True


def test_ir_rejects_an_unknown_marker():
    with pytest.raises(ValueError):
        CompiledModuleIR.empty("a.ivy", marker="crashed")


def test_ir_rejects_a_marker_on_success():
    with pytest.raises(ValueError):
        CompiledModuleIR(success=True, marker="superseded")


def test_ir_rejects_a_marker_with_a_cause():
    with pytest.raises(ValueError):
        CompiledModuleIR.empty("a.ivy", cause="crashed", marker="superseded")


@pytest.mark.parametrize("marker", ["superseded", "cancelled"])
def test_a_marked_empty_ir_is_valid_and_pickles(marker):
    ir = CompiledModuleIR.empty("a.ivy", errors=["x"], duration=1.5, marker=marker)
    assert (ir.success, ir.cause, ir.marker) == (False, None, marker)
    assert ir.compile_duration == 1.5
    assert pickle.loads(pickle.dumps(ir)).marker == marker
