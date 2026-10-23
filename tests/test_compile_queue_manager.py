"""The compile queue (Engine Landing 27, Task 1; map #9 ticket 30, landing 69).

Covers the stall clock (30 r1 and its Correction), the per-submission record
(30 r5, 69 R2), the superseded marker (30 r4, 69 Q2/Q3), crashes never cached
(30 r4) and one callback per submission (69 Q4).  The subprocess is faked: each
submission's pipe is a ``_Channel`` the test finishes when it chooses.
"""

from __future__ import annotations

import dataclasses
import logging
import pickle
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation import ir as ir_mod
from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.infra.observability import LogCategory

pytestmark = pytest.mark.unit

QUEUE_BUDGET = 0.2  # seconds: the stall budget the timing tests run under
STALL_TIMEOUT = 0.1  # seconds: the compile budget of the tests that stall
STALL_GRACE = 0.05  # seconds: _OCCUPANT_GRACE_S in the tests that stall
WAIT = 3.0  # seconds: the bound on every wait in this file

_RECORD_KEYS = {
    "filepath",
    "state",
    "submitted_at",
    "started_at",
    "position",
    "queue_wait_ms",
    "staging",
    "last_slot_released_at",
}


# -- the fake subprocess -----------------------------------------------------


class _Channel:
    """One submission's subprocess and pipe, as the parent sees them."""

    def __init__(self, harness: "_Harness") -> None:
        self.harness = harness
        self.filepath = ""
        self.started = threading.Event()
        self.ready = threading.Event()
        self.payload: Any = None
        self.start_count = 0
        self.start_error: Optional[BaseException] = None
        # start() blocks on the gate, as spawn's start() runs before is_alive()
        # can see the child; start_entered says it is in flight.
        self.start_gate: Optional[threading.Event] = None
        self.start_entered = threading.Event()
        self.kill_error: Optional[BaseException] = None
        self.killed = False
        self.dead = False
        self.finish_after: Optional[float] = None
        self.counted = False
        self.started_mono: Optional[float] = None
        self.finished_mono: Optional[float] = None

    def finish(self, payload: Any = None) -> None:
        """Make the parent's ``poll`` return; ``recv`` yields *payload*."""
        if payload is None:
            payload = CompiledModuleIR(success=True, source_file=self.filepath)
        if self.payload is None:
            self.payload = payload
        if self.finished_mono is None:
            self.finished_mono = time.monotonic()
        self.ready.set()


class _ParentConn:
    def __init__(self, channel: _Channel) -> None:
        self.channel = channel

    def poll(self, timeout: float) -> bool:
        return self.channel.ready.wait(timeout)

    def recv(self) -> Any:
        payload = self.channel.payload
        if isinstance(payload, BaseException):
            raise payload
        return payload

    def close(self) -> None:
        self.channel.harness.closed(self.channel)


class _ChildConn:
    def __init__(self, channel: _Channel) -> None:
        self.channel = channel

    def close(self) -> None:
        pass


class _FakeProcess:
    """``multiprocessing.Process`` stand-in driven by its ``_Channel``."""

    def __init__(self, channel: _Channel) -> None:
        self.channel = channel
        self.pid: Optional[int] = None

    def start(self) -> None:
        if self.channel.start_error is not None:
            raise self.channel.start_error
        self.channel.start_entered.set()
        if self.channel.start_gate is not None:
            assert self.channel.start_gate.wait(WAIT), "start gate never opened"
        self.pid = 1
        self.channel.start_count += 1
        self.channel.started_mono = time.monotonic()
        self.channel.harness.started(self.channel)
        self.channel.started.set()
        if self.channel.finish_after is not None:
            timer = threading.Timer(self.channel.finish_after, self.channel.finish)
            timer.daemon = True
            timer.start()

    def is_alive(self) -> bool:
        ch = self.channel
        return ch.started.is_set() and not (ch.dead or ch.killed or ch.ready.is_set())

    def kill(self) -> None:
        if self.channel.kill_error is not None:
            raise self.channel.kill_error
        # What a killed child leaves on the pipe: end of file.
        self.channel.killed = True
        self.channel.payload = EOFError()
        self.channel.ready.set()

    def join(self, timeout: Optional[float] = None) -> None:
        pass


class _Harness:
    """Hands out channels, counts processes, records ``log_phase`` calls."""

    def __init__(self) -> None:
        self.channels: List[_Channel] = []
        self.procs: List[_FakeProcess] = []
        self.records: List[Dict[str, Any]] = []
        self.plans: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.running = 0
        self.max_running = 0

    def plan(self, filepath: str, **options: Any) -> None:
        """Set *filepath*'s next submission's options (read at construction)."""
        self.plans[filepath] = options

    def pipe(self, duplex: bool = False):
        channel = _Channel(self)
        self.channels.append(channel)
        return _ParentConn(channel), _ChildConn(channel)

    def process(self, target=None, args=(), daemon=None) -> _FakeProcess:
        channel = args[2].channel
        channel.filepath = args[1]
        for name, value in self.plans.pop(args[1], {}).items():
            setattr(channel, name, value)
        proc = _FakeProcess(channel)
        self.procs.append(proc)
        return proc

    def started(self, channel: _Channel) -> None:
        with self._lock:
            channel.counted = True
            self.running += 1
            self.max_running = max(self.max_running, self.running)

    def closed(self, channel: _Channel) -> None:
        with self._lock:
            if channel.counted:
                channel.counted = False
                self.running -= 1

    def procs_for(self, filepath: str) -> List[_FakeProcess]:
        return [p for p in self.procs if p.channel.filepath == filepath]

    def messages(self) -> List[str]:
        return [r["message"] for r in self.records]


class _Collector:
    """Callbacks that record ``(tag, ir, thread name)`` and can be waited on."""

    def __init__(self) -> None:
        self.calls: List[tuple] = []
        self._cond = threading.Condition()

    def callback(self, tag: str):
        def on_result(ir: CompiledModuleIR) -> None:
            with self._cond:
                self.calls.append((tag, ir, threading.current_thread().name))
                self._cond.notify_all()

        return on_result

    def of(self, tag: str) -> List[tuple]:
        with self._cond:
            return [c for c in self.calls if c[0] == tag]

    def wait(self, tag: str, count: int = 1, timeout: float = WAIT) -> List[tuple]:
        with self._cond:
            ok = self._cond.wait_for(
                lambda: len([c for c in self.calls if c[0] == tag]) >= count, timeout
            )
        assert ok, f"{tag!r} was not called back {count} time(s) within {timeout}s"
        return self.of(tag)

    def one(self, tag: str) -> CompiledModuleIR:
        """Wait for *tag*'s delivery; assert it ran on a compile waiter thread."""
        ((_, ir, thread),) = self.wait(tag)
        assert thread.startswith("ivy-compile-"), thread
        return ir


def _join_waiters(timeout: float = WAIT) -> None:
    deadline = time.monotonic() + timeout
    for thread in threading.enumerate():
        if thread.name.startswith("ivy-compile-"):
            thread.join(max(0.0, deadline - time.monotonic()))


@contextmanager
def _queue(**kwargs: Any):
    """Yield ``(manager, harness)`` with the subprocess faked out."""
    harness = _Harness()
    mgr = CompilerManager(staging_dir=None, **kwargs)
    real = cm.log_phase

    def spy(logger, **record):
        harness.records.append(record)
        return real(logger, **record)

    try:
        with (
            patch.object(cm, "multiprocessing") as mp,
            patch.object(cm, "log_phase", side_effect=spy),
        ):
            ctx = mp.get_context.return_value
            ctx.Pipe = harness.pipe
            ctx.Process = harness.process
            try:
                yield mgr, harness
            finally:
                # Unwind every waiter before the patches go away; a start
                # still held at its gate is let through first.
                for channel in list(harness.channels):
                    if channel.start_gate is not None:
                        channel.start_gate.set()
                    channel.finish()
                _join_waiters()
    finally:
        mgr.shutdown()


def _wait_started(harness: _Harness, filepath: str, index: int = -1) -> None:
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        procs = harness.procs_for(filepath)
        if procs and procs[index].channel.started.wait(0.01):
            return
    raise AssertionError(f"{filepath} never started")


def _hold_in_start(
    mgr: CompilerManager, harness: _Harness, got: _Collector, filepath: str
) -> _Channel:
    """Submit *filepath* and leave it inside ``start()``, holding its slot."""
    harness.plan(filepath, start_gate=threading.Event())  # nobody opens it
    mgr.compile_async("type t\n", filepath, got.callback(filepath))
    deadline = time.monotonic() + WAIT
    while not harness.procs_for(filepath) and time.monotonic() < deadline:
        time.sleep(0.01)
    channel = harness.procs_for(filepath)[0].channel
    assert channel.start_entered.wait(WAIT), f"{filepath} never entered start()"
    return channel


def _on_disk(tmp_path, name: str, text: str) -> str:
    """Write *text* to *name* under *tmp_path*; return its path.

    A cache lookup by path reads the file, so a test that looks one up
    compiles a file that exists, holding the text the lookup should match.
    """
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def _as_stored(ir: CompiledModuleIR) -> CompiledModuleIR:
    """Return *ir* as the cache stores it: a delivered copy carries its order."""
    return dataclasses.replace(ir, submission_order=None)


# -- 1. the stall ------------------------------------------------------------


def test_a_stall_fails_the_waiter_once_uncached_and_leaks_no_slot(monkeypatch):
    monkeypatch.setattr(cm, "_OCCUPANT_GRACE_S", STALL_GRACE)
    got = _Collector()
    with _queue(
        timeout=STALL_TIMEOUT, max_concurrent=2, queue_timeout=QUEUE_BUDGET
    ) as (mgr, h):
        for name in ("/w/a.ivy", "/w/b.ivy"):
            # Holds its slot inside start(), past its compile budget.
            _hold_in_start(mgr, h, got, name)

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
    got = _Collector()
    with _queue(
        timeout=STALL_TIMEOUT, max_concurrent=1, queue_timeout=QUEUE_BUDGET
    ) as (mgr, h):
        _hold_in_start(mgr, h, got, "/w/a.ivy")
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
    got = _Collector()
    tail = [f"/w/b{i}.ivy" for i in range(8)]
    with _queue(timeout=10.0, max_concurrent=2, queue_timeout=QUEUE_BUDGET) as (
        mgr,
        h,
    ):
        h.plan("/w/slow.ivy", finish_after=2 * QUEUE_BUDGET)  # live, in budget
        mgr.compile_async("type s\n", "/w/slow.ivy", got.callback("/w/slow.ivy"))
        _wait_started(h, "/w/slow.ivy")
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
    got = _Collector()
    with _queue(timeout=10.0, max_concurrent=2, queue_timeout=QUEUE_BUDGET) as (
        mgr,
        h,
    ):
        for name in ("/w/a.ivy", "/w/b.ivy"):
            h.plan(name, finish_after=2 * QUEUE_BUDGET)
            mgr.compile_async("type t\n", name, got.callback(name))
            _wait_started(h, name)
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
    got = _Collector()
    with _queue(timeout=10.0, max_concurrent=2, queue_timeout=QUEUE_BUDGET) as (
        mgr,
        h,
    ):
        for name in ("/w/a.ivy", "/w/b.ivy"):
            h.plan(name, dead=True, finish_after=2 * QUEUE_BUDGET)
            mgr.compile_async("type t\n", name, got.callback(name))
            _wait_started(h, name)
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
    got = _Collector()
    with _queue(timeout=1.0, max_concurrent=2, queue_timeout=QUEUE_BUDGET) as (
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
    got = _Collector()
    budget = 0.5
    tail = [f"/w/d{i}.ivy" for i in range(16)]
    with _queue(timeout=10.0, max_concurrent=2, queue_timeout=budget) as (mgr, h):
        h.plan("/w/held.ivy", finish_after=2 * budget)
        mgr.compile_async("type h\n", "/w/held.ivy", got.callback("/w/held.ivy"))
        _wait_started(h, "/w/held.ivy")
        for name in tail:
            h.plan(name, finish_after=0.06)
            mgr.compile_async("type t\n", name, got.callback(name))

        results = [got.one(name) for name in tail + ["/w/held.ivy"]]
    assert [ir.cause for ir in results] == [None] * len(results)
    assert "Compiler semaphore timeout" not in h.messages()


# -- 4. crashes are never cached ---------------------------------------------


def test_a_crash_is_delivered_once_and_never_cached(tmp_path):
    a = _on_disk(tmp_path, "a.ivy", "type t\n")
    got = _Collector()
    with _queue(timeout=10.0) as (mgr, h):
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
        _join_waiters()
        assert len(got.of("first")) == 1


@pytest.mark.parametrize(
    "payload",
    [RuntimeError("unpickling failed"), "not an IR"],
    ids=["receive-exception", "non-ir-object"],
)
def test_the_other_crash_shapes_are_not_cached(payload, tmp_path):
    a = _on_disk(tmp_path, "a.ivy", "type t\n")
    got = _Collector()
    with _queue(timeout=10.0) as (mgr, h):
        h.plan(a, finish_after=0.0, payload=payload)
        mgr.compile_async("type t\n", a, got.callback("a"))
        assert got.one("a").cause == "crashed"
        assert mgr.get_cached(a) is None


# -- 5. superseded while running ---------------------------------------------


def test_superseding_a_running_compile_delivers_superseded_not_crashed(
    caplog, tmp_path
):
    a = _on_disk(tmp_path, "a.ivy", "type new\n")
    got = _Collector()
    caplog.set_level(logging.DEBUG, logger=cm.logger.name)
    with _queue(timeout=10.0) as (mgr, h):
        mgr.compile_async("type old\n", a, got.callback("old"))
        _wait_started(h, a)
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
        _join_waiters()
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
    got = _Collector()
    with _queue(timeout=10.0, max_concurrent=1, queue_timeout=5.0) as (mgr, h):
        mgr.compile_async("type h\n", "/w/hold.ivy", got.callback("hold"))
        _wait_started(h, "/w/hold.ivy")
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
    a = _on_disk(tmp_path, "a.ivy", "type new\n")
    got = _Collector()
    gate = threading.Event()
    with _queue(timeout=10.0, max_concurrent=1, queue_timeout=QUEUE_BUDGET) as (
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
        _wait_started(h, a, index=1)
        assert got.of("new") == []
        h.procs_for(a)[1].channel.finish()
        new = got.one("new")
        assert new.success is True
        assert new.cause is None
        assert mgr.get_cached(a) == _as_stored(new)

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
    a = _on_disk(tmp_path, "a.ivy", "type new\n")
    got = _Collector()
    with _queue(timeout=10.0, max_concurrent=1, queue_timeout=QUEUE_BUDGET) as (
        mgr,
        h,
    ):
        h.plan(a, kill_error=OSError("kill refused"))
        mgr.compile_async("type old\n", a, got.callback("old"))
        _wait_started(h, a)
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

        _wait_started(h, a, index=1)
        new_channel.finish()
        new = got.one("new")
        assert new.success is True
        assert mgr.get_cached(a) == _as_stored(new)
    assert "Compiler semaphore timeout" not in h.messages()


# -- 7. one callback per submission ------------------------------------------


def test_a_raising_callback_is_called_once_and_logged(caplog):
    caplog.set_level(logging.WARNING, logger=cm.logger.name)
    calls: List[str] = []
    got = _Collector()

    def explode(ir: CompiledModuleIR) -> None:
        calls.append(threading.current_thread().name)
        raise RuntimeError("callback bug")

    with _queue(timeout=10.0) as (mgr, h):
        h.plan("/w/a.ivy", finish_after=0.0)
        mgr.compile_async("type t\n", "/w/a.ivy", explode)
        _join_waiters()
        assert len(calls) == 1
        assert calls[0].startswith("ivy-compile-")

        h.plan("/w/b.ivy", finish_after=0.0)
        mgr.compile_async("type t\n", "/w/b.ivy", got.callback("b"))
        assert got.one("b").success is True
        _join_waiters()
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
    a = _on_disk(tmp_path, "a.ivy", "type t\n")
    caplog.set_level(logging.DEBUG, logger=cm.logger.name)
    got = _Collector()
    with _queue(timeout=0.1) as (mgr, h):
        mgr.compile_async("type t\n", a, got.callback("a"))
        ir = got.one("a")
        _join_waiters()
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
    a = _on_disk(tmp_path, "a.ivy", "type t\n")
    got = _Collector()
    with _queue(timeout=10.0) as (mgr, h):
        h.plan(a, start_error=OSError("cannot spawn"))
        mgr.compile_async("type t\n", a, got.callback("a"))
        ir = got.one("a")
        _join_waiters()
        assert ir.cause == "crashed"
        assert ir.errors == ("cannot spawn",)
        assert ir.compile_duration == 0.0
        assert len(got.of("a")) == 1
        assert mgr.get_cached(a) is None


# -- 8. the per-submission record --------------------------------------------


def test_submissions_reports_queued_and_running_records():
    got = _Collector()
    with _queue(timeout=10.0, max_concurrent=1, queue_timeout=5.0) as (mgr, h):
        built = time.time()
        mgr.compile_async("type h\n", "/w/hold.ivy", got.callback("hold"))
        _wait_started(h, "/w/hold.ivy")
        mgr.compile_async("type q\n", "/w/q.ivy", got.callback("q"))
        mgr.compile_async("type r\n", "/w/r.ivy", got.callback("r"))

        records = {r["filepath"]: r for r in mgr.submissions()}
        assert set(records) == {"/w/hold.ivy", "/w/q.ivy", "/w/r.ivy"}
        for record in records.values():
            assert set(record) == _RECORD_KEYS
            assert record["staging"] == "source_dir"
            assert built - 5 <= record["last_slot_released_at"] <= time.time()
        stamp = records["/w/q.ivy"]["last_slot_released_at"]

        hold = records["/w/hold.ivy"]
        assert hold["state"] == "running"
        assert hold["position"] == 1
        assert hold["submitted_at"] <= hold["started_at"]
        assert hold["queue_wait_ms"] >= 0.0

        for name, position in (("/w/q.ivy", 1), ("/w/r.ivy", 2)):
            queued = records[name]
            assert queued["state"] == "queued"
            assert queued["position"] == position
            assert queued["started_at"] is None
            assert queued["queue_wait_ms"] is None
            assert built <= queued["submitted_at"] <= time.time()

        h.procs_for("/w/hold.ivy")[0].channel.finish()
        got.one("hold")
        # Whichever queued waiter the semaphore wakes first takes the slot.
        deadline = time.monotonic() + WAIT
        running_now: List[Dict[str, Any]] = []
        while not running_now and time.monotonic() < deadline:
            records = {r["filepath"]: r for r in mgr.submissions()}
            running_now = [r for r in records.values() if r["state"] == "running"]
            time.sleep(0.01)
        assert "/w/hold.ivy" not in records
        (running,) = running_now
        assert running["filepath"] in {"/w/q.ivy", "/w/r.ivy"}
        assert running["started_at"] >= running["submitted_at"]
        assert running["queue_wait_ms"] > 0.0
        assert running["last_slot_released_at"] > stamp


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
    got = _Collector()
    with _queue(timeout=STALL_TIMEOUT, max_concurrent=1, queue_timeout=0.3) as (
        mgr,
        h,
    ):
        _hold_in_start(mgr, h, got, "/w/a.ivy")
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
