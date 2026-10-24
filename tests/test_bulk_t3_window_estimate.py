"""The bulk T3 run's window, stall abort and estimate (Engine Landing 27, Task 2).

Map #9 ticket 30 rulings 2-4 and landing 69 Q1, Q3, Q5, R1, R3: the bounded
submission window, the stall abort, a marked result counted ``stale``, the start
line's estimate and its ``ivy/compilationProgress`` payload, the marker on the
on-save path, and the manager's ``queue_timeout`` wiring.  Where slots matter a
real ``CompilerManager`` runs with its subprocess faked: each submission's pipe
is a ``_Channel`` the test (or a timer) finishes.  A result counts ``stale``
only when its include closure changed while it compiled, or when the manager
withdrew it: re-analysing a file never makes it stale.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest
from test_compile_cache_include_closure import _RecordingGraph

from ivy_lsp.core.adapters.compiler_adapter import CompilerAdapter
from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.adapters.protocols import CompileResult
from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.core.compilation.ir import ActionIR, CompiledModuleIR
from ivy_lsp.core.semantic import analysis_pipeline as ap
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability import LogCategory
from tests.helpers.null_parser import NullParserAdapter

pytestmark = pytest.mark.unit

WAIT = 5.0  # seconds: the bound on every wait in this file
# Seconds: the stall budget of the two stall tests.  Wide enough that all four
# submissions land before the first stall, even under load.
QUEUE_BUDGET = 0.5
STALL_TIMEOUT = 0.1  # seconds: the compile budget of the two stall tests
STALL_GRACE = 0.05  # seconds: _OCCUPANT_GRACE_S in the two stall tests
ESTIMATE_KEYS = {"files", "seconds", "workers", "perFileSeconds", "basis"}


@pytest.fixture(autouse=True)
def _window_of_four(monkeypatch):
    """Every run here keeps at most four submissions outstanding."""
    monkeypatch.setenv("IVY_LSP_COMPILE_BULK_WINDOW", "4")
    reset_config()


# -- the fake subprocess (the pattern of test_compile_queue_manager.py) ------


class _Channel:
    """One submission's subprocess and pipe, as the parent sees them."""

    def __init__(self) -> None:
        self.filepath = ""
        self.started = threading.Event()
        self.ready = threading.Event()
        self.payload: Any = None
        # start() blocks on the gate: a start that hangs holds its slot.
        self.start_gate: Optional[threading.Event] = None
        self.killed = False
        self.finish_after: Optional[float] = None
        self.result: Any = None  # what finish_after delivers (None: a success)
        self.duration = 0.0  # the default success's compile_duration
        self.started_mono: Optional[float] = None
        self.finished_mono: Optional[float] = None

    def finish(self, payload: Any = None) -> None:
        """Make the parent's ``poll`` return; ``recv`` yields *payload*."""
        if payload is None:
            payload = CompiledModuleIR(
                success=True, source_file=self.filepath, compile_duration=self.duration
            )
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
        pass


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
        if self.channel.start_gate is not None:
            assert self.channel.start_gate.wait(WAIT), "start gate never opened"
        self.pid = 1
        self.channel.started_mono = time.monotonic()
        self.channel.started.set()
        if self.channel.finish_after is not None:
            timer = threading.Timer(
                self.channel.finish_after,
                self.channel.finish,
                args=(self.channel.result,),
            )
            timer.daemon = True
            timer.start()

    def is_alive(self) -> bool:
        ch = self.channel
        return ch.started.is_set() and not (ch.killed or ch.ready.is_set())

    def kill(self) -> None:
        # What a killed child leaves on the pipe: end of file.
        self.channel.killed = True
        self.channel.payload = EOFError()
        self.channel.ready.set()

    def join(self, timeout: Optional[float] = None) -> None:
        pass


class _Harness:
    """Hands out channels and records the manager's ``log_phase`` calls."""

    def __init__(self) -> None:
        self.channels: List[_Channel] = []
        self.records: List[Dict[str, Any]] = []
        self.plans: Dict[str, Dict[str, Any]] = {}
        self.default: Dict[str, Any] = {}

    def plan(self, filepath: str, **options: Any) -> None:
        """Set *filepath*'s next submission's options (over ``default``)."""
        self.plans[filepath] = options

    def pipe(self, duplex: bool = False):
        channel = _Channel()
        self.channels.append(channel)
        return _ParentConn(channel), _ChildConn(channel)

    def process(self, target=None, args=(), daemon=None) -> _FakeProcess:
        channel = args[2].channel
        channel.filepath = args[1]
        options = {**self.default, **self.plans.pop(args[1], {})}
        for name, value in options.items():
            setattr(channel, name, value)
        return _FakeProcess(channel)

    def channel_for(self, filepath: str) -> _Channel:
        (channel,) = [ch for ch in self.channels if ch.filepath == filepath]
        return channel

    def started_count(self) -> int:
        return sum(ch.started.is_set() for ch in self.channels)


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


def _release(channel: _Channel) -> None:
    """Let a start held at its gate through, with its result ready."""
    assert channel.start_gate is not None, f"{channel.filepath} has no start gate"
    channel.finish()
    channel.start_gate.set()


def _until(predicate, what: str) -> None:
    deadline = time.monotonic() + WAIT
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"{what} within {WAIT}s")
        time.sleep(0.005)


# -- the pipeline side -------------------------------------------------------


def _write(tmp_path, name: str, content: str = "type cid\n") -> str:
    path = tmp_path / name
    path.write_text(content)
    return str(path)


class _Notifications:
    """Records every notification_callback call; the finals can be awaited."""

    def __init__(self) -> None:
        self.calls: List[SimpleNamespace] = []
        self._cond = threading.Condition()

    def __call__(
        self,
        completed,
        total,
        filepath,
        success,
        *,
        succeeded,
        failed,
        final_counts,
        estimate,
        cache_hits=None,
    ):
        with self._cond:
            self.calls.append(
                SimpleNamespace(
                    completed=completed,
                    total=total,
                    filepath=filepath,
                    success=success,
                    succeeded=succeeded,
                    failed=failed,
                    final_counts=final_counts,
                    estimate=estimate,
                    cache_hits=cache_hits,
                )
            )
            self._cond.notify_all()

    @property
    def finals(self) -> List[SimpleNamespace]:
        with self._cond:
            return [c for c in self.calls if c.final_counts is not None]

    def wait_finals(self, count: int = 1) -> None:
        with self._cond:
            ok = self._cond.wait_for(
                lambda: sum(c.final_counts is not None for c in self.calls) >= count,
                WAIT,
            )
        assert ok, f"{count} final notification(s) did not arrive within {WAIT}s"


def _pipeline(
    manager, notify=None, compiler_adapter=None, graph=None
) -> AnalysisPipeline:
    return AnalysisPipeline(
        model=SemanticModel(),
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=compiler_adapter or NullCompilerAdapter(),
        compiler_manager=manager,
        graph_provider=lambda: graph,
        notification_callback=notify,
    )


class _Submitter:
    """Runs ``run_bulk_tier3`` on its own thread, as both callers do."""

    def __init__(self, pipeline: AnalysisPipeline, files: List[str]) -> None:
        self.cancel = threading.Event()
        self.errors: List[BaseException] = []
        self.thread = threading.Thread(
            target=self._run, args=(pipeline, files), name="bulk-submitter"
        )
        self.thread.daemon = True
        self.thread.start()

    def _run(self, pipeline: AnalysisPipeline, files: List[str]) -> None:
        try:
            pipeline.run_bulk_tier3(files, cancel_event=self.cancel)
        except BaseException as exc:  # reported by join()
            self.errors.append(exc)

    def join(self, timeout: float = WAIT) -> None:
        """Wait for submission to end; a run still submitting fails the test."""
        self.thread.join(timeout)
        if self.thread.is_alive():
            self.cancel.set()
            self.thread.join(WAIT)
            pytest.fail(f"run_bulk_tier3 was still submitting after {timeout}s")
        assert self.errors == []


def _run_bulk(pipeline: AnalysisPipeline, files: List[str]) -> None:
    _Submitter(pipeline, files).join()


@contextmanager
def _bulk_records():
    """Collect every ``compile_bulk`` record ``log_phase`` receives."""
    records: List[Dict[str, Any]] = []
    real = ap.log_phase

    def spy(logger, **kwargs):
        if kwargs.get("phase") == "compile_bulk":
            records.append(kwargs)
        return real(logger, **kwargs)

    with patch.object(ap, "log_phase", side_effect=spy):
        yield records


def _started(records) -> List[Dict[str, Any]]:
    return [
        r for r in records if r["message"].startswith("Bulk T3 compilation started")
    ]


def _finished(records) -> List[Dict[str, Any]]:
    return [
        r for r in records if r["message"].startswith("Bulk T3 compilation finished")
    ]


class _Outstanding:
    """Wraps a manager and counts the submissions not yet delivered."""

    def __init__(self, manager: CompilerManager) -> None:
        self._manager = manager
        self._lock = threading.Lock()
        self.now = 0
        self.peak = 0
        self.total = 0

    def compile_async(self, source, filepath, callback):
        with self._lock:
            self.now += 1
            self.total += 1
            self.peak = max(self.peak, self.now)

        def delivered(ir):
            # Down before the pipeline counts it, so a refill never reads high.
            with self._lock:
                self.now -= 1
            callback(ir)

        self._manager.compile_async(source, filepath, delivered)

    def __getattr__(self, name):
        return getattr(self._manager, name)


class _HeldManager:
    """Holds every callback until the test delivers it; it has no slots."""

    def __init__(self, workers: int = 1) -> None:
        self.held: List[tuple] = []
        self.workers = workers

    def compile_async(self, source, filepath, callback):
        self.held.append((filepath, callback))

    def deliver(self, index: int, ir: CompiledModuleIR) -> None:
        self.held[index][1](ir)

    def get_cached(self, filepath):
        return None

    def cached_count(self, filepaths):
        return sum(1 for f in filepaths if self.get_cached(f) is not None)

    def get_stats(self):
        return {"maxConcurrent": self.workers}


# -- 1. the window (30 r2) ---------------------------------------------------


def test_the_window_keeps_four_outstanding_and_the_slots_warm(tmp_path):
    files = [_write(tmp_path, f"w{i}.ivy") for i in range(10)]
    notes = _Notifications()
    with _queue(max_concurrent=2) as (mgr, h):
        h.default = {"finish_after": 0.05}
        counted = _Outstanding(mgr)
        pipeline = _pipeline(counted, notes)
        with _bulk_records() as records:
            _run_bulk(pipeline, files)
            notes.wait_finals()
        starts = sorted(ch.started_mono for ch in h.channels)
        finishes = sorted(ch.finished_mono for ch in h.channels)

    # Never more than window = 4 outstanding, and the window was filled.
    assert counted.peak == 4
    assert counted.total == 10
    # Two slots: the k-th start takes the slot the (k-2)-th finish freed.  It
    # follows that release at once, because a submission was already queued.
    gaps = [starts[k] - finishes[k - 2] for k in range(2, len(starts))]
    assert max(gaps) < 0.25, gaps
    (rec,) = _finished(records)
    assert (rec["data"]["succeeded"], rec["data"]["attempted"]) == (10, 10)
    assert rec["data"]["aborted"] is None


def test_a_cancel_while_the_window_is_full_is_seen_within_the_poll(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("IVY_LSP_COMPILE_BULK_WINDOW", "1")
    reset_config()
    files = [_write(tmp_path, f"c{i}.ivy") for i in range(3)]
    manager = _HeldManager()
    notes = _Notifications()
    pipeline = _pipeline(manager, notes)
    with _bulk_records() as records:
        submitter = _Submitter(pipeline, files)
        _until(lambda: len(manager.held) == 1, "the first file was not submitted")
        submitter.cancel.set()
        cancelled_at = time.monotonic()
        submitter.join()
        seen_after = time.monotonic() - cancelled_at
        assert pipeline.get_pipeline_state()["bulkCompileCancelled"] is True
        assert notes.finals == []
        manager.deliver(0, CompiledModuleIR(success=True, source_file=files[0]))

    # The wait re-checks the cancel every 0.5 s at most.
    assert seen_after < 1.5
    (rec,) = _finished(records)
    assert (rec["data"]["attempted"], rec["data"]["cancelled"]) == (1, True)
    assert rec["data"]["aborted"] is None
    assert len(notes.finals) == 1


# -- 2. the stall abort (30 r2) ----------------------------------------------


def test_a_stall_aborts_the_run_and_the_window_drains(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "_OCCUPANT_GRACE_S", STALL_GRACE)
    files = [_write(tmp_path, f"s{i}.ivy") for i in range(10)]
    notes = _Notifications()
    with _queue(
        max_concurrent=2, timeout=STALL_TIMEOUT, queue_timeout=QUEUE_BUDGET
    ) as (mgr, h):
        for held in files[:2]:
            # Holds its slot inside start(), past its compile budget.
            h.plan(held, start_gate=threading.Event())
        pipeline = _pipeline(mgr, notes)
        with _bulk_records() as records:
            # Submission ends on the abort, with two compiles still holding
            # their slots (69 P2: nothing here frees a stuck occupant).
            _run_bulk(pipeline, files)
            # The first stall alone aborts the run; each queued waiter stalls
            # on its own clock, so both must have stalled before a slot is
            # freed, or the second would take it.
            _until(
                lambda: pipeline.get_pipeline_state()["bulkCompileCompleted"] == 2,
                "the two queued files did not stall",
            )
            assert notes.finals == []
            assert pipeline.get_pipeline_state()["bulkCompileRunning"] is True
            for held in files[:2]:
                _release(h.channel_for(held))
            notes.wait_finals()
        submitted = len(h.channels)

    assert submitted == 4
    (rec,) = _finished(records)
    data = rec["data"]
    assert data["aborted"] == "queue stalled"
    assert data["cancelled"] is False
    assert (data["attempted"], data["total"]) == (4, 10)
    assert (data["succeeded"], data["by_cause"]) == (2, {"queue_timeout": 2})
    assert rec["message"] == (
        "Bulk T3 compilation finished: 2 ok, 2 failed (queue_timeout 2) of 4 of 10 "
        f"attempted (cache_hits 0) in {data['duration_s']} s, aborted: queue stalled"
    )
    assert len(notes.finals) == 1
    state = pipeline.get_pipeline_state()
    assert state["bulkCompileRunning"] is False
    assert state["bulkCompileCancelled"] is False


def test_a_stall_seen_only_in_the_final_drain_aborts_nothing(tmp_path, monkeypatch):
    # R-13: the abort is recorded only when it stops a submission.
    monkeypatch.setattr(cm, "_OCCUPANT_GRACE_S", STALL_GRACE)
    files = [_write(tmp_path, f"d{i}.ivy") for i in range(4)]
    notes = _Notifications()
    with _queue(
        max_concurrent=2, timeout=STALL_TIMEOUT, queue_timeout=QUEUE_BUDGET
    ) as (mgr, h):
        for held in files[:2]:
            # Holds its slot inside start(), past its compile budget.
            h.plan(held, start_gate=threading.Event())
        pipeline = _pipeline(mgr, notes)
        with _bulk_records() as records:
            # The window holds all four: submission ends before the stall.
            _run_bulk(pipeline, files)
            _until(
                lambda: pipeline.get_pipeline_state()["bulkCompileCompleted"] == 2,
                "the two queued files did not stall",
            )
            for held in files[:2]:
                _release(h.channel_for(held))
            notes.wait_finals()

    (rec,) = _finished(records)
    data = rec["data"]
    assert data["by_cause"] == {"queue_timeout": 2}
    assert (data["attempted"], data["total"]) == (4, 4)
    assert data["aborted"] is None
    assert rec["message"] == (
        "Bulk T3 compilation finished: 2 ok, 2 failed (queue_timeout 2) of 4 "
        f"attempted (cache_hits 0) in {data['duration_s']} s"
    )


def test_a_stalled_result_counted_stale_still_aborts_the_run(tmp_path, monkeypatch):
    # The count reads stale (its include closure changed while it waited),
    # the abort reads the result's own queue_timeout.
    monkeypatch.setenv("IVY_LSP_COMPILE_BULK_WINDOW", "1")
    reset_config()
    first, second = (_write(tmp_path, n) for n in ("g0.ivy", "g1.ivy"))
    manager = _HeldManager()
    notes = _Notifications()
    pipeline = _pipeline(manager, notes)
    with _bulk_records() as records:
        submitter = _Submitter(pipeline, [first, second])
        _until(lambda: len(manager.held) == 1, "the first file was not submitted")
        manager.deliver(
            0,
            CompiledModuleIR(
                source_file=first,
                errors=("Compilation queue stalled",),
                cause="queue_timeout",
                closure_changed=True,
            ),
        )
        submitter.join()

    assert [filepath for filepath, _ in manager.held] == [first]
    (rec,) = _finished(records)
    data = rec["data"]
    assert data["by_cause"] == {"stale": 1}
    assert (data["attempted"], data["total"]) == (1, 2)
    assert data["aborted"] == "queue stalled"
    assert len(notes.finals) == 1


# -- 3. a superseded result counts stale (69 Q3) ------------------------------


def test_a_result_superseded_by_a_redirected_save_counts_stale(tmp_path, caplog):
    test_file = _write(tmp_path, "t.ivy")
    notes = _Notifications()
    with _queue(max_concurrent=2) as (mgr, h):
        pipeline = _pipeline(mgr, notes)
        with (
            caplog.at_level(logging.DEBUG, logger=ap.logger.name),
            _bulk_records() as records,
        ):
            _run_bulk(pipeline, [test_file])
            _until(lambda: h.started_count() == 1, "the bulk compile never started")
            # A save redirected to the enclosing test: the same path, a new
            # source, and no Tier 1 on the test.
            mgr.compile_async("type edited\n", test_file, lambda ir: None)
            notes.wait_finals()

    (rec,) = _finished(records)
    assert rec["data"]["by_cause"] == {"stale": 1}
    assert rec["data"]["failed"] == 1
    assert any(
        r.levelno == logging.DEBUG
        and "superseded" in r.getMessage()
        and test_file in r.getMessage()
        for r in caplog.records
    )


# -- 4. the estimate (30 r3; 69 Q1, Q5, R3) ----------------------------------


def test_the_first_run_estimates_from_the_seed(tmp_path):
    files = [_write(tmp_path, f"e{i}.ivy") for i in range(4)]
    notes = _Notifications()
    with _queue(max_concurrent=2) as (mgr, h):
        h.default = {"finish_after": 0.0}
        with _bulk_records() as records:
            _run_bulk(_pipeline(mgr, notes), files)
            notes.wait_finals()

    (start,) = _started(records)
    assert records.index(start) == 0
    assert start["message"] == (
        "Bulk T3 compilation started: 4 files, est. 6 s at 2 workers × 3.0 s"
    )
    assert start["data"] == {
        "files": 4,
        "cached": 0,
        "estimate_s": 6,
        "workers": 2,
        "per_file_s": 3.0,
        "basis": "seed",
    }
    assert (start["category"], start["level"]) == (LogCategory.MILESTONE, logging.INFO)
    # Every notification carries the same estimate.
    assert notes.calls
    assert all(
        c.estimate
        == {
            "files": 4,
            "seconds": 6,
            "workers": 2,
            "perFileSeconds": 3.0,
            "basis": "seed",
        }
        for c in notes.calls
    )


def test_the_next_run_uses_the_mean_of_the_real_compiles(tmp_path):
    ok, err, crash = (_write(tmp_path, n) for n in ("ok.ivy", "err.ivy", "x.ivy"))
    fresh = [_write(tmp_path, f"n{i}.ivy") for i in range(4)]
    later = _write(tmp_path, "later.ivy")
    with _queue(max_concurrent=2, timeout=10.0) as (mgr, h):
        notes = _Notifications()
        pipeline = _pipeline(mgr, notes)
        with _bulk_records() as records:
            # Run 1: a success (2 s) and a compile error (5 s) are real
            # compiles; a crash (whose duration is the manager's 10 s budget)
            # is not.
            h.plan(ok, finish_after=0.0, duration=2.0)
            h.plan(
                err,
                finish_after=0.0,
                result=CompiledModuleIR.empty(err, errors=["boom"], duration=5.0),
            )
            h.plan(crash, finish_after=0.0, result=EOFError())
            _run_bulk(pipeline, [ok, err, crash])
            notes.wait_finals(1)

            # Run 2: ok and err come from the cache (and carry 2 s and 5 s
            # again); the four fresh files compile for 1 s each.
            for name in fresh:
                h.plan(name, finish_after=0.0, duration=1.0)
            _run_bulk(pipeline, [ok, err] + fresh)
            notes.wait_finals(2)

            # Run 3: every file from the cache -- no real compile.
            _run_bulk(pipeline, fresh[:2])
            notes.wait_finals(3)

            # Run 4 reads the mean run 3 left.
            h.plan(later, finish_after=0.0, duration=1.0)
            _run_bulk(pipeline, [later])
            notes.wait_finals(4)

    first, second, third, fourth = (r["data"] for r in _started(records))
    assert (first["per_file_s"], first["basis"]) == (3.0, "seed")
    # (2 + 5) / 2: the crash's 10 s is not a sample.
    assert second == {
        "files": 6,
        "cached": 2,
        "estimate_s": 7,
        "workers": 2,
        "per_file_s": 3.5,
        "basis": "measured",
    }
    assert _started(records)[1]["message"] == (
        "Bulk T3 compilation started: 6 files (2 cached), "
        "est. 7 s at 2 workers × 3.5 s"
    )
    # Only the four fresh compiles (1 s each): the cache-served 2 s and 5 s
    # are not samples.
    assert (third["per_file_s"], third["basis"]) == (1.0, "measured")
    assert (third["cached"], third["estimate_s"]) == (2, 0)
    # Run 3 had no real compile, so the mean is untouched.
    assert (fourth["per_file_s"], fourth["basis"]) == (1.0, "measured")
    second_run = [c for c in notes.calls if c.total == 6]
    assert second_run
    assert all(
        c.estimate
        == {
            "files": 4,
            "seconds": 7,
            "workers": 2,
            "perFileSeconds": 3.5,
            "basis": "measured",
        }
        for c in second_run
    )


def test_a_stored_mean_of_zero_is_measured_not_the_seed(tmp_path):
    # R-10: per_file_s and basis read the same `is not None` test.
    test_file = _write(tmp_path, "z.ivy")
    manager = _HeldManager(workers=2)
    pipeline = _pipeline(manager)
    pipeline._compile_mean_s = 0.0
    with _bulk_records() as records:
        _run_bulk(pipeline, [test_file])
        manager.deliver(0, CompiledModuleIR(success=True, source_file=test_file))

    (start,) = _started(records)
    assert start["message"] == (
        "Bulk T3 compilation started: 1 file, est. 0 s at 2 workers × 0.0 s"
    )
    assert (start["data"]["per_file_s"], start["data"]["basis"]) == (0.0, "measured")


# -- 5. an on-save compile during the bulk run (30 r5) -----------------------


def test_an_on_save_compile_mid_run_waits_at_most_the_window(tmp_path):
    cost = 0.1  # seconds per bulk compile
    files = [_write(tmp_path, f"b{i:02}.ivy") for i in range(30)]
    on_save = _write(tmp_path, "on_save.ivy")
    notes = _Notifications()
    with _queue(max_concurrent=2) as (mgr, h):
        h.default = {"finish_after": cost}
        submitter = _Submitter(_pipeline(mgr, notes), files)
        _until(lambda: h.started_count() >= 4, "four bulk compiles never started")
        saved = threading.Event()
        mgr.compile_async("type saved\n", on_save, lambda ir: saved.set())
        assert saved.wait(WAIT), "the on-save compile was never delivered"
        (acquired,) = [
            r
            for r in h.records
            if r["message"] == "Compiler semaphore acquired"
            and r["data"]["filepath"] == on_save
        ]
        # At most the window's worth of compiles ahead of it (the fan-out
        # would queue it behind the other twenty-odd files: about 1.2 s).
        assert acquired["data"]["wait_ms"] / 1000 <= 4 * cost + 0.3
        submitter.join(WAIT * 2)
        notes.wait_finals()


# -- 6. the estimate reaches the payload (69 R3) -----------------------------


def _server():
    from ivy_lsp.lsp.server import IvyLanguageServer

    server = IvyLanguageServer.__new__(IvyLanguageServer)
    server.protocol = MagicMock()
    server._shutdown_event = threading.Event()
    server._indexer = None
    return server


def _sent(server, method: str) -> List[Dict[str, Any]]:
    return [
        c.args[1] for c in server.protocol.notify.call_args_list if c.args[0] == method
    ]


def test_the_estimate_rides_the_compilation_progress_payload():
    estimate = {
        "files": 236,
        "seconds": 354,
        "workers": 2,
        "perFileSeconds": 3.0,
        "basis": "seed",
    }
    server = _server()
    server._send_compilation_progress(
        2,
        238,
        "/w/t.ivy",
        True,
        succeeded=2,
        failed=0,
        cache_hits=0,
        final_counts=None,
        estimate=estimate,
    )
    server._send_compilation_progress(
        3,
        238,
        "/w/u.ivy",
        True,
        succeeded=3,
        failed=0,
        cache_hits=0,
        final_counts=None,
    )

    with_estimate, without = _sent(server, "ivy/compilationProgress")
    assert with_estimate["estimate"] == estimate
    assert "estimate" not in without


def test_the_pipeline_hands_the_estimate_to_the_lsp_payload(tmp_path):
    files = [_write(tmp_path, f"p{i}.ivy") for i in range(3)]
    server = _server()
    with _queue(max_concurrent=2) as (mgr, h):
        h.default = {"finish_after": 0.0}
        notes = _Notifications()

        def both(*args, **kwargs):
            server._send_compilation_progress(*args, **kwargs)
            notes(*args, **kwargs)

        _run_bulk(_pipeline(mgr, both), files)
        notes.wait_finals()

    payloads = _sent(server, "ivy/compilationProgress")
    assert payloads
    for payload in payloads:
        assert set(payload["estimate"]) == ESTIMATE_KEYS
        assert payload["estimate"]["files"] == 3


# -- 7. the renderers, as units ----------------------------------------------


@pytest.mark.parametrize(
    "files, workers, per_file_s, text",
    [
        (238, 2, 3.0, "est. 357 s at 2 workers × 3.0 s"),
        (226, 2, 3.0, "est. 339 s at 2 workers × 3.0 s"),
        (5, 1, 2.0, "est. 10 s at 1 worker × 2.0 s"),
        (0, 4, 1.25, "est. 0 s at 4 workers × 1.2 s"),
    ],
)
def test_format_estimate(files, workers, per_file_s, text):
    assert ap.format_estimate(files, workers, per_file_s) == text


def _summary(**overrides) -> Dict[str, Any]:
    data = {
        "attempted": 42,
        "succeeded": 38,
        "failed": 4,
        "cache_hits": 0,
        "by_cause": {"queue_timeout": 4},
        "duration_s": 71.2,
        "cancelled": False,
        "total": 238,
        "stale_final": False,
        "aborted": "queue stalled",
    }
    data.update(overrides)
    return data


def test_render_appends_the_abort_reason():
    assert ap.render_bulk_t3_summary(_summary()) == (
        "Bulk T3 compilation finished: 38 ok, 4 failed (queue_timeout 4) of 42 of "
        "238 attempted (cache_hits 0) in 71.2 s, aborted: queue stalled"
    )


def test_render_without_an_abort_has_no_clause():
    assert ap.render_bulk_t3_summary(_summary(aborted=None)) == (
        "Bulk T3 compilation finished: 38 ok, 4 failed (queue_timeout 4) of 42 of "
        "238 attempted (cache_hits 0) in 71.2 s"
    )


# -- 8. the marker on the on-save path (30 r4; 69 Q3) ------------------------


class _OneResult:
    """A manager whose every compile delivers *make(filepath)* at once."""

    def __init__(self, make) -> None:
        self.make = make

    def compile_async(self, source, filepath, callback):
        callback(self.make(filepath))

    def get_cached(self, filepath):
        return None

    def cached_count(self, filepaths):
        return sum(1 for f in filepaths if self.get_cached(f) is not None)


def _superseded(filepath: str) -> CompiledModuleIR:
    return CompiledModuleIR.empty(
        filepath,
        errors=["Compilation superseded by a newer submission"],
        marker="superseded",
    )


def test_compile_result_carries_no_marker_by_default():
    assert CompileResult().marker is None


@pytest.mark.parametrize(
    "make, marker",
    [
        (_superseded, "superseded"),
        (lambda fp: CompiledModuleIR.empty(fp, errors=["x"], cause="crashed"), None),
    ],
    ids=["superseded", "unmarked-failure"],
)
def test_the_adapter_passes_the_marker_to_its_compile_result(make, marker):
    results: List[CompileResult] = []
    CompilerAdapter(_OneResult(make)).compile_background(
        "type t\n", "/w/t.ivy", callback=results.append
    )
    (result,) = results
    assert result.success is False
    assert result.marker == marker


def test_an_on_save_superseded_compile_records_its_marker():
    manager = _OneResult(_superseded)
    pipeline = _pipeline(None, compiler_adapter=CompilerAdapter(manager))
    pipeline.run_tier3_background("type t\n", "/w/t.ivy")

    (row,) = pipeline.get_tier3_file_results()
    assert (row["file"], row["success"], row["marker"]) == (
        "/w/t.ivy",
        False,
        "superseded",
    )
    assert "superseded" in row["error"]


def test_an_unmarked_on_save_result_records_no_marker():
    ok = _OneResult(lambda fp: CompiledModuleIR(success=True, source_file=fp))
    pipeline = _pipeline(None, compiler_adapter=CompilerAdapter(ok))
    pipeline.run_tier3_background("type t\n", "/w/t.ivy")

    (row,) = pipeline.get_tier3_file_results()
    assert (row["success"], row["marker"]) == (True, None)


# -- 9. the LSP wires queue_timeout into its manager (69 R1) -----------------


def test_the_lsp_builds_its_manager_with_the_configured_queue_timeout(monkeypatch):
    monkeypatch.setenv("IVY_LSP_COMPILE_QUEUE_TIMEOUT", "7.5")
    reset_config()
    from ivy_lsp.lsp.server import IvyLanguageServer

    server = IvyLanguageServer.__new__(IvyLanguageServer)
    server._semantic_model = None
    server._full_mode = True
    server._indexer = None
    server._parser = MagicMock()
    server._compiler_manager = None
    server.window_show_message = MagicMock()
    with (
        patch("ivy_lsp.core.compilation.compiler_manager.CompilerManager") as made,
        patch("ivy_lsp.core.adapters.ast_enrichment_adapter.AstEnrichmentAdapter"),
        patch("ivy_lsp.core.adapters.compiler_adapter.CompilerAdapter"),
    ):
        server._setup_analysis_pipeline()

    made.assert_called_once()
    assert made.call_args.kwargs["queue_timeout"] == 7.5


# -- 10. cache hits and the outstanding submissions --------------------------


def _completions(harness: _Harness) -> List[str]:
    """The files of every ``Compilation completed`` record the manager logged."""
    return [
        r["data"]["filepath"]
        for r in harness.records
        if r["message"].startswith("Compilation completed")
    ]


def test_a_fresh_manager_compiles_every_file_once_and_hits_no_cache(tmp_path):
    files = [_write(tmp_path, f"f{i}.ivy", f"type t{i}\n") for i in range(5)]
    notes = _Notifications()
    with _queue(max_concurrent=2) as (mgr, h):
        h.default = {"finish_after": 0.0}
        with _bulk_records() as records:
            _run_bulk(_pipeline(mgr, notes), files)
            notes.wait_finals()
        compiled = _completions(h)

    assert sorted(compiled) == sorted(files)
    (rec,) = _finished(records)
    n = len(files)
    assert rec["data"]["cache_hits"] == 0
    assert rec["message"] == (
        f"Bulk T3 compilation finished: {n} ok, 0 failed of {n} attempted "
        f"(cache_hits 0) in {rec['data']['duration_s']} s"
    )


def test_a_run_inside_the_cache_ttl_is_served_from_the_cache(tmp_path):
    files = [_write(tmp_path, f"r{i}.ivy", f"type t{i}\n") for i in range(5)]
    notes = _Notifications()
    with _queue(max_concurrent=2) as (mgr, h):
        h.default = {"finish_after": 0.0}
        pipeline = _pipeline(mgr, notes)
        _run_bulk(pipeline, files)
        notes.wait_finals(1)
        compiled_by_the_first_run = len(_completions(h))
        with _bulk_records() as records:
            _run_bulk(pipeline, files)
            notes.wait_finals(2)
        compiled = len(_completions(h))

    n = len(files)
    # The second run starts no compile: every result is the cache's.
    assert compiled == compiled_by_the_first_run == n
    (rec,) = _finished(records)
    assert rec["data"]["cache_hits"] == n
    assert rec["message"] == (
        f"Bulk T3 compilation finished: {n} ok, 0 failed of {n} attempted "
        f"(cache_hits {n}) in {rec['data']['duration_s']} s"
    )


def test_a_cached_compile_error_is_a_cache_hit_and_a_failure(tmp_path):
    ok, err = _write(tmp_path, "ok.ivy"), _write(tmp_path, "err.ivy", "type e\n")
    notes = _Notifications()
    with _queue(max_concurrent=2) as (mgr, h):
        h.default = {"finish_after": 0.0}
        # The child's failed result; the manager caches it as a compile_error.
        h.plan(err, result=CompiledModuleIR.empty(err, errors=["boom"]))
        pipeline = _pipeline(mgr, notes)
        with _bulk_records() as records:
            _run_bulk(pipeline, [ok, err])
            notes.wait_finals(1)
            _run_bulk(pipeline, [ok, err])
            notes.wait_finals(2)
        compiled = _completions(h)

    assert sorted(compiled) == sorted([ok, err])
    first, second = _finished(records)
    assert (first["data"]["cache_hits"], first["data"]["by_cause"]) == (
        0,
        {"compile_error": 1},
    )
    assert second["data"]["cache_hits"] == 2
    assert (second["data"]["succeeded"], second["data"]["failed"]) == (1, 1)
    assert second["data"]["by_cause"] == {"compile_error": 1}
    assert second["message"] == (
        "Bulk T3 compilation finished: 1 ok, 1 failed (compile_error 1) of 2 "
        f"attempted (cache_hits 2) in {second['data']['duration_s']} s"
    )


def test_cache_hits_ride_every_compilation_progress_payload(tmp_path):
    files = [_write(tmp_path, f"h{i}.ivy", f"type t{i}\n") for i in range(3)]
    server = _server()
    notes = _Notifications()

    def both(*args, **kwargs):
        server._send_compilation_progress(*args, **kwargs)
        notes(*args, **kwargs)

    with _queue(max_concurrent=2) as (mgr, h):
        h.default = {"finish_after": 0.0}
        pipeline = _pipeline(mgr, both)
        _run_bulk(pipeline, files)
        notes.wait_finals(1)
        _run_bulk(pipeline, files)
        notes.wait_finals(2)

    payloads = _sent(server, "ivy/compilationProgress")
    assert payloads
    assert all("cacheHits" in payload for payload in payloads)
    # Each run's final carries its count: none for the first, all for the second.
    assert [c.cache_hits for c in notes.finals] == [0, len(files)]


def test_tier3_pending_counts_the_outstanding_bulk_submissions(tmp_path):
    files = [_write(tmp_path, f"q{i}.ivy") for i in range(6)]
    manager = _HeldManager()
    notes = _Notifications()
    pipeline = _pipeline(manager, notes)

    def pending() -> int:
        return pipeline.get_pipeline_state()["tier3Pending"]

    assert pending() == 0
    submitter = _Submitter(pipeline, files)
    _until(lambda: pending() == 4, "tier3Pending never reached the window")
    # The window is full: nothing more is submitted until a result arrives.
    assert len(manager.held) == 4
    for index, test_file in enumerate(files):
        _until(
            lambda i=index: len(manager.held) > i, f"{test_file} was never submitted"
        )
        manager.deliver(index, CompiledModuleIR(success=True, source_file=test_file))
    submitter.join()
    notes.wait_finals()

    assert pending() == 0


# -- 11. stale only when the include closure changed -------------------------


def _compiled(filepath: str, **fields: Any) -> CompiledModuleIR:
    """A success whose one action is named after *filepath*'s base name."""
    action = os.path.basename(filepath)
    return CompiledModuleIR(
        success=True,
        source_file=filepath,
        actions={action: ActionIR(name=action)},
        **fields,
    )


@pytest.mark.parametrize("ttl", [600.0, 0.0], ids=["caching", "zero-ttl"])
def test_an_include_edited_while_the_bulk_run_compiles_counts_stale(tmp_path, ttl):
    _write(tmp_path, "lib.ivy", "#lang ivy1.7\ntype l\n")
    top = _write(tmp_path, "top.ivy", "#lang ivy1.7\ninclude lib\ntype t\n")
    graph = _RecordingGraph()
    notes = _Notifications()
    with _queue(max_concurrent=2, cache_ttl=ttl) as (mgr, h):
        h.plan(top, payload=_compiled(top))
        pipeline = _pipeline(mgr, notes, graph=graph)
        with _bulk_records() as records:
            _run_bulk(pipeline, [top])
            _until(lambda: h.started_count() == 1, "the bulk compile never started")
            _write(tmp_path, "lib.ivy", "#lang ivy1.7\ntype l\ntype m\n")
            h.channel_for(top).finish()
            notes.wait_finals()

    (rec,) = _finished(records)
    assert (rec["data"]["succeeded"], rec["data"]["by_cause"]) == (0, {"stale": 1})
    assert graph.actions == {}


def test_a_tier_1_run_during_a_compile_keeps_its_compile_error(tmp_path):
    # A fresh start runs Tier 1 on an entry point whose parse failed while the
    # bulk run compiles it, on the text the compile read.
    test_file = _write(tmp_path, "p.ivy")
    manager = _HeldManager()
    pipeline = _pipeline(manager)
    with _bulk_records() as records:
        _run_bulk(pipeline, [test_file])
        pipeline.run_tier1("type cid\n", test_file)
        manager.deliver(
            0, CompiledModuleIR.empty(test_file, errors=["boom"], cause="compile_error")
        )

    (rec,) = _finished(records)
    assert rec["data"]["by_cause"] == {"compile_error": 1}


@pytest.mark.parametrize("clear", ["reset_tracking", "invalidate_files"])
def test_a_start_that_re_analyses_the_first_window_loses_no_result(tmp_path, clear):
    # A start from a stored model clears its entry points' tracking, and the
    # bulk analysis runs Tier 1 on each again while the first window compiles.
    files = [_write(tmp_path, f"m{i}.ivy") for i in range(4)]
    manager = _HeldManager()
    graph = _RecordingGraph()
    pipeline = _pipeline(manager, graph=graph)
    pipeline.mark_files_analyzed(set(files))

    def analysed() -> int:
        return pipeline.get_pipeline_state()["tier1FileCount"]

    with _bulk_records() as records:
        _run_bulk(pipeline, files)
        assert len(manager.held) == 4
        if clear == "reset_tracking":
            pipeline.reset_tracking()
        else:
            pipeline.invalidate_files(set(files))
        assert analysed() == 0
        pipeline.run_bulk_t1_t2(files)
        assert analysed() == 4
        for index, test_file in enumerate(files):
            manager.deliver(index, _compiled(test_file))

    (rec,) = _finished(records)
    assert (rec["data"]["succeeded"], rec["data"]["by_cause"]) == (4, {})
    assert set(graph.actions) == {"/" + os.path.basename(f) for f in files}


def test_an_unchanged_analysis_during_its_compile_keeps_the_result(tmp_path):
    # An open whose unchanged check fails analyses the same text again.
    test_file = _write(tmp_path, "o.ivy")
    manager = _HeldManager()
    graph = _RecordingGraph()
    pipeline = _pipeline(manager, graph=graph)
    with _bulk_records() as records:
        _run_bulk(pipeline, [test_file])
        pipeline.analyze("type cid\n", test_file, "change")
        manager.deliver(0, _compiled(test_file))

    (rec,) = _finished(records)
    assert (rec["data"]["succeeded"], rec["data"]["by_cause"]) == (1, {})
    assert set(graph.actions) == {"/o.ivy"}


def test_a_result_whose_closure_changed_counts_stale_and_in_the_mean(tmp_path, caplog):
    changed, later = _write(tmp_path, "c.ivy"), _write(tmp_path, "later.ivy")
    manager = _HeldManager()
    graph = _RecordingGraph()
    pipeline = _pipeline(manager, graph=graph)
    with (
        caplog.at_level(logging.DEBUG, logger=ap.logger.name),
        _bulk_records() as records,
    ):
        _run_bulk(pipeline, [changed])
        manager.deliver(
            0, _compiled(changed, compile_duration=2.0, closure_changed=True)
        )
        _run_bulk(pipeline, [later])
        manager.deliver(1, _compiled(later))

    first, _ = _finished(records)
    assert (first["data"]["succeeded"], first["data"]["by_cause"]) == (
        0,
        {"stale": 1},
    )
    assert set(graph.actions) == {"/later.ivy"}
    # It ran to completion, so the next run's estimate measures from it.
    second_start = _started(records)[1]["data"]
    assert (second_start["per_file_s"], second_start["basis"]) == (2.0, "measured")
    assert any(
        r.levelno == logging.DEBUG
        and changed in r.getMessage()
        and "changed while it compiled" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.parametrize("changed", [False, True], ids=["unchanged", "changed"])
def test_a_withdrawn_result_counts_stale_and_stays_out_of_the_mean(tmp_path, changed):
    ok, withdrawn, later = (
        _write(tmp_path, n) for n in ("ok.ivy", "w.ivy", "later.ivy")
    )
    marked = CompiledModuleIR.empty(
        withdrawn,
        errors=["Compilation superseded by a newer submission"],
        duration=7.0,
        marker="superseded",
    )
    if changed:
        marked = dataclasses.replace(marked, closure_changed=True)
    manager = _HeldManager()
    pipeline = _pipeline(manager)
    with _bulk_records() as records:
        _run_bulk(pipeline, [ok, withdrawn])
        manager.deliver(0, _compiled(ok, compile_duration=1.0))
        manager.deliver(1, marked)
        _run_bulk(pipeline, [later])
        manager.deliver(2, _compiled(later))

    first, _ = _finished(records)
    assert (first["data"]["succeeded"], first["data"]["by_cause"]) == (
        1,
        {"stale": 1},
    )
    # Only the real compile's 1 s is a sample: (1 + 7) / 2 would read 4.0.
    second_start = _started(records)[1]["data"]
    assert (second_start["per_file_s"], second_start["basis"]) == (1.0, "measured")


def test_a_cache_hit_on_a_file_the_bulk_run_compiles_withdraws_its_result(tmp_path):
    new, old = "type new\n", "type old\n"
    test_file = _write(tmp_path, "h.ivy", new)
    notes = _Notifications()
    hits: List[CompiledModuleIR] = []
    with _queue(max_concurrent=2) as (mgr, h):
        h.plan(test_file, finish_after=0.0)
        assert mgr.compile_sync(new, test_file).success is True
        _write(tmp_path, "h.ivy", old)
        pipeline = _pipeline(mgr, notes)
        with _bulk_records() as records:
            _run_bulk(pipeline, [test_file])
            _until(lambda: h.started_count() == 2, "the bulk compile never started")
            mgr.compile_async(new, test_file, hits.append)
            # Killed before the hit returns, so a regression fails here, not
            # on the wait for the final.
            assert h.channels[1].killed is True
            notes.wait_finals()

    (hit,) = hits
    assert hit.success is True
    (rec,) = _finished(records)
    assert (rec["data"]["succeeded"], rec["data"]["by_cause"]) == (0, {"stale": 1})
