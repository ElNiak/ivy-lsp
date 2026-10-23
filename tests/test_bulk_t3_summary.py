"""Compile causes and the bulk T3 summary (Engine Landing 20, Task 2).

Covers the per-file reason, the T3 summary fired once, and the notifications
that carry its counts.
"""

from __future__ import annotations

import dataclasses
import inspect
import itertools
import logging
import os
import pickle
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from _silent_handlers import find_silent_broad_handlers

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation import ir as ir_mod
from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.core.semantic import analysis_pipeline as ap
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability import LogCategory
from ivy_lsp.lsp import bulk_orchestrator as bo
from tests.helpers.null_parser import NullParserAdapter

pytestmark = pytest.mark.unit

FILE = "/w/quic_server_test_stream.ivy"


# -- the IR carries its cause ------------------------------------------------


def test_compile_causes_are_the_closed_set_verbatim():
    assert ir_mod.COMPILE_CAUSES == (
        "queue_timeout",
        "compile_error",
        "crashed",
        "timed_out",
        "stale",
    )


def test_ir_cause_defaults_to_none_and_empty_carries_it():
    assert CompiledModuleIR(success=True).cause is None
    assert CompiledModuleIR.empty("a.ivy").cause is None
    ir = CompiledModuleIR.empty("a.ivy", errors=["x"], cause="crashed")
    assert ir.cause == "crashed"
    assert pickle.loads(pickle.dumps(ir)).cause == "crashed"


def test_ir_rejects_an_unknown_cause_and_a_cause_on_success():
    with pytest.raises(ValueError):
        CompiledModuleIR.empty("a.ivy", cause="cancelled")
    with pytest.raises(ValueError):
        CompiledModuleIR(success=True, cause="crashed")


# -- CompilerManager sets the cause on each path -----------------------------


class _FakeProcess:
    """``multiprocessing.Process`` stand-in; ``start_error`` makes start() raise."""

    start_error: BaseException | None = None

    def __init__(self, *args, **kwargs):
        self.pid = None

    def start(self):
        if self.start_error is not None:
            raise self.start_error
        self.pid = 1

    def kill(self):
        pass

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return False


class _FakeConn:
    """Pipe end: ``poll`` answers *ready*; ``recv`` returns or raises *payload*."""

    def __init__(self, ready=True, payload=None):
        self._ready = ready
        self._payload = payload

    def poll(self, timeout):
        # poll(0) is the drain after a kill: nothing is left to read.
        return self._ready and timeout != 0

    def recv(self):
        if isinstance(self._payload, BaseException):
            raise self._payload
        return self._payload

    def close(self):
        pass


class _RefusingSemaphore:
    """A compile semaphore whose acquire always times out."""

    def acquire(self, timeout=None):
        return False

    def release(self):
        pass


@contextmanager
def _fake_compiler(*, payload=None, ready=True, start_error=None, refuse_queue=False):
    """Yield ``(manager, log_phase records)`` with the subprocess faked out."""
    if refuse_queue:
        # Under the stall clock a refused acquire inside the budget re-arms,
        # so a 50 ms budget lets the stall fire quickly.
        mgr = CompilerManager(staging_dir=None, timeout=5.0, queue_timeout=0.05)
        mgr._semaphore = _RefusingSemaphore()
    else:
        mgr = CompilerManager(staging_dir=None, timeout=5.0)
    records = []
    real = cm.log_phase

    def spy(logger, **kwargs):
        records.append(kwargs)
        return real(logger, **kwargs)

    process = type("_Process", (_FakeProcess,), {"start_error": start_error})
    try:
        with (
            patch.object(cm, "multiprocessing") as mp,
            patch.object(cm, "log_phase", side_effect=spy),
        ):
            ctx = mp.get_context.return_value
            ctx.Pipe = lambda duplex=False: (_FakeConn(ready, payload), _FakeConn())
            ctx.Process = process
            yield mgr, records
    finally:
        mgr.shutdown()


def _compile(mgr, source="type t\n"):
    """Run one compile_async and wait for its callback."""
    done = threading.Event()
    holder = []

    def on_result(ir):
        holder.append(ir)
        done.set()

    mgr.compile_async(source, FILE, on_result)
    assert done.wait(10), "compile_async never called back"
    return holder[0]


def _compile_once(**kwargs):
    with _fake_compiler(**kwargs) as (mgr, records):
        ir = _compile(mgr)
    return ir, records


def _completed(records):
    return [r for r in records if r["message"].startswith("Compilation completed")]


@pytest.mark.parametrize(
    "kwargs, cause",
    [
        ({"refuse_queue": True}, "queue_timeout"),
        ({"payload": EOFError()}, "crashed"),
        ({"payload": RuntimeError("unpickling failed")}, "crashed"),
        ({"payload": "not an IR"}, "crashed"),
        ({"ready": False}, "timed_out"),
        ({"payload": CompiledModuleIR.empty(FILE, errors=["boom"])}, "compile_error"),
        ({"start_error": OSError("cannot fork")}, "crashed"),
    ],
    ids=[
        "queue-timeout",
        "eof-on-pipe",
        "receive-exception",
        "non-ir-object",
        "poll-timeout",
        "failed-child-ir",
        "dispatch-failure",
    ],
)
def test_each_failure_path_sets_its_cause(kwargs, cause):
    ir, _ = _compile_once(**kwargs)
    assert ir.success is False
    assert ir.cause == cause


def test_success_leaves_the_cause_none():
    ir, _ = _compile_once(payload=CompiledModuleIR(success=True, source_file=FILE))
    assert ir.success is True
    assert ir.cause is None


def test_a_cached_failure_keeps_its_cause():
    child = CompiledModuleIR.empty(FILE, errors=["boom"])
    with _fake_compiler(payload=child) as (mgr, _):
        first = _compile(mgr)
        second = _compile(mgr)  # a content-hash hit calls back synchronously
    # The cached entry: each delivery carries its own order.
    assert dataclasses.replace(second, submission_order=None) == dataclasses.replace(
        first, submission_order=None
    )
    assert second.cause == "compile_error"


def test_completed_record_on_success_has_no_cause_or_reason():
    _, records = _compile_once(payload=CompiledModuleIR(success=True, source_file=FILE))
    (rec,) = _completed(records)
    # Engine Landing 25 (P1): the staging label rides every outcome; with no
    # resolver and no staging dir the file compiles in its own directory.
    assert rec["message"] == "Compilation completed: staging=source_dir"
    assert rec["data"] == {"filepath": FILE, "success": True, "staging": "source_dir"}
    assert (rec["category"], rec["phase"], rec["level"]) == (
        LogCategory.PERFORMANCE,
        "compile",
        logging.INFO,
    )


def test_completed_record_on_compile_error_carries_cause_and_first_line():
    reason = "ping_byte_stream.ivy(11): error: redefining byte"
    child = CompiledModuleIR.empty(
        FILE,
        errors=[
            f"{reason}\n(from apt_byte_stream.ivy: line 11)",
            "compiler stderr (first 50 lines):\n...",
        ],
    )
    _, records = _compile_once(payload=child)
    (rec,) = _completed(records)
    assert rec["data"] == {
        "filepath": FILE,
        "success": False,
        "cause": "compile_error",
        "reason": reason,
        "staging": "source_dir",
    }
    assert rec["message"] == (
        f"Compilation completed: cause=compile_error reason={reason} "
        "staging=source_dir"
    )


def test_completed_record_reason_is_capped_at_300_characters():
    _, records = _compile_once(payload=CompiledModuleIR.empty(FILE, errors=["E" * 500]))
    (rec,) = _completed(records)
    assert rec["data"]["reason"] == "E" * 300


def test_completed_record_on_a_crash_carries_cause_and_reason():
    _, records = _compile_once(payload=EOFError())
    (rec,) = _completed(records)
    assert rec["data"]["cause"] == "crashed"
    assert rec["data"]["reason"] == (
        "Compilation subprocess crashed without producing output"
    )
    assert "cause=crashed reason=Compilation subprocess crashed" in rec["message"]


def test_completed_record_without_error_text_has_an_empty_reason():
    _, records = _compile_once(payload=CompiledModuleIR.empty(FILE))
    (rec,) = _completed(records)
    assert rec["data"]["reason"] == ""


def test_queue_and_poll_timeouts_keep_their_own_lines():
    _, queued = _compile_once(refuse_queue=True)
    assert _completed(queued) == []
    (sem,) = [r for r in queued if r["message"] == "Compiler semaphore timeout"]
    assert (sem["category"], sem["level"]) == (LogCategory.DIAGNOSTIC, logging.WARNING)
    assert set(sem["data"]) == {"filepath", "wait_ms"}

    _, polled = _compile_once(ready=False)
    assert _completed(polled) == []
    (timed,) = [
        r for r in polled if r["message"] == "Compilation timed out: staging=source_dir"
    ]
    assert (timed["category"], timed["level"]) == (
        LogCategory.DIAGNOSTIC,
        logging.WARNING,
    )
    assert timed["data"] == {
        "filepath": FILE,
        "timeout_s": 5.0,
        "staging": "source_dir",
    }


# -- the T3 summary record ---------------------------------------------------


def _write(tmp_path, name, content="type cid\n"):
    path = tmp_path / name
    path.write_text(content)
    return str(path)


def _ok(filepath):
    return CompiledModuleIR(success=True, source_file=filepath)


def _fail(cause, error="boom"):
    return lambda filepath: CompiledModuleIR.empty(
        filepath, errors=[error], cause=cause
    )


def _closure_changed(filepath):
    """A success whose include closure changed while it compiled."""
    return CompiledModuleIR(success=True, source_file=filepath, closure_changed=True)


class _SyncManager:
    """Calls back inside compile_async, as a compile-cache hit does."""

    def __init__(self, outcomes=None, on_submit=None):
        self.outcomes = outcomes or {}
        self.on_submit = on_submit
        self.calls = []

    def compile_async(self, source, filepath, callback):
        self.calls.append(filepath)
        if self.on_submit is not None:
            self.on_submit(filepath)
        callback(self.outcomes.get(os.path.basename(filepath), _ok)(filepath))

    def get_cached(self, filepath):
        return None

    def cached_count(self, filepaths):
        return sum(1 for f in filepaths if self.get_cached(f) is not None)

    def get_stats(self):
        return {"cachedFiles": 0, "activeProcesses": 0, "maxConcurrent": 1}


class _DeferredManager:
    """Holds each callback until the test delivers it (the threaded shape).

    A file named in *cached* is served at once instead, inside
    ``compile_async``, as a compile-cache hit is.
    """

    def __init__(self, on_submit=None, cached=()):
        self.on_submit = on_submit
        self.cached = set(cached)
        self.pending = []

    def compile_async(self, source, filepath, callback):
        if os.path.basename(filepath) in self.cached:
            callback(_ok(filepath))
            return
        self.pending.append((filepath, callback))
        if self.on_submit is not None:
            self.on_submit(filepath)

    def deliver(self, make=_ok):
        """Deliver the oldest held result on a thread of its own, and wait.

        A real result arrives on a waiter thread, never on the thread that
        submitted it: a callback on the submitting thread is a cache hit.
        """
        filepath, callback = self.pending.pop(0)
        ir = make(filepath)
        raised = []

        def _waiter():
            try:
                callback(ir)
            except BaseException as exc:  # re-raised below, on the test's thread
                raised.append(exc)

        waiter = threading.Thread(target=_waiter)
        waiter.start()
        waiter.join(10)
        assert not waiter.is_alive(), f"the callback for {filepath} never returned"
        if raised:
            raise raised[0]

    def get_cached(self, filepath):
        return None

    def cached_count(self, filepaths):
        return sum(1 for f in filepaths if self.get_cached(f) is not None)

    def get_stats(self):
        return {"cachedFiles": 0, "activeProcesses": 0, "maxConcurrent": 1}


class _Notifications:
    """Records every notification_callback call."""

    def __init__(self):
        self.calls = []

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
        estimate=None,
        cache_hits=None,
    ):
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

    @property
    def finals(self):
        return [c for c in self.calls if c.final_counts is not None]


def _pipeline(manager, notify=None):
    return AnalysisPipeline(
        model=SemanticModel(),
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
        compiler_manager=manager,
        notification_callback=notify,
    )


@contextmanager
def _t3_records():
    """Collect the bulk T3 summary records ``log_phase`` receives."""
    records = []
    real = ap.log_phase

    def spy(logger, **kwargs):
        if kwargs.get("phase") == "compile_bulk" and kwargs["message"].startswith(
            "Bulk T3 compilation finished"
        ):
            records.append(kwargs)
        return real(logger, **kwargs)

    with patch.object(ap, "log_phase", side_effect=spy):
        yield records


def _assert_rendered(rec):
    """The record's message is the rendering of its dict, at the summary level."""
    data = rec["data"]
    assert rec["message"] == ap.render_bulk_t3_summary(data)
    assert rec["category"] == LogCategory.MILESTONE
    assert rec["level"] == (logging.INFO if data["failed"] == 0 else logging.WARNING)
    for key in (
        "attempted",
        "succeeded",
        "failed",
        "cache_hits",
        "by_cause",
        "duration_s",
    ):
        assert key in data
    assert "cancelled" in data and "total" in data
    assert data["failed"] == sum(data["by_cause"].values())
    assert isinstance(data["duration_s"], float)


def test_queue_timeout_ir_is_counted_failed_under_queue_timeout(tmp_path):
    a, b = _write(tmp_path, "a.ivy"), _write(tmp_path, "b.ivy")
    # a comes from the cache; b's stall arrives on a waiter thread, as every
    # queue_timeout does.
    manager = _DeferredManager(cached={"a.ivy"})
    with _t3_records() as records:
        _pipeline(manager).run_bulk_tier3([a, b])
        manager.deliver(_fail("queue_timeout", "Compilation queue timeout after 60s"))

    (rec,) = records
    data = rec["data"]
    assert {k: data[k] for k in ("attempted", "succeeded", "failed", "total")} == {
        "attempted": 2,
        "succeeded": 1,
        "failed": 1,
        "total": 2,
    }
    assert data["by_cause"] == {"queue_timeout": 1}
    assert data["cancelled"] is False
    assert rec["message"] == (
        "Bulk T3 compilation finished: 1 ok, 1 failed (queue_timeout 1) "
        f"of 2 attempted (cache_hits 1) in {data['duration_s']} s"
    )
    _assert_rendered(rec)


def test_by_cause_follows_the_vocabulary_and_sums_to_failed(tmp_path):
    names = ["ok.ivy", "t.ivy", "x.ivy", "c1.ivy", "c2.ivy", "q.ivy"]
    paths = [_write(tmp_path, n) for n in names]
    manager = _SyncManager(
        {
            "t.ivy": _fail("timed_out"),
            "x.ivy": _fail("crashed"),
            "c1.ivy": _fail("compile_error"),
            "c2.ivy": _fail("compile_error"),
            "q.ivy": _fail("queue_timeout"),
        }
    )
    with _t3_records() as records:
        _pipeline(manager).run_bulk_tier3(paths)

    (rec,) = records
    by_cause = rec["data"]["by_cause"]
    assert list(by_cause) == ["queue_timeout", "compile_error", "crashed", "timed_out"]
    assert by_cause == {
        "queue_timeout": 1,
        "compile_error": 2,
        "crashed": 1,
        "timed_out": 1,
    }
    assert set(by_cause) <= set(ir_mod.COMPILE_CAUSES)
    assert (
        "1 ok, 5 failed (queue_timeout 1, compile_error 2, crashed 1, timed_out 1)"
        in (rec["message"])
    )
    _assert_rendered(rec)


def test_warm_cache_run_logs_exactly_one_final(tmp_path):
    paths = [_write(tmp_path, f"t{i}.ivy") for i in range(3)]
    notes = _Notifications()
    pipeline = _pipeline(_SyncManager(), notes)
    with _t3_records() as records:
        pipeline.run_bulk_tier3(paths)

    assert len(records) == 1
    assert records[0]["message"].startswith(
        "Bulk T3 compilation finished: 3 ok, 0 failed of 3 attempted "
        "(cache_hits 3) in "
    )
    _assert_rendered(records[0])
    assert [c.final_counts for c in notes.finals] == [
        {"attempted": 3, "succeeded": 3, "failed": 0}
    ]
    assert pipeline.get_pipeline_state()["bulkCompileRunning"] is False


def test_all_unreadable_run_finishes_once_with_nothing_attempted(tmp_path, caplog):
    missing = [str(tmp_path / "gone1.ivy"), str(tmp_path / "gone2.ivy")]
    manager = _SyncManager()
    notes = _Notifications()
    pipeline = _pipeline(manager, notes)
    with (
        caplog.at_level(logging.WARNING, logger=ap.logger.name),
        _t3_records() as records,
    ):
        pipeline.run_bulk_tier3(missing)

    (rec,) = records
    assert (rec["data"]["attempted"], rec["data"]["total"]) == (0, 2)
    assert rec["message"] == (
        "Bulk T3 compilation finished: 0 ok, 0 failed of 0 of 2 attempted "
        f"(cache_hits 0) in {rec['data']['duration_s']} s"
    )
    _assert_rendered(rec)
    assert manager.calls == []
    (final,) = notes.finals
    assert final.final_counts == {"attempted": 0, "succeeded": 0, "failed": 0}
    assert (final.filepath, final.success) == (None, None)
    assert sum("Cannot read" in r.getMessage() for r in caplog.records) == 2
    assert pipeline.get_pipeline_state()["bulkCompileRunning"] is False


def test_skipped_unreadable_file_still_fires_the_final(tmp_path):
    good = _write(tmp_path, "good.ivy")
    missing = str(tmp_path / "gone.ivy")
    manager = _DeferredManager()
    notes = _Notifications()
    pipeline = _pipeline(manager, notes)
    with _t3_records() as records:
        pipeline.run_bulk_tier3([missing, good])
        assert records == [] and notes.finals == []
        assert pipeline.get_pipeline_state()["bulkCompileRunning"] is True
        manager.deliver()

    (rec,) = records
    assert (
        "Bulk T3 compilation finished: 1 ok, 0 failed of 1 of 2 attempted "
        "(cache_hits 0) in "
    ) in rec["message"]
    _assert_rendered(rec)
    (final,) = notes.finals
    assert (final.filepath, final.success) == (good, True)
    assert pipeline.get_pipeline_state()["bulkCompileRunning"] is False


def test_cancelled_run_with_a_compile_in_flight_finishes_once(tmp_path):
    paths = [_write(tmp_path, f"t{i}.ivy") for i in range(3)]
    cancel = threading.Event()
    manager = _DeferredManager(on_submit=lambda fp: cancel.set())
    notes = _Notifications()
    pipeline = _pipeline(manager, notes)
    with _t3_records() as records:
        pipeline.run_bulk_tier3(paths, cancel_event=cancel)
        state = pipeline.get_pipeline_state()
        assert state["bulkCompileCancelled"] is True
        # The one submitted compile is still in flight: not finished yet.
        assert state["bulkCompileRunning"] is True
        assert records == []
        manager.deliver()

    (rec,) = records
    assert rec["data"]["cancelled"] is True
    assert rec["data"]["attempted"] == 1
    assert "1 ok, 0 failed of 1 of 3 attempted (cache_hits 0) in " in rec["message"]
    _assert_rendered(rec)
    assert len(notes.finals) == 1
    assert pipeline.get_pipeline_state()["bulkCompileRunning"] is False


def test_cancelled_run_with_nothing_in_flight_finishes_after_the_loop(tmp_path):
    paths = [_write(tmp_path, f"t{i}.ivy") for i in range(3)]
    cancel = threading.Event()
    notes = _Notifications()
    pipeline = _pipeline(_SyncManager(on_submit=lambda fp: cancel.set()), notes)
    with _t3_records() as records:
        pipeline.run_bulk_tier3(paths, cancel_event=cancel)

    (rec,) = records
    assert rec["data"]["cancelled"] is True
    assert "1 ok, 0 failed of 1 of 3 attempted (cache_hits 1) in " in rec["message"]
    assert len(notes.finals) == 1


@pytest.mark.parametrize("deferred", [False, True], ids=["sync", "deferred"])
def test_an_undecodable_file_is_not_attempted_and_the_run_finishes_once(
    tmp_path, caplog, deferred
):
    good = _write(tmp_path, "good.ivy")
    bad = tmp_path / "bad.ivy"
    bad.write_bytes(b"\xff\xfe not utf-8\n")
    manager = _DeferredManager() if deferred else _SyncManager()
    notes = _Notifications()
    pipeline = _pipeline(manager, notes)
    with (
        caplog.at_level(logging.WARNING, logger=ap.logger.name),
        _t3_records() as (records),
    ):
        pipeline.run_bulk_tier3([good, str(bad)])  # must not raise
        if deferred:
            assert records == []
            manager.deliver()

    (rec,) = records
    hits = 0 if deferred else 1
    assert f"1 ok, 0 failed of 1 of 2 attempted (cache_hits {hits}) in " in (
        rec["message"]
    )
    assert len(notes.finals) == 1
    assert any(
        "Cannot read" in r.getMessage() and "bad.ivy" in r.getMessage()
        for r in caplog.records
    )
    assert pipeline.get_pipeline_state()["bulkCompileRunning"] is False


class _RaisingOnFile:
    """Wraps a manager; compile_async raises for *bad* before any callback."""

    def __init__(self, inner, bad):
        self.inner = inner
        self.bad = bad

    def compile_async(self, source, filepath, callback):
        if filepath == self.bad:
            raise RuntimeError("cannot start compile process")
        self.inner.compile_async(source, filepath, callback)

    def get_cached(self, filepath):
        return self.inner.get_cached(filepath)

    def cached_count(self, filepaths):
        return self.inner.cached_count(filepaths)

    def get_stats(self):
        return self.inner.get_stats()


@pytest.mark.parametrize("deferred", [False, True], ids=["sync", "deferred"])
def test_an_error_mid_loop_finishes_once_and_propagates(tmp_path, caplog, deferred):
    paths = [_write(tmp_path, f"t{i}.ivy") for i in range(3)]
    inner = _DeferredManager() if deferred else _SyncManager()
    notes = _Notifications()
    pipeline = _pipeline(_RaisingOnFile(inner, paths[1]), notes)
    with (
        caplog.at_level(logging.WARNING, logger=ap.logger.name),
        _t3_records() as (records),
    ):
        with pytest.raises(RuntimeError, match="cannot start compile process"):
            pipeline.run_bulk_tier3(paths)
        if deferred:
            # The first file is still in flight: not finished yet.
            assert records == []
            assert pipeline.get_pipeline_state()["bulkCompileRunning"] is True
            inner.deliver()

    (rec,) = records
    assert (rec["data"]["attempted"], rec["data"]["cancelled"]) == (1, False)
    hits = 0 if deferred else 1
    assert f"1 ok, 0 failed of 1 of 3 attempted (cache_hits {hits}) in " in (
        rec["message"]
    )
    assert len(notes.finals) == 1
    assert pipeline.get_pipeline_state()["bulkCompileRunning"] is False
    assert any(
        r.levelno == logging.WARNING
        and "Bulk T3 submission stopped" in r.getMessage()
        and r.exc_info is not None
        for r in caplog.records
    )


def test_stale_final_keeps_its_marker_and_gains_the_counts(tmp_path):
    filepath = _write(tmp_path, "t.ivy")
    manager = _DeferredManager()
    notes = _Notifications()
    pipeline = _pipeline(manager, notes)
    with _t3_records() as records:
        pipeline.run_bulk_tier3([filepath])
        manager.deliver(_closure_changed)

    (rec,) = records
    assert rec["data"]["by_cause"] == {"stale": 1}
    assert rec["data"]["stale_final"] is True
    assert rec["message"] == (
        "Bulk T3 compilation finished (stale final): 0 ok, 1 failed (stale 1) "
        f"of 1 attempted (cache_hits 0) in {rec['data']['duration_s']} s"
    )
    _assert_rendered(rec)
    (final,) = notes.finals
    assert (final.success, final.failed) == (False, 1)
    assert pipeline.get_pipeline_state()["bulkCompileRunning"] is False


def test_a_stale_result_before_the_last_is_counted_without_the_marker(tmp_path):
    a, b = _write(tmp_path, "a.ivy"), _write(tmp_path, "b.ivy")
    manager = _DeferredManager()
    pipeline = _pipeline(manager)
    with _t3_records() as records:
        pipeline.run_bulk_tier3([a, b])
        manager.deliver(_closure_changed)  # a: stale
        manager.deliver()  # b: ok, and the final

    (rec,) = records
    assert rec["data"]["stale_final"] is False
    assert rec["message"].startswith(
        "Bulk T3 compilation finished: 1 ok, 1 failed (stale 1) of 2 attempted "
        "(cache_hits 0) in "
    )


def test_a_failed_ir_without_a_cause_is_compile_error_and_warns(tmp_path, caplog):
    filepath = _write(tmp_path, "t.ivy")
    manager = _SyncManager(
        {"t.ivy": lambda fp: CompiledModuleIR.empty(fp, errors=["x"])}
    )
    with (
        caplog.at_level(logging.WARNING, logger=ap.logger.name),
        _t3_records() as records,
    ):
        _pipeline(manager).run_bulk_tier3([filepath])

    assert records[0]["data"]["by_cause"] == {"compile_error": 1}
    assert any("without a compile cause" in r.getMessage() for r in caplog.records)


def _data(**overrides):
    data = {
        "attempted": 238,
        "succeeded": 38,
        "failed": 200,
        "cache_hits": 0,
        "by_cause": {"queue_timeout": 200},
        "duration_s": 63.4,
        "cancelled": False,
        "total": 238,
        "stale_final": False,
    }
    data.update(overrides)
    return data


@pytest.mark.parametrize(
    "data, line",
    [
        (
            _data(),
            "Bulk T3 compilation finished: 38 ok, 200 failed (queue_timeout 200) "
            "of 238 attempted (cache_hits 0) in 63.4 s",
        ),
        (
            _data(succeeded=238, failed=0, cache_hits=238, by_cause={}, duration_s=4.1),
            "Bulk T3 compilation finished: 238 ok, 0 failed of 238 attempted "
            "(cache_hits 238) in 4.1 s",
        ),
        (
            _data(attempted=237, succeeded=37),
            "Bulk T3 compilation finished: 37 ok, 200 failed (queue_timeout 200) "
            "of 237 of 238 attempted (cache_hits 0) in 63.4 s",
        ),
        (
            _data(stale_final=True),
            "Bulk T3 compilation finished (stale final): 38 ok, 200 failed "
            "(queue_timeout 200) of 238 attempted (cache_hits 0) in 63.4 s",
        ),
        (
            _data(
                attempted=239,
                total=239,
                succeeded=110,
                failed=129,
                by_cause={"compile_error": 129},
                duration_s=379.7,
            ),
            "Bulk T3 compilation finished: 110 ok, 129 failed (compile_error 129) "
            "of 239 attempted (cache_hits 0) in 379.7 s",
        ),
    ],
    ids=[
        "queue-timeouts",
        "nothing-failed",
        "attempted-below-total",
        "stale-final",
        "compile-errors",
    ],
)
def test_render_bulk_t3_summary(data, line):
    assert ap.render_bulk_t3_summary(data) == line


def test_the_old_complete_wording_is_gone():
    assert "Bulk T3 compilation complete" not in inspect.getsource(ap)


def test_notifications_carry_cumulative_counts(tmp_path, monkeypatch):
    # Three callbacks are held while run_bulk_tier3 runs on this thread, so
    # the window must hold three, or the run blocks before returning.
    monkeypatch.setenv("IVY_LSP_COMPILE_BULK_WINDOW", "3")
    reset_config()
    paths = [_write(tmp_path, n) for n in ("a.ivy", "b.ivy", "c.ivy")]
    manager = _DeferredManager()
    notes = _Notifications()
    pipeline = _pipeline(manager, notes)
    clock = itertools.count(100, 5)  # every call >= 1 s apart: nothing throttled
    fake_time = SimpleNamespace(time=lambda: next(clock), monotonic=time.monotonic)
    with patch.object(ap, "time", fake_time):
        pipeline.run_bulk_tier3(paths)
        manager.deliver()
        manager.deliver(_fail("compile_error"))
        manager.deliver()

    assert [(c.completed, c.succeeded, c.failed, c.success) for c in notes.calls] == [
        (1, 1, 0, True),
        (2, 1, 1, False),
        (3, 2, 1, True),
    ]
    assert [c.final_counts for c in notes.calls] == [
        None,
        None,
        {"attempted": 3, "succeeded": 2, "failed": 1},
    ]


# -- ivy/compilationProgress and ivy/modelReady ------------------------------


def _server():
    from ivy_lsp.lsp.server import IvyLanguageServer

    server = IvyLanguageServer.__new__(IvyLanguageServer)
    server.protocol = MagicMock()
    server._shutdown_event = threading.Event()
    server._indexer = None
    return server


def _sent(server, method):
    return [
        c.args[1] for c in server.protocol.notify.call_args_list if c.args[0] == method
    ]


def test_compilation_progress_carries_succeeded_and_failed():
    server = _server()
    server._send_compilation_progress(
        2,
        5,
        "/w/t.ivy",
        False,
        succeeded=1,
        failed=1,
        cache_hits=1,
        final_counts=None,
    )
    assert _sent(server, "ivy/compilationProgress") == [
        {
            "completed": 2,
            "total": 5,
            "currentFile": "t.ivy",
            "success": False,
            "succeeded": 1,
            "failed": 1,
            "cacheHits": 1,
        }
    ]
    assert _sent(server, "ivy/modelReady") == []


def test_protocol_declares_the_orchestrator_signature():
    from ivy_lsp.lsp._protocols import IvyServerHost

    host = inspect.signature(IvyServerHost._send_compilation_progress)
    mixin = inspect.signature(bo.BulkOrchestrationMixin._send_compilation_progress)
    assert [(p.name, p.kind) for p in host.parameters.values()] == [
        (p.name, p.kind) for p in mixin.parameters.values()
    ]


def test_model_ready_before_any_stage_sends_null_stages(caplog):
    server = _server()
    with caplog.at_level(logging.INFO, logger=bo.logger.name):
        server._send_model_ready_notification()

    assert _sent(server, "ivy/modelReady") == [
        {"actionCount": 0, "requirementCount": 0, "t1t2": None, "t3": None}
    ]
    assert any("enriched=not attempted" in r.getMessage() for r in caplog.records)


class _FakeLoop:
    """Runs the executor job inline so the bulk worker finishes in the test."""

    def is_running(self):
        return True

    def run_in_executor(self, executor, fn):
        fn()


def _bulk_server(tmp_path, *, from_cache, status="fresh"):
    """A server whose _start_bulk_analysis runs synchronously over two files."""
    files = [_write(tmp_path, "a.ivy"), _write(tmp_path, "b.ivy")]
    model = SemanticModel()
    server = _server()
    server.loop = _FakeLoop()
    server._indexer = SimpleNamespace(
        requirement_graph=None,
        resolver=None,
        covered_files=lambda: list(files),
        _workspace_root=str(tmp_path),
    )
    server._semantic_model = model
    server._analysis_pipeline = AnalysisPipeline(
        model=model,
        parser_adapter=NullParserAdapter(),  # every T2 parse fails
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )
    server._semantic_model_from_cache = from_cache
    staleness = SimpleNamespace(status=status, file_changes=[])
    server._workspace_context = SimpleNamespace(
        protocol_indexes={
            "quic": SimpleNamespace(
                staleness=staleness,
                index_dir=str(tmp_path / "quic" / ".ivy-index"),
                protocol="quic",
            )
        }
    )
    server._bulk_analysis_cancel = threading.Event()
    server._client_supports_work_done_progress = False
    server._compiler_manager = None
    return server


@pytest.mark.parametrize(
    "status", ["fresh", "stale"], ids=["cached-model-fresh", "all-hash-clean"]
)
def test_cache_skip_sends_model_ready_with_null_t1t2(tmp_path, status):
    server = _bulk_server(tmp_path, from_cache=True, status=status)
    server._start_bulk_analysis()
    assert _sent(server, "ivy/modelReady") == [
        {"actionCount": 0, "requirementCount": 0, "t1t2": None, "t3": None}
    ]


@pytest.mark.parametrize(
    "status", ["fresh", "stale"], ids=["cached-model-fresh", "all-hash-clean"]
)
def test_after_a_reindex_a_cached_model_skips_no_file(tmp_path, status):
    server = _bulk_server(tmp_path, from_cache=True, status=status)
    server._analysis_pipeline.restart_tracking()

    server._start_bulk_analysis()

    (payload,) = _sent(server, "ivy/modelReady")
    assert payload["t1t2"] == {"attempted": 2, "succeeded": 0, "failed": 2}


def test_after_bulk_t1t2_model_ready_carries_its_stage_counts(tmp_path):
    server = _bulk_server(tmp_path, from_cache=False)
    server._start_bulk_analysis()
    (payload,) = _sent(server, "ivy/modelReady")
    assert payload["t1t2"] == {"attempted": 2, "succeeded": 0, "failed": 2}
    assert payload["t3"] is None


def test_t3_final_sends_one_model_ready_with_both_stages(tmp_path, caplog):
    server = _server()
    server._t1t2_counts = {"attempted": 5, "succeeded": 4, "failed": 1}
    paths = [_write(tmp_path, n) for n in ("a.ivy", "b.ivy", "c.ivy")]
    # A warm compile cache: every result arrives inside compile_async.
    manager = _SyncManager({"c.ivy": _fail("compile_error")})
    pipeline = _pipeline(manager, server._send_compilation_progress)
    with caplog.at_level(logging.INFO, logger=bo.logger.name):
        pipeline.run_bulk_tier3(paths)

    assert _sent(server, "ivy/modelReady") == [
        {
            "actionCount": 0,
            "requirementCount": 0,
            "t1t2": {"attempted": 5, "succeeded": 4, "failed": 1},
            "t3": {"attempted": 3, "succeeded": 2, "failed": 1},
        }
    ]
    progress = _sent(server, "ivy/compilationProgress")
    # Three files, none cached, one worker, the 3 s seed: 9 s.
    estimate = {
        "files": 3,
        "seconds": 9,
        "workers": 1,
        "perFileSeconds": 3.0,
        "basis": "seed",
    }
    assert progress[0] == {
        "completed": 1,
        "total": 3,
        "currentFile": "a.ivy",
        "success": True,
        "succeeded": 1,
        "failed": 0,
        "cacheHits": 1,
        "estimate": estimate,
    }
    assert progress[-1] == {
        "completed": 3,
        "total": 3,
        "currentFile": None,
        "success": None,
        "succeeded": 2,
        "failed": 1,
        "cacheHits": 3,
        "estimate": estimate,
    }
    assert any("enriched=2 of 3" in r.getMessage() for r in caplog.records)


def test_t3_final_model_ready_fires_when_a_file_was_never_attempted(tmp_path):
    server = _server()
    good = _write(tmp_path, "good.ivy")
    missing = str(tmp_path / "gone.ivy")
    manager = _DeferredManager()
    pipeline = _pipeline(manager, server._send_compilation_progress)
    pipeline.run_bulk_tier3([missing, good])
    assert _sent(server, "ivy/modelReady") == []
    manager.deliver()

    # completed (1) never reaches total (2); the final still sends.
    assert _sent(server, "ivy/modelReady") == [
        {
            "actionCount": 0,
            "requirementCount": 0,
            "t1t2": None,
            "t3": {"attempted": 1, "succeeded": 1, "failed": 0},
        }
    ]


@pytest.mark.parametrize(
    "modpath",
    [
        "ivy_lsp/core/compilation/ir.py",
        "ivy_lsp/core/compilation/compiler_manager.py",
        "ivy_lsp/core/semantic/analysis_pipeline.py",
        "ivy_lsp/lsp/bulk_orchestrator.py",
        "ivy_lsp/lsp/_protocols.py",
    ],
)
def test_touched_files_have_no_silent_broad_handlers(modpath):
    root = os.path.join(os.path.dirname(__file__), "..")
    assert find_silent_broad_handlers(os.path.join(root, modpath)) == []
