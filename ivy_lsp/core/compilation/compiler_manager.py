"""Orchestrates subprocess-based Ivy compilations with caching.

Thread-safe for concurrent ``compile_async`` calls (semaphore-guarded).
Cache reads (``get_cached``) are protected by an internal lock.
Used by AnalysisPipeline for Tier 3 analysis and by bulk compilation
for background model enrichment.
"""

from __future__ import annotations

import hashlib
import logging
import multiprocessing
import multiprocessing.connection
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Set

from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.core.compilation.worker import scratch_path_for
from ivy_lsp.infra.observability import LogCategory, log_phase

logger = logging.getLogger(__name__)

# Cap on the ``reason=`` a failed ``Compilation completed`` record carries.
_REASON_MAX_CHARS = 300

# Seconds past compile_timeout an occupant still counts as in budget, and
# compile_sync still waits for a started compile's result: spawn's start()
# runs before poll()'s budget clock, and _kill_timed_out's join waits up to
# 5 s before the slot is released.
_OCCUPANT_GRACE_S = 10.0

# How often compile_sync looks whether its queued submission has started.
_START_POLL_S = 0.1


def _failure_reason(ir: CompiledModuleIR) -> str:
    """Return the first line of *ir*'s first error, capped; ``""`` if none."""
    lines = ir.errors[0].splitlines() if ir.errors else []
    return lines[0][:_REASON_MAX_CHARS] if lines else ""


def _log_completed(ir: CompiledModuleIR, filepath: str, staging: str) -> None:
    """Log the ``Compilation completed`` record for a received or crashed result."""
    data: Dict[str, Any] = {
        "filepath": filepath,
        "success": ir.success,
    }
    message = "Compilation completed:"
    if not ir.success:
        reason = _failure_reason(ir)
        data.update(cause=ir.cause, reason=reason)
        message += f" cause={ir.cause} reason={reason}"
    # Which directory the child compiled in, on every outcome, after the
    # cause and reason.
    data["staging"] = staging
    message += f" staging={staging}"
    log_phase(
        logger,
        category=LogCategory.PERFORMANCE,
        phase="compile",
        message=message,
        data=data,
        level=logging.INFO,
    )


def _log_marked(filepath: str, marker: str, staging: str) -> None:
    """Log a result the manager withdrew itself (never ``Compilation completed``)."""
    log_phase(
        logger,
        category=LogCategory.PERFORMANCE,
        phase="compile",
        message=f"Compilation {marker}: staging={staging}",
        data={"filepath": filepath, "marker": marker, "staging": staging},
        level=logging.INFO,
    )


def _deliver_once(
    callback: Callable[[CompiledModuleIR], None],
    ir: CompiledModuleIR,
    filepath: str,
) -> None:
    """Call *callback* with *ir*; one that raises is logged and never called again."""
    try:
        callback(ir)
    except Exception:
        logger.warning(
            "Compile callback for %s raised; it is not called again",
            filepath,
            exc_info=True,
        )


@dataclass
class _CacheEntry:
    ir: CompiledModuleIR
    content_hash: str
    timestamp: float


@dataclass(eq=False)
class _Submission:
    """One ``compile_async`` submission, queued or running, and its clocks.

    The fields after ``position`` are written under the manager's lock.
    Records compare by identity, so a record can sit in a set.
    """

    filepath: str
    proc: Any  # Process (spawn or fork)
    staging: str
    submitted_at: float  # time.time() at submission
    position: int  # 1 + the submissions queued ahead, at registration
    started_at: Optional[float] = None  # time.time() at proc.start()
    started_mono: Optional[float] = None  # time.monotonic(), for the budget
    queue_wait_ms: Optional[float] = None
    marker: Optional[str] = None  # one of COMPILE_MARKERS, set before a kill


class CompilerManager:
    """Manages subprocess-based Ivy compilations with caching and lifecycle."""

    def __init__(
        self,
        staging_dir: Optional[str] = None,
        timeout: float = 300.0,
        cache_ttl: float = 600.0,
        max_concurrent: int = 1,
        resolver: Optional[Any] = None,
        queue_timeout: float = 60.0,
    ) -> None:
        """Initialize compiler manager with cache and concurrency settings.

        Args:
            staging_dir: The flat staging root, or None.
            timeout: Seconds one compile may run before it is killed.
            cache_ttl: Seconds a cached result stays valid.
            max_concurrent: How many compile subprocesses may run at once.
            resolver: The workspace's ``IncludeResolver``. It is read here in
                the parent, at each submission, to choose the compile's
                directory; it never crosses the spawn boundary. None keeps
                the flat root (when it stages the basename) or the file's
                own directory.
            queue_timeout: Seconds the queue may go without releasing a slot,
                with no compile inside its budget, before a waiter fails
                ``queue_timeout``.
        """
        self._staging_dir = staging_dir
        self._resolver = resolver
        self._timeout = timeout
        self._cache_ttl = cache_ttl
        self._max_concurrent = max_concurrent
        self._queue_timeout = queue_timeout
        self._cache: Dict[str, _CacheEntry] = {}
        self._lock = threading.Lock()
        self._active: Dict[str, _Submission] = {}
        # The started submissions holding a slot, superseded ones included
        # (those leave _active): the stall clock's occupants.
        self._slot_holders: Set[_Submission] = set()
        # Bounded, so a release without an acquire raises instead of
        # silently widening the pool.
        self._semaphore = threading.BoundedSemaphore(max(1, max_concurrent))
        # The stall clock's reference: the last slot release (or
        # construction). Monotonic for the arithmetic, wall clock for the
        # record; both written under self._lock.
        self._last_slot_released_mono = time.monotonic()
        self._last_slot_released_at = time.time()
        # Private per-manager scratch dir: each compile's source is written
        # here (never into staging_dir, which in production holds symlinks
        # to real protocol files) and unlinked once that compile finishes.
        self._scratch_dir = tempfile.mkdtemp(prefix="ivy-lsp-compile-")

    def compile_async(
        self,
        source: str,
        filepath: str,
        callback: Callable[[CompiledModuleIR], None],
    ) -> None:
        """Start compilation in a subprocess, call back with result.

        A cache hit calls *callback* on the calling thread. Every other
        result -- success, compile error, crash, compile timeout, queue
        stall, superseded -- is delivered once, on the submission's waiter
        thread, after its slot (if it won one) is released.

        Args:
            source: The file's text, compiled from the scratch dir.
            filepath: The file the compile is for; a newer submission of the
                same path supersedes this one.
            callback: Receives the one result. If it raises on the waiter
                thread, the error is logged and it is not called again; on a
                cache hit it runs on the calling thread and its exception
                propagates to the caller.
        """
        self._submit(source, filepath, callback)

    def _submit(
        self,
        source: str,
        filepath: str,
        callback: Callable[[CompiledModuleIR], None],
    ) -> Optional[_Submission]:
        """Submit one compile, as ``compile_async`` describes.

        Args:
            source: The file's text.
            filepath: The file the compile is for.
            callback: Receives the one result.

        Returns:
            The submission's record, or None on a cache hit (*callback* has
            already run, on the calling thread).
        """
        content_hash = hashlib.sha256(source.encode()).hexdigest()

        cached = self._get_cached_by_hash(filepath, content_hash)
        if cached is not None:
            log_phase(
                logger,
                category=LogCategory.PERFORMANCE,
                phase="compile",
                message="Compiler cache hit",
                data={"filepath": filepath},
                level=logging.DEBUG,
            )
            callback(cached)
            return None

        self._cancel_if_running(filepath)

        # Parent side only: the spawned child imports this module from the
        # working tree to find _worker_entry, and must not import the
        # environment module (and its config) through it -- nor the
        # verification module, which imports it.
        from ivy_lsp.core.environment import canonical_root_for_workers
        from ivy_lsp.core.verification import staging_target_for

        # The one staging lookup ivy_check and ivyc use, resolved here in the
        # parent: the child gets a plain directory, never the resolver.
        target, staging = staging_target_for(
            filepath, self._staging_dir, self._resolver
        )
        cwd = os.path.dirname(target)

        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        try:
            proc = ctx.Process(
                target=_worker_entry,
                args=(
                    source,
                    filepath,
                    child_conn,
                    cwd,
                    self._scratch_dir,
                    # Read per compile, so a record written after this
                    # manager was built is still the one handed down.
                    canonical_root_for_workers(),
                ),
                daemon=True,
            )
            log_phase(
                logger,
                category=LogCategory.ACTIVITY,
                phase="compile",
                message="Compilation process prepared",
                data={"filepath": filepath, "cwd": cwd, "staging": staging},
                level=logging.DEBUG,
            )

            with self._lock:
                queued_ahead = sum(
                    1 for record in self._active.values() if record.started_at is None
                )
                sub = _Submission(
                    filepath=filepath,
                    proc=proc,
                    staging=staging,
                    submitted_at=time.time(),
                    position=queued_ahead + 1,
                )
                self._active[filepath] = sub

            def _wait() -> None:
                dispatched = False
                try:
                    # A stall never won a slot, so it never reaches _dispatch
                    # and its release.
                    ir = self._await_slot(sub)
                    if ir is None:
                        dispatched = True
                        ir = self._dispatch(sub, parent_conn, child_conn, content_hash)
                except Exception as exc:
                    # Delivered all the same, so no waiter (compile_sync's
                    # included) waits for a result that never comes.
                    logger.warning(
                        "Compile waiter for %s failed: %s", filepath, exc, exc_info=True
                    )
                    with self._lock:
                        if self._active.get(filepath) is sub:
                            self._active.pop(filepath, None)
                    if not dispatched:
                        # _dispatch's finally closes the pipe once reached.
                        for conn in (parent_conn, child_conn):
                            try:
                                conn.close()
                            except OSError as close_exc:
                                logger.warning(
                                    "Could not close the compile pipe for %s: %s",
                                    filepath,
                                    close_exc,
                                )
                    ir = CompiledModuleIR.empty(
                        filepath, errors=[str(exc)], duration=0.0, cause="crashed"
                    )
                _deliver_once(callback, ir, filepath)

            t = threading.Thread(
                target=_wait,
                daemon=True,
                name=f"ivy-compile-{os.path.basename(filepath)}",
            )
            t.start()
        except Exception:
            parent_conn.close()
            child_conn.close()
            raise
        return sub

    def _await_slot(self, sub: _Submission) -> Optional[CompiledModuleIR]:
        """Wait for a compile slot under the stall clock.

        Args:
            sub: The waiting submission.

        Returns:
            None once a slot is won (the caller must release it), or the
            ``queue_timeout`` result on a stall, which holds no slot.
        """
        filepath = sub.filepath
        wait_start = time.monotonic()
        wait: Optional[float] = self._queue_timeout
        while not self._semaphore.acquire(timeout=wait):
            with self._lock:
                wait = self._rearm_wait(time.monotonic())
                if wait is None and self._active.get(filepath) is sub:
                    self._active.pop(filepath, None)
            if wait is None:
                waited = time.monotonic() - wait_start
                log_phase(
                    logger,
                    category=LogCategory.DIAGNOSTIC,
                    phase="compile",
                    message="Compiler semaphore timeout",
                    data={"filepath": filepath, "wait_ms": round(waited * 1000, 2)},
                    level=logging.WARNING,
                )
                return CompiledModuleIR.empty(
                    filepath,
                    errors=[
                        "Compilation queue stalled: no slot released for "
                        f"{self._queue_timeout:g} s and no compile inside "
                        f"its {self._timeout:g} s budget"
                    ],
                    duration=waited,
                    cause="queue_timeout",
                )
        queue_wait_ms = (time.monotonic() - wait_start) * 1000
        with self._lock:
            sub.queue_wait_ms = round(queue_wait_ms, 2)
        log_phase(
            logger,
            category=LogCategory.PERFORMANCE,
            phase="compile",
            message="Compiler semaphore acquired",
            data={"filepath": filepath, "wait_ms": round(queue_wait_ms, 2)},
            level=logging.DEBUG,
        )
        return None

    def _rearm_wait(self, now: float) -> Optional[float]:
        """Return how much longer a waiter whose acquire timed out waits.

        The caller holds ``self._lock``. A stall is no slot released for
        ``queue_timeout`` **and** no slot holder inside its ``timeout`` plus
        ``_OCCUPANT_GRACE_S``, whatever its process's liveness: a holder whose
        child has not started yet, has sent its result and exited, or was just
        killed is on its way to the release. The occupants are the slot
        holders, a superseded compile still running included; a queued
        submission (never started) is never an occupant.

        Args:
            now: ``time.monotonic()`` read under the lock.

        Returns:
            The next ``acquire`` timeout in seconds, or None on a stall.
        """
        idle = now - self._last_slot_released_mono
        if idle < self._queue_timeout:
            # The queue moved inside the budget: wait out the rest of it.
            return max(self._queue_timeout - idle, 0.01)
        for record in self._slot_holders:
            if (
                record.started_mono is not None
                and now - record.started_mono < self._timeout + _OCCUPANT_GRACE_S
            ):
                # Slow, not stuck: a compile is inside its budget.
                return self._queue_timeout
        return None

    def _dispatch(
        self,
        sub: _Submission,
        parent_conn: Any,
        child_conn: Any,
        content_hash: str,
    ) -> CompiledModuleIR:
        """Run *sub* on the slot it won; free the slot on every exit.

        Args:
            sub: The submission, holding a slot.
            parent_conn: The parent's end of the result pipe.
            child_conn: The child's end, closed here once the child owns it.
            content_hash: The source's hash, keying the cache entry.

        Returns:
            The submission's one result.
        """
        filepath = sub.filepath
        try:
            return self._run(sub, parent_conn, child_conn, content_hash)
        except Exception as exc:
            logger.warning(
                "Compilation dispatch failed for %s: %s",
                filepath,
                exc,
                exc_info=True,
            )
            try:
                child_conn.close()
            except OSError as close_exc:
                logger.warning(
                    "Could not close child_conn for %s: %s", filepath, close_exc
                )
            # Dispatch failed (e.g. the process never started).
            return CompiledModuleIR.empty(
                filepath, errors=[str(exc)], duration=0.0, cause="crashed"
            )
        finally:
            # One scratch file per compile (worker.scratch_path_for
            # computes the same path the worker wrote to); this
            # runs on every path -- success, timeout (proc.kill()),
            # and dispatch failure alike.
            scratch_path = scratch_path_for(self._scratch_dir, filepath, content_hash)
            try:
                os.unlink(scratch_path)
            except FileNotFoundError:
                pass
            except OSError as unlink_exc:
                logger.warning(
                    "Could not remove scratch file %s for %s: %s",
                    scratch_path,
                    filepath,
                    unlink_exc,
                )
            try:
                parent_conn.close()
            except OSError:
                logger.debug("Could not close parent_conn for %s", filepath)
            with self._lock:
                if self._active.get(filepath) is sub:
                    self._active.pop(filepath, None)
                self._slot_holders.discard(sub)
                self._last_slot_released_mono = time.monotonic()
                self._last_slot_released_at = time.time()
                self._semaphore.release()

    def _run(
        self,
        sub: _Submission,
        parent_conn: Any,
        child_conn: Any,
        content_hash: str,
    ) -> CompiledModuleIR:
        """Start *sub*'s process unless it was superseded, and read its result."""
        filepath, proc = sub.filepath, sub.proc
        started_mono = time.monotonic()
        with self._lock:
            marker = sub.marker
            if marker is None:
                sub.started_at = time.time()
                sub.started_mono = started_mono
                self._slot_holders.add(sub)
        if marker is not None:
            # Superseded while still queued: the compile is skipped.
            _log_marked(filepath, marker, sub.staging)
            return CompiledModuleIR.empty(
                filepath,
                errors=[f"Compilation {marker} before it started"],
                duration=0.0,
                marker=marker,
            )
        try:
            proc.start()
        except Exception as exc:
            logger.warning(
                "Failed to start compilation process for %s: %s",
                filepath,
                exc,
            )
            raise
        with self._lock:
            marker = sub.marker
        if marker is not None:
            # Superseded while start() ran: _cancel_if_running found no live
            # process to kill, so the kill is made here and the end of pipe
            # reads as marked.
            proc.kill()
        child_conn.close()
        if parent_conn.poll(self._timeout):
            return self._receive(sub, parent_conn, content_hash, started_mono)
        return self._kill_timed_out(sub, parent_conn)

    def _receive(
        self,
        sub: _Submission,
        parent_conn: Any,
        content_hash: str,
        started_mono: float,
    ) -> CompiledModuleIR:
        """Read the child's result; cache only a real IR of an unmarked submission."""
        filepath, staging = sub.filepath, sub.staging
        # The cause is set here, by the path taken, before the result is
        # cached -- never read from error text.
        crash: Optional[str] = None
        end_of_pipe = False
        try:
            received = parent_conn.recv()
        except EOFError:
            # Logged below: a kill the manager made itself is not a crash.
            crash = "Compilation subprocess crashed without producing output"
            end_of_pipe = True
        except Exception as recv_exc:
            crash = (
                "Failed to read compilation result: "
                f"{type(recv_exc).__name__}: {recv_exc}"
            )
            logger.warning(
                "Failed to read compilation result for %s: %s",
                filepath,
                recv_exc,
            )
        else:
            if not isinstance(received, CompiledModuleIR):
                crash = "Invalid response type from compilation subprocess"
        with self._lock:
            marker = sub.marker
        if crash is None:
            ir: CompiledModuleIR = received
            if not ir.success:
                # The child ran and sent a failed result.
                ir = replace(ir, cause="compile_error")
            if marker is None:
                self._put_cache(filepath, content_hash, ir)
            # A marked submission's real result is still delivered, unmarked,
            # but never cached: a newer source owns the file.
            _log_completed(ir, filepath, staging)
            return ir
        # A crash shape is never cached: it is delivered once and the next
        # request compiles again.
        if marker is not None:
            _log_marked(filepath, marker, staging)
            return CompiledModuleIR.empty(
                filepath,
                errors=[f"Compilation {marker} by a newer submission"],
                duration=time.monotonic() - started_mono,
                marker=marker,
            )
        if end_of_pipe:
            logger.warning(
                "Compilation subprocess crashed for %s (EOFError on pipe)",
                filepath,
            )
        ir = CompiledModuleIR.empty(
            filepath, errors=[crash], duration=self._timeout, cause="crashed"
        )
        _log_completed(ir, filepath, staging)
        return ir

    def _kill_timed_out(self, sub: _Submission, parent_conn: Any) -> CompiledModuleIR:
        """Kill a compile that outran ``timeout``; its result is never cached."""
        filepath, proc, staging = sub.filepath, sub.proc, sub.staging
        proc.kill()
        try:
            while parent_conn.poll(0):
                parent_conn.recv()
        except EOFError:
            logger.debug("Compilation pipe for %s ended after the kill", filepath)
        except OSError as exc:
            logger.warning(
                "Could not drain the compilation pipe for %s after the kill: %s",
                filepath,
                exc,
            )
        proc.join(timeout=5)
        if proc.is_alive():
            logger.warning(
                "Compilation process for %s did not exit after kill+5s",
                filepath,
            )
        ir = CompiledModuleIR.empty(
            filepath,
            errors=[f"Compilation timed out after {self._timeout}s"],
            duration=self._timeout,
            cause="timed_out",
        )
        log_phase(
            logger,
            category=LogCategory.DIAGNOSTIC,
            phase="compile",
            message=f"Compilation timed out: staging={staging}",
            data={
                "filepath": filepath,
                "timeout_s": self._timeout,
                "staging": staging,
            },
            level=logging.WARNING,
        )
        return ir

    def compile_sync(self, source: str, filepath: str) -> CompiledModuleIR:
        """Compile *source* and wait for its one result.

        The wait ends on the submission's delivery. While the submission is
        queued, the queue's stall clock bounds it, so no clock of this
        method's own runs. Three deliveries never start a compile: a cache
        hit (delivered before this method waits), a stall (``queue_timeout``)
        and a supersession while queued (the ``superseded`` marker). Once the
        compile starts, the compile budget bounds it; as a safety net, a
        started compile not delivered ``timeout`` plus ``_OCCUPANT_GRACE_S``
        seconds after its start returns "Compilation did not complete".

        Args:
            source: The file's text.
            filepath: The file the compile is for; a newer submission of the
                same path supersedes this one.

        Returns:
            The submission's result.
        """
        event = threading.Event()
        result_holder: list = [None]

        def _cb(ir: CompiledModuleIR) -> None:
            result_holder[0] = ir
            event.set()

        # Our own record: a newer submission of the path pops it from _active.
        sub = self._submit(source, filepath, _cb)
        if sub is not None:
            started: Optional[float] = None
            # Delivery first: a wait on a set event returns at once.
            while started is None and not event.wait(_START_POLL_S):
                with self._lock:
                    started = sub.started_mono
            if started is not None:
                deadline = started + self._timeout + _OCCUPANT_GRACE_S
                event.wait(max(0.0, deadline - time.monotonic()))
        return result_holder[0] or CompiledModuleIR.empty(
            filepath, errors=["Compilation did not complete"], duration=0.0
        )

    def submissions(self) -> List[Dict[str, Any]]:
        """Return the per-submission record of every queued or running compile.

        This is the record a later task registers as ``compile:<file>`` jobs
        in the progress registry: the queue clock runs from ``submitted_at``,
        the compile clock from ``started_at``.

        Returns:
            One dict per submission, with exactly the keys ``filepath``,
            ``state`` (``"queued"`` until the process starts, then
            ``"running"``), ``submitted_at`` and ``started_at`` (wall clock;
            ``started_at`` is None while queued), ``position`` (1 + the
            submissions queued ahead of it at registration),
            ``queue_wait_ms`` (None until a slot is won), ``staging``, and
            ``last_slot_released_at`` (the manager's wall-clock stamp of the
            last slot release).
        """
        with self._lock:
            return [
                {
                    "filepath": record.filepath,
                    "state": "queued" if record.started_at is None else "running",
                    "submitted_at": record.submitted_at,
                    "started_at": record.started_at,
                    "position": record.position,
                    "queue_wait_ms": record.queue_wait_ms,
                    "staging": record.staging,
                    "last_slot_released_at": self._last_slot_released_at,
                }
                for record in self._active.values()
            ]

    def get_stats(self) -> Dict[str, Any]:
        """Return cache/process statistics under the internal lock."""
        with self._lock:
            return {
                "cachedFiles": len(self._cache),
                "activeProcesses": len(self._active),
                "maxConcurrent": self._max_concurrent,
            }

    def get_cached(self, filepath: str) -> Optional[CompiledModuleIR]:
        """Return cached IR for *filepath* if present and not stale."""
        with self._lock:
            entry = self._cache.get(filepath)
            if entry is None:
                return None
            if time.time() - entry.timestamp > self._cache_ttl:
                del self._cache[filepath]
                return None
            return entry.ir

    def invalidate(self, filepath: str) -> None:
        """Remove cached compilation for *filepath*."""
        with self._lock:
            self._cache.pop(filepath, None)

    def invalidate_dependents(self, filepath: str, include_graph: Any) -> None:
        """Invalidate *filepath* and all files that directly include it."""
        self.invalidate(filepath)
        if hasattr(include_graph, "get_included_by"):
            for includer in include_graph.get_included_by(filepath):
                self.invalidate(includer)

    def shutdown(self) -> None:
        """Kill all active compilation subprocesses and remove the scratch dir."""
        try:
            with self._lock:
                procs = [record.proc for record in self._active.values()]
                for proc in procs:
                    if proc.pid is None:
                        # Never started (e.g. still queued behind the
                        # semaphore, registered by compile_async before
                        # dispatch) -- nothing to kill, and .join() on it
                        # raises AssertionError for the same reason.
                        continue
                    try:
                        proc.kill()
                    except (OSError, ProcessLookupError):
                        pass
                self._active.clear()
                self._cache.clear()
            # Join outside the lock to avoid deadlock with _wait threads
            # that need to acquire _lock in their finally block.
            for proc in procs:
                if proc.pid is None:
                    continue
                try:
                    proc.join(timeout=2)
                except (OSError, ProcessLookupError):
                    pass
        finally:
            # Must run even if the kill/join loops above hit something
            # unexpected -- an orphaned scratch dir is a resource leak,
            # not just a skipped cleanup step.
            try:
                shutil.rmtree(self._scratch_dir, ignore_errors=False)
            except OSError as exc:
                logger.warning(
                    "Could not remove scratch dir %s: %s", self._scratch_dir, exc
                )

    def _get_cached_by_hash(
        self, filepath: str, content_hash: str
    ) -> Optional[CompiledModuleIR]:
        with self._lock:
            entry = self._cache.get(filepath)
            if entry is None:
                return None
            if entry.content_hash != content_hash:
                return None
            if time.time() - entry.timestamp > self._cache_ttl:
                del self._cache[filepath]
                return None
            return entry.ir

    def _put_cache(
        self, filepath: str, content_hash: str, ir: CompiledModuleIR
    ) -> None:
        if self._cache_ttl <= 0:
            # No cache: an entry would never be read, and a backward clock
            # step could still serve it.
            return
        with self._lock:
            self._cache[filepath] = _CacheEntry(
                ir=ir, content_hash=content_hash, timestamp=time.time()
            )

    def _cancel_if_running(self, filepath: str) -> None:
        with self._lock:
            record = self._active.pop(filepath, None)
            if record is not None:
                # Marked before the kill, so the old waiter reads its end of
                # pipe as superseded, never crashed -- and a queued one never
                # starts.
                record.marker = "superseded"
        if record is not None:
            try:
                if record.proc.is_alive():
                    record.proc.kill()
                    record.proc.join(timeout=2)
            except (OSError, ProcessLookupError, ValueError):
                logger.debug("Could not cancel process for %s", filepath)


def _worker_entry(
    source: str,
    filename: str,
    result_conn: multiprocessing.connection.Connection,
    cwd: Optional[str],
    scratch_dir: str,
    canonical_root: Optional[str] = None,
) -> None:
    """Trampoline into the real worker (avoids pickling issues).

    *canonical_root* defaults to None because the spawned child imports this
    function from the working tree while a running parent, loaded before the
    parameter existed, passes only the five arguments before it.
    """
    from ivy_lsp.core.compilation.worker import compiler_worker

    compiler_worker(source, filename, result_conn, cwd, scratch_dir, canonical_root)
