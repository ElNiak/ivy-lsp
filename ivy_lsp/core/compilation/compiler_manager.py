"""Orchestrates subprocess-based Ivy compilations with caching.

A cached compile is keyed on its include closure: the submitted text and every
file its includes reach, resolved as the compiler resolves them, each by its
real path and the hash of its bytes. The closure is walked at submission and
again before delivery, and a result is stored only when the two walks agree;
every reader walks the closure again before an entry is served. The TTL only
bounds an entry's age.

A delivered result is stale (``closure_changed``) when its include closure
changed between the two walks, or when its own file on disk held the
submitted text at submission and no longer holds it at delivery; a compile of
text the disk did not hold is never checked against it. Of two submissions of
one file, the one asked for later wins, whichever ends its first walk first:
each takes an order when it is asked for, and one that would register after a
later-asked one is delivered ``superseded`` without compiling. Every delivered
result carries its ``submission_order``.

The manager's shutdown marks every compile it holds ``cancelled`` before it
kills any, so a running one is delivered ``cancelled``, never ``crashed``, and a
queued one never starts; every submission after it is delivered ``cancelled``
without compiling. A second shutdown only says who called it. A finalizer, which
can run inside any lock, hands the shutdown to a thread of its own. A caller of
``compile_sync`` can cancel its own compile, which reads ``cancelled`` too.

Each compile runs in a process that leads a session of its own. A compile that
is superseded, timed out or cancelled is ended with every process it started,
with ``cancel_grace`` seconds to stop by itself.

A manager built with ``register_jobs`` (the default; only the Language
Server's own manager keeps it: a compile inside a tool call is that call's
detail) registers each submission as a ``compile:<file>`` job in the progress
registry: ``queued`` with its live queue position, ``running`` once its process
starts (its elapsed time and compile budget count from then, its queue time
kept in ``queued_s``), then ended by its delivered result. A newer submission
of the file replaces the record, and a served cache hit is a ``done`` record
marked ``cache_hit``; a withdrawn submission registers nothing. This manager
never takes its own lock while it holds the registry's.

Thread-safe for concurrent ``compile_async`` calls (semaphore-guarded).
Cache reads and writes are protected by an internal lock; the closure walks
run outside it. Used by AnalysisPipeline for Tier 3 analysis and by bulk
compilation for background model enrichment.
"""

from __future__ import annotations

import atexit
import hashlib
import inspect
import io
import json
import logging
import math
import multiprocessing
import multiprocessing.connection
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.core.compilation.worker import scratch_path_for
from ivy_lsp.infra.observability import LogCategory, get_logger, log_phase
from ivy_lsp.infra.utils.child_python import before_workers_start

logger = get_logger(__name__)

# Cap on the ``reason=`` a failed ``Compilation completed`` record carries.
_REASON_MAX_CHARS = 300

# Seconds past compile_timeout an occupant still counts as in budget, and
# compile_sync still waits for a started compile's result: spawn's start()
# runs before poll()'s budget clock, a process it started may take the whole
# cancel_grace to end before the slot is released, and the waiter walks the
# include closure a second time after the release, before it delivers.
_OCCUPANT_GRACE_S = 10.0

# The cancel_grace that _OCCUPANT_GRACE_S has room for: the default one.
_GRACE_COVERED_S = 5.0

# How often compile_sync looks whether its queued submission has started, and
# whether its caller was cancelled.
_START_POLL_S = 0.1


def _cancel_grace() -> float:
    """Return the seconds a compile that is ended has to stop by itself."""
    # Parent side only: the spawned child imports this module, and must not
    # import the config through it.
    from ivy_lsp.infra.config import get_config

    return get_config().cancel_grace


def _occupant_grace() -> float:
    """Return ``_OCCUPANT_GRACE_S``, longer by what a longer grace takes."""
    return _OCCUPANT_GRACE_S + max(0.0, _cancel_grace() - _GRACE_COVERED_S)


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


# What a walk learns from one closure file: the sha256 of its bytes and the
# include names its text holds; None when it cannot be read, decoded or lexed.
_FileFacts = Optional[Tuple[str, Tuple[str, ...]]]


def stdlib_dir_for_version(version: str) -> Optional[str]:
    """Return Ivy's standard library directory for one language version.

    This is the choice ``ivy_utils.get_std_include_dir`` makes, the smallest
    ``include/<N.M>`` directory at or above *version*, made for the version
    given. Ivy reads its version from a module global that each parse sets
    from the file's ``#lang`` line, so in a long-lived process that global
    names whichever file was parsed last; this function never reads it.

    Args:
        version: A language version as a ``#lang ivyN.M`` header writes it.

    Returns:
        The directory's path, or None when no directory serves *version*.

    Raises:
        ValueError: *version* or a directory name is not dotted integers.
        OSError: Ivy's ``include`` directory cannot be listed.
        ImportError: Ivy cannot be imported.
    """
    import ivy.ivy_utils as iu

    base = os.path.join(os.path.dirname(os.path.abspath(iu.__file__)), "include")
    chosen: Optional[str] = None
    for name in os.listdir(base):
        match = iu.inc_dir_pat.match(name)
        if (
            match
            and match.end() == len(name)
            and iu.version_le(version, name)
            and (chosen is None or iu.version_le(name, chosen))
        ):
            chosen = name
    return os.path.join(base, chosen) if chosen is not None else None


def _language_version(top_text: str) -> str:
    """Return the language version a compile of *top_text* runs under.

    Read as Ivy's ``read_module`` reads it: the first line, stripped, names
    the version after ``#lang ivy`` when anything follows; otherwise Ivy's
    latest version applies.
    """
    import ivy.ivy_utils as iu

    # Universal newlines, as the worker's text-mode read of its scratch file.
    header = io.StringIO(top_text, newline=None).readline().strip()
    if header.startswith("#lang ivy"):
        version = header[len("#lang ivy") :]
        if version.strip() != "":
            return version
    return iu.ivy_latest_language_version


def _include_names(text: str, filename: str) -> Optional[Tuple[str, ...]]:
    """Return the include names in *text* as Ivy lexes them; None on a lex error."""
    # Looked up at each call: the spawned child imports this module.
    from ivy_lsp.core.parsing.token_stream import tokenize_ivy

    stream = tokenize_ivy(text, filename)
    if stream.error_info is not None:
        return None
    tokens = stream.tokens
    # The token after ``include`` is the name whatever its type: a name can
    # lex as a reserved word.
    return tuple(
        str(tokens[index + 1].value)
        for index in range(len(tokens) - 1)
        if tokens[index].type == "INCLUDE"
    )


def _file_facts(path: str) -> _FileFacts:
    """Read *path* once; return its bytes' sha256 and its include names."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        text = data.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.debug("Include closure file %s cannot be read: %s", path, exc)
        return None
    names = _include_names(text, path)
    if names is None:
        return None
    return hashlib.sha256(data).hexdigest(), names


def _disk_holds(path: str, text: str) -> bool:
    """Return whether the file at *path* holds *text*, line ends aside.

    The file's bytes are decoded as UTF-8, and both sides are read with
    universal newlines, as a text-mode read gives them: a client's buffer
    keeps a file's CRLF line ends, while the bulk run's read translates them.
    A file that cannot be read or decoded does not hold it.
    """
    try:
        with open(path, "rb") as f:
            on_disk = f.read().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.debug("Cannot read %s to compare it with its compile: %s", path, exc)
        return False
    return (
        io.StringIO(on_disk, newline=None).read()
        == io.StringIO(text, newline=None).read()
    )


def include_closure_digest(
    top_text: str,
    compile_dir: str,
    *,
    filename: str = "<string>",
    memo: Optional[Dict[str, _FileFacts]] = None,
) -> Optional[str]:
    """Return the digest of the include closure a compile of *top_text* reads.

    Resolution is the compiler's own: every ``include X``, at any depth,
    reads ``X.ivy`` in the compile's directory if it is there, else in Ivy's
    standard library for the language version *top_text*'s ``#lang`` line
    names, else nothing. Each name is resolved once. The digest covers the
    compile's directory, *top_text*, and, for each include name in sorted
    order, the real path and byte hash of the file it reads, or that it
    resolved nowhere. Ivy's own code is not part of it.

    Args:
        top_text: The text the compile is given.
        compile_dir: The directory the compile runs in; empty means the
            process's working directory, as for the compile itself.
        filename: The file *top_text* came from, for log lines only.
        memo: Facts read about closure files, by real path, shared by the
            walks of one many-file check; None reads every file afresh.

    Returns:
        The hex digest, or None when a closure file, *top_text* included,
        cannot be read, decoded or lexed, or when a name is not in the
        compile's directory and the ``#lang`` line's version, read only
        then, is not a version: such a compile is never cached.
    """
    directory = os.path.abspath(compile_dir or os.curdir)
    # Chosen at the first name not in the compile's directory.
    stdlib_dir: Optional[str] = None
    stdlib_chosen = False
    resolved: Dict[str, Optional[Tuple[str, str]]] = {}
    try:
        top_names = _include_names(top_text, filename)
        if top_names is None:
            return None
        pending = list(top_names)
        while pending:
            name = pending.pop()
            if name in resolved:
                continue
            path: Optional[str] = os.path.join(directory, name + ".ivy")
            if not os.path.isfile(path):
                if not stdlib_chosen:
                    stdlib_dir = stdlib_dir_for_version(_language_version(top_text))
                    stdlib_chosen = True
                path = os.path.join(stdlib_dir, name + ".ivy") if stdlib_dir else None
                if path is None or not os.path.isfile(path):
                    resolved[name] = None
                    continue
            real = os.path.realpath(path)
            if memo is not None and real in memo:
                facts = memo[real]
            else:
                facts = _file_facts(real)
                if memo is not None:
                    memo[real] = facts
            if facts is None:
                return None
            sha, names = facts
            resolved[name] = (real, sha)
            pending.extend(names)
    except (OSError, ValueError, ImportError) as exc:
        logger.debug("Include closure of %s cannot be walked: %s", filename, exc)
        return None
    closure: List[List[Optional[str]]] = []
    for name in sorted(resolved):
        found = resolved[name]
        closure.append([name, *found] if found is not None else [name, None])
    payload = json.dumps([directory, top_text, closure])
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class _CacheEntry:
    ir: CompiledModuleIR
    closure_digest: str  # include_closure_digest at submission and delivery
    timestamp: float


@dataclass(eq=False)
class _Submission:
    """One ``compile_async`` submission, queued or running, and its clocks.

    The fields after ``staging`` are written under the manager's lock.
    Records compare by identity, so a record can sit in a set. A submission
    withdrawn behind a newer one of its file is never registered: its record
    has no process, never starts, and has no job.
    """

    filepath: str
    proc: Any  # Process (spawn or fork); None when withdrawn
    staging: str
    token: Optional[int] = None  # its compile:<file> job's; None without one
    started_at: Optional[float] = None  # time.time() at proc.start()
    started_mono: Optional[float] = None  # time.monotonic(), for the budget
    marker: Optional[str] = None  # one of COMPILE_MARKERS, set before a kill
    withdrawn_by: str = ""  # who set the marker: the end of its one error

    def withdraw(self, marker: str, by: str) -> None:
        """Mark this submission; the first marker stays. The caller holds the lock."""
        if self.marker is None:
            self.marker, self.withdrawn_by = marker, by


def _job_id(filepath: str) -> str:
    """Return the id of *filepath*'s job record in the progress registry."""
    return f"compile:{filepath}"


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
        register_jobs: bool = True,
    ) -> None:
        """Initialize compiler manager with cache and concurrency settings.

        Args:
            staging_dir: The flat staging root, or None.
            timeout: Seconds one compile may run before it is killed.
            cache_ttl: Seconds a cached result may be served at most, while
                its include closure is unchanged; 0 or less stores nothing.
            max_concurrent: How many compile subprocesses may run at once.
            resolver: The workspace's ``IncludeResolver``. It is read here in
                the parent, at each submission, to choose the compile's
                directory; it never crosses the spawn boundary. None keeps
                the flat root (when it stages the basename) or the file's
                own directory.
            queue_timeout: Seconds the queue may go without releasing a slot,
                with no compile inside its budget, before a waiter fails
                ``queue_timeout``.
            register_jobs: Whether each submission registers a
                ``compile:<file>`` job in the progress registry. Only the
                Language Server's own manager does; a manager a tool call
                compiles through passes False, and the call shows the
                compile in its own record's detail instead.
        """
        # Imported here, on the parent side: a spawned child imports this
        # module to find _worker_entry, and the registry imports the config.
        from ivy_lsp.infra.progress import progress

        self._jobs = progress if register_jobs else None
        self._staging_dir = staging_dir
        self._resolver = resolver
        self._timeout = timeout
        self._cache_ttl = cache_ttl
        self._max_concurrent = max_concurrent
        self._queue_timeout = queue_timeout
        self._cache: Dict[str, _CacheEntry] = {}
        # Reentrant: where no thread can be started, a finalizer shuts the
        # manager down on the thread that collects, which can hold this lock.
        self._lock = threading.RLock()
        self._active: Dict[str, _Submission] = {}
        # The order of each submission, taken when the caller asks: one count
        # per manager, compared only between submissions of one file. Per
        # file, the newest order that registered or was served; it outlives
        # _active, so an older submission still withdraws itself behind a
        # newer one that has already finished. Both written under self._lock.
        self._next_order = 0
        self._newest_order: Dict[str, int] = {}
        # Set by shutdown(), under self._lock: every submission after it is
        # withdrawn cancelled where it would register.
        self._shut_down = False
        # The started submissions holding a slot, superseded ones included
        # (those leave _active): the stall clock's occupants.
        self._slot_holders: Set[_Submission] = set()
        # Bounded, so a release without an acquire raises instead of
        # silently widening the pool.
        self._semaphore = threading.BoundedSemaphore(max(1, max_concurrent))
        # The stall clock's reference, and the "last moved" a queued job's
        # detail reads: the last slot release (or construction). Written
        # under self._lock.
        self._last_slot_released_mono = time.monotonic()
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

        The call first takes the submission's order, then walks *source*'s
        include closure, on the calling thread, and looks the file up in the
        cache. Of two submissions of one file, the one asked for later wins,
        whichever ends its walk first: an older one that would register
        after a newer one registered or was served is delivered
        ``superseded`` on a thread of its own, without compiling, and so is a
        cache hit asked for before it. After the manager's ``shutdown``, every
        submission is delivered ``cancelled`` the same way, without compiling.
        A served cache hit -- an entry stored under the same closure --
        supersedes a running or queued submission of the same file, as a
        compile does, then calls *callback* on the calling thread. Every other
        result -- success, compile error, crash, compile timeout, queue stall,
        superseded, cancelled -- is delivered once, on the
        submission's waiter thread, after its slot (if it won one) is
        released. The closure is walked again before delivery, and the result
        says ``closure_changed`` when that walk no longer matches the digest
        the submission's walk made (never when that walk made none), or when
        the file on disk held the submitted text at submission and no longer
        holds it at delivery; a served hit is checked against the disk too.
        Every delivered result carries its ``submission_order``.

        Args:
            source: The file's text, compiled from the scratch dir.
            filepath: The file the compile is for; a submission of the same
                path asked for later supersedes this one.
            callback: Receives the one result. If it raises on the waiter
                thread, the error is logged and it is not called again; on a
                served cache hit it runs on the calling thread and its
                exception propagates to the caller.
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
            The submission's record, or None on a served cache hit
            (*callback* has already run, on the calling thread). A withdrawn
            submission returns its record unregistered: it never starts, and
            its ``superseded`` result is delivered on a thread of its own.
        """
        # Taken first, when the caller asks, before anything that may wait.
        with self._lock:
            self._next_order += 1
            order = self._next_order

        # Names the scratch file; the worker computes the same name.
        content_hash = hashlib.sha256(source.encode()).hexdigest()

        # Parent side only: the spawned child imports this module from the
        # working tree to find _worker_entry, and must not import the
        # environment module (and its config) through it. The verification
        # module imports neither; only the parent does its staging lookup.
        from ivy_lsp.core.environment import canonical_root_for_workers
        from ivy_lsp.core.verification import staging_target_for

        # The one staging lookup ivy_check and ivyc use, resolved here in the
        # parent: the child gets a plain directory, never the resolver.
        target, staging = staging_target_for(
            filepath, self._staging_dir, self._resolver
        )
        cwd = os.path.dirname(target)

        # Read before the first walk: the result is checked against the disk
        # at delivery only when the file held the submitted text from the
        # start. A compile of text the disk did not hold (an overlay of
        # unsaved text) is never checked against it.
        held = _disk_holds(filepath, source)

        # On the caller's thread, outside the lock: the entry is served only
        # while every file the compile read is unchanged. A walk that fails
        # leaves this compile uncached, never the caller without a compile.
        digest_at_submit: Optional[str]
        try:
            digest_at_submit = include_closure_digest(source, cwd, filename=filepath)
        except Exception as exc:
            logger.warning(
                "Could not walk the include closure of %s; it compiles uncached: %s",
                filepath,
                exc,
                exc_info=True,
            )
            digest_at_submit = None
        cached = self._cached_entry(filepath, digest_at_submit)
        if cached is not None:
            # A hit takes its place among the file's submissions as a compile
            # does: behind a newer one it withdraws itself; otherwise an older
            # one still running or queued is withdrawn, as a compile would
            # withdraw it.
            with self._lock:
                withdrawn, superseded = self._claim_newest(filepath, order)
            if withdrawn:
                return self._deliver_withdrawn(
                    filepath, staging, order, callback, withdrawn
                )
            self._end(superseded)
            self._register_cache_hit(filepath, staging, order)
            log_phase(
                logger,
                category=LogCategory.PERFORMANCE,
                phase="compile",
                message="Compiler cache hit",
                data={"filepath": filepath},
                level=logging.DEBUG,
            )
            # The disk is read last before delivery, as a waiter reads it;
            # the entry itself is left as it is.
            moved = held and not _disk_holds(filepath, source)
            callback(replace(cached, submission_order=order, closure_changed=moved))
            return None

        before_workers_start()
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

            # The order check, the supersession and the registration are one
            # section: no other submission of the file registers between them,
            # so the job record is always the newest submission's.
            with self._lock:
                withdrawn, superseded = self._claim_newest(filepath, order)
                if not withdrawn:
                    sub = _Submission(filepath=filepath, proc=proc, staging=staging)
                    # Begun before the submission is active: a registry call
                    # that raises leaves no active entry that no waiter ends.
                    if self._jobs is not None:
                        sub.token = self._jobs.begin(
                            _job_id(filepath),
                            "job",
                            "compile",
                            phase="queued",
                            detail=self._queued_detail(sub),
                            budget=self._timeout,
                            extra={"staging": staging, "submission_order": order},
                            # Two clocks: the queue from now,
                            # the compile budget from the process start.
                            run_clock=True,
                        )
                    self._active[filepath] = sub
                    if self._shut_down:
                        # It ran in this section, on this thread.
                        sub.withdraw("cancelled", "the compiler manager's shutdown")
        except Exception:
            parent_conn.close()
            child_conn.close()
            raise
        if withdrawn:
            # Never started: its pipe and its process go unused.
            parent_conn.close()
            child_conn.close()
            return self._deliver_withdrawn(
                filepath, staging, order, callback, withdrawn
            )
        # Outside the lock: ending it may take a while.
        self._end(superseded)
        try:

            def _wait() -> None:
                dispatched = False
                storable = False
                try:
                    # A stall never won a slot, so it never reaches _dispatch
                    # and its release.
                    ir = self._await_slot(sub)
                    if ir is None:
                        dispatched = True
                        ir, storable = self._dispatch(
                            sub, parent_conn, child_conn, content_hash
                        )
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
                    storable = False
                # Walked again once the slot is released, before delivery: a
                # closure file that changed after the first walk may have
                # been read by the child in either state, so the result is
                # kept only when both walks agree. It is delivered either way.
                try:
                    digest_at_delivery = include_closure_digest(
                        source, cwd, filename=filepath
                    )
                except Exception as exc:
                    logger.warning(
                        "Could not walk the include closure of %s again; "
                        "its result is not cached: %s",
                        filepath,
                        exc,
                        exc_info=True,
                    )
                    digest_at_delivery = None
                closure_unchanged = (
                    digest_at_submit is not None
                    and digest_at_submit == digest_at_delivery
                )
                if closure_unchanged and storable:
                    self._put_cache(sub, digest_at_submit, ir)
                # Read last before delivery, and never for the store: the
                # entry stays keyed on the submitted text. A file that held
                # that text at submission and no longer does has moved on.
                moved = held and not _disk_holds(filepath, source)
                # No digest at submission: the closure is never read as changed.
                closure_changed = (
                    digest_at_submit is not None and not closure_unchanged
                ) or moved
                ir = replace(
                    ir, submission_order=order, closure_changed=closure_changed
                )
                # Ended before the callback runs, so a caller handed the
                # result reads its job ended too; delivered even when the
                # registry raises, so no waiter waits for a result that never
                # comes.
                try:
                    self._finish_job(sub, ir)
                finally:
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
            # No waiter will end the job it registered.
            if sub.token is not None and self._jobs is not None:
                self._jobs.finish(
                    _job_id(filepath), "failed", detail="crashed", token=sub.token
                )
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
        ``_occupant_grace()``, whatever its process's liveness: a holder whose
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
                and now - record.started_mono < self._timeout + _occupant_grace()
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
    ) -> Tuple[CompiledModuleIR, bool]:
        """Run *sub* on the slot it won; free the slot on every exit.

        Args:
            sub: The submission, holding a slot.
            parent_conn: The parent's end of the result pipe.
            child_conn: The child's end, closed here once the child owns it.
            content_hash: The source's hash, naming the scratch file.

        Returns:
            The submission's one result, and whether it may be cached: a real
            result of the child, received while no newer submission had
            marked this one.
        """
        filepath = sub.filepath
        try:
            return self._run(sub, parent_conn, child_conn)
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
            crashed = CompiledModuleIR.empty(
                filepath, errors=[str(exc)], duration=0.0, cause="crashed"
            )
            return crashed, False
        finally:
            # One scratch file per compile (worker.scratch_path_for
            # computes the same path the worker wrote to); this
            # runs on every path -- success, timeout (the process is
            # ended), and dispatch failure alike.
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
                self._semaphore.release()

    def _run(
        self,
        sub: _Submission,
        parent_conn: Any,
        child_conn: Any,
    ) -> Tuple[CompiledModuleIR, bool]:
        """Start *sub*'s process unless it was superseded, and read its result.

        Returns:
            The result, and whether it may be cached (as ``_dispatch`` says).
        """
        filepath, proc = sub.filepath, sub.proc
        started_mono = time.monotonic()
        with self._lock:
            marker = sub.marker
            if marker is None:
                sub.started_at = time.time()
                sub.started_mono = started_mono
                self._slot_holders.add(sub)
                if sub.token is not None and self._jobs is not None:
                    self._jobs.update(
                        _job_id(filepath),
                        phase="running",
                        detail=None,
                        token=sub.token,
                    )
        if marker is not None:
            # Marked while still queued (superseded, or cancelled by the
            # shutdown or its caller): the compile is skipped.
            _log_marked(filepath, marker, sub.staging)
            skipped = CompiledModuleIR.empty(
                filepath,
                errors=[f"Compilation {marker} before it started"],
                duration=0.0,
                marker=marker,
            )
            return skipped, False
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
            # Marked while start() ran: the newer submission, the caller or the
            # shutdown found no live process to end, so it is ended here and
            # the end of pipe reads as marked.
            self._end([sub])
        child_conn.close()
        if parent_conn.poll(self._timeout):
            return self._receive(sub, parent_conn, started_mono)
        return self._kill_timed_out(sub, parent_conn), False

    def _receive(
        self,
        sub: _Submission,
        parent_conn: Any,
        started_mono: float,
    ) -> Tuple[CompiledModuleIR, bool]:
        """Read the child's result.

        Returns:
            The result, and whether it may be cached: only a real IR (a
            success or a compile error) of a submission no newer one marked.
            The waiter stores it, after the slot is released.
        """
        filepath, staging = sub.filepath, sub.staging
        # The cause is set here, by the path taken, before the result is
        # delivered -- never read from error text.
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
            # A marked submission's real result is still delivered, unmarked,
            # but never cached: a newer source owns the file.
            _log_completed(ir, filepath, staging)
            return ir, marker is None
        # A crash shape is never cached: it is delivered once and the next
        # request compiles again.
        if marker is not None:
            _log_marked(filepath, marker, staging)
            withdrawn = CompiledModuleIR.empty(
                filepath,
                errors=[f"Compilation {marker} by {sub.withdrawn_by}"],
                duration=time.monotonic() - started_mono,
                marker=marker,
            )
            return withdrawn, False
        if end_of_pipe:
            logger.warning(
                "Compilation subprocess crashed for %s (EOFError on pipe)",
                filepath,
            )
        ir = CompiledModuleIR.empty(
            filepath, errors=[crash], duration=self._timeout, cause="crashed"
        )
        _log_completed(ir, filepath, staging)
        return ir, False

    def _kill_timed_out(self, sub: _Submission, parent_conn: Any) -> CompiledModuleIR:
        """End a compile that outran ``timeout``; its result is never cached."""
        filepath, staging = sub.filepath, sub.staging
        self._end([sub])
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

    def compile_sync(
        self,
        source: str,
        filepath: str,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> CompiledModuleIR:
        """Compile *source* and wait for its one result.

        The wait ends on the submission's delivery. While the submission is
        queued, the queue's stall clock bounds it, so no clock of this
        method's own runs. Five deliveries never start a compile: a served
        cache hit (delivered before this method waits), a stall
        (``queue_timeout``), a supersession or a shutdown while queued, a
        withdrawal behind a newer submission of the same file, which a cache
        hit can be too, and a refusal after the manager's shutdown; the last
        three carry the ``superseded`` or ``cancelled`` marker. When one of two
        concurrent calls on one file is withdrawn, it is the one that asked
        first.
        Once the compile starts, the compile budget bounds it; as a safety
        net, a started compile not delivered ``timeout`` plus
        ``_occupant_grace()`` seconds after its start returns "Compilation did
        not complete".

        Args:
            source: The file's text.
            filepath: The file the compile is for; a submission of the same
                path asked for later supersedes this one.
            cancelled: Asked while this waits; once it answers true, this call's
                compile alone is withdrawn ``cancelled``. One that runs is ended
                with every process it started, before this returns.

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
            deadline = math.inf
            # Delivery first: a wait on a set event returns at once.
            while time.monotonic() < deadline and not event.wait(_START_POLL_S):
                if cancelled is not None and cancelled():
                    cancelled = None
                    if not self._cancel(sub):
                        return CompiledModuleIR.empty(
                            filepath,
                            errors=["Compilation cancelled before it started"],
                            marker="cancelled",
                        )
                if deadline == math.inf:
                    with self._lock:
                        started = sub.started_mono
                    if started is not None:
                        deadline = started + self._timeout + _occupant_grace()
        return result_holder[0] or CompiledModuleIR.empty(
            filepath, errors=["Compilation did not complete"], duration=0.0
        )

    def queue_position(self, filepath: str) -> Optional[int]:
        """Return where *filepath*'s submission stands in the queue now.

        Args:
            filepath: The file the submission is for.

        Returns:
            1 + the submissions registered before it that are still queued,
            or None when no submission of *filepath* is queued (none is
            registered, or it has started).
        """
        with self._lock:
            sub = self._active.get(filepath)
            return None if sub is None else self._queue_position_locked(sub)

    def _queue_position_locked(self, sub: _Submission) -> Optional[int]:
        """Return *sub*'s queue position, as ``queue_position``; caller holds the lock.

        ``_active`` keeps registration order: a registration pops the file's
        older entry before it inserts its own.
        """
        if sub.started_at is not None:
            return None
        ahead = 0
        for record in list(self._active.values()):
            if record is sub:
                return ahead + 1
            if record.started_at is None:
                ahead += 1
        return None

    def _queued_detail(self, sub: _Submission) -> Callable[[], Optional[str]]:
        """Return the detail of *sub*'s job while it is queued, read live.

        The registry calls it outside its own lock, and it takes this
        manager's, so the registry's lock is never held around this one, unless a
        finalizer that can start no thread shuts the manager down inside a
        registry call.
        """

        def detail() -> Optional[str]:
            with self._lock:
                position = self._queue_position_locked(sub)
                moved = int(time.monotonic() - self._last_slot_released_mono)
            if position is None:
                return None
            return f"queue position {position}, last moved {moved} s ago"

        return detail

    def _finish_job(self, sub: _Submission, ir: CompiledModuleIR) -> None:
        """End *sub*'s job by its delivered result, when it registered one.

        A ``cancelled`` marker ends it ``cancelled``, a ``superseded`` one
        ``cancelled`` with detail ``superseded``; no cause ends it ``done``,
        and any other cause ``failed``, the cause its detail. A newer
        submission of the file has replaced the record when its token
        differs, and the registry then ignores this.
        """
        if sub.token is None or self._jobs is None:
            return
        if ir.marker == "cancelled":
            phase, detail = "cancelled", None
        elif ir.marker == "superseded":
            phase, detail = "cancelled", "superseded"
        elif ir.cause is None:
            phase, detail = "done", None
        else:
            phase, detail = "failed", ir.cause
        self._jobs.finish(_job_id(sub.filepath), phase, detail=detail, token=sub.token)

    def _register_cache_hit(self, filepath: str, staging: str, order: int) -> None:
        """Register a served cache hit as a ``done`` job marked ``cache_hit``.

        Nothing is registered once a newer submission of the file claimed
        it after this hit did: the record is that one's.

        Args:
            filepath: The file the hit is for.
            staging: The staging lookup's label.
            order: The hit's submission order.
        """
        if self._jobs is None:
            return
        with self._lock:
            if self._newest_order.get(filepath) != order:
                return
            # Never queued and ended at once: it keeps the begin clock, with
            # no run clock and no queued_s.
            token = self._jobs.begin(
                _job_id(filepath),
                "job",
                "compile",
                extra={"staging": staging, "submission_order": order},
            )
            self._jobs.finish(
                _job_id(filepath),
                "done",
                detail=None,
                extra={"cache_hit": True},
                token=token,
            )

    def get_stats(self) -> Dict[str, Any]:
        """Return cache/process statistics under the internal lock."""
        with self._lock:
            return {
                "cachedFiles": len(self._cache),
                "activeProcesses": len(self._active),
                "maxConcurrent": self._max_concurrent,
            }

    def get_cached(self, filepath: str) -> Optional[CompiledModuleIR]:
        """Return the cached IR for *filepath* while its include closure holds.

        The file is read from disk as the bulk compile reads it, and its
        include closure is walked from the compile's directory, outside the
        lock. The entry is served only when that walk matches the one it was
        stored under, within the TTL; a stale entry reads as absent.

        Args:
            filepath: The file the compile was for.

        Returns:
            The cached IR, or None when there is no entry, it is older than
            the TTL, the file or a closure file cannot be read or lexed, or
            any file the compile read has changed.
        """
        return self._cached_entry(filepath, self._closure_digest_on_disk(filepath))

    def cached_count(
        self,
        filepaths: Iterable[str],
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> int:
        """Count the files ``get_cached`` would serve, reading each file once.

        Within this one call, a file several closures share is read, hashed
        and lexed once, and each distinct path is looked up once. Nothing
        learnt here outlives the call: the next one reads every file afresh.

        Args:
            filepaths: The files to look up; a path given twice counts twice.
            cancelled: Asked before each file; once it answers true, that file
                and the rest are not looked up.

        Returns:
            How many of the files looked up have an entry whose include closure
            is unchanged and which is within the TTL: of all of *filepaths*,
            unless *cancelled* cut the count short.
        """
        memo: Dict[str, _FileFacts] = {}
        served: Dict[str, bool] = {}
        count = 0
        for filepath in filepaths:
            if cancelled is not None and cancelled():
                break
            if filepath not in served:
                digest = self._closure_digest_on_disk(filepath, memo)
                served[filepath] = self._cached_entry(filepath, digest) is not None
            count += served[filepath]
        return count

    def invalidate(self, filepath: str) -> None:
        """Remove cached compilation for *filepath*."""
        with self._lock:
            self._cache.pop(filepath, None)

    def invalidate_all(self) -> None:
        """Forget every cached compilation.

        A compile already running still delivers, and its result is stored as
        any other result is.
        """
        with self._lock:
            self._cache.clear()

    def invalidate_dependents(self, filepath: str, include_graph: Any) -> None:
        """Invalidate *filepath* and all files that directly include it."""
        self.invalidate(filepath)
        if hasattr(include_graph, "get_included_by"):
            for includer in include_graph.get_included_by(filepath):
                self.invalidate(includer)

    def shutdown(self) -> None:
        """Withdraw every compile, kill the started ones, remove the scratch dir.

        Every registered compile, running or still queued, is marked
        ``cancelled`` under the lock before any kill: a running one's waiter
        reads its end of pipe as ``cancelled``, never ``crashed``, and a
        queued one never starts. Every submission after the shutdown is
        withdrawn ``cancelled`` where it would register, and starts no child.

        A second call kills nothing and removes nothing: it writes one INFO
        line naming its caller and returns.
        """
        with self._lock:
            again = self._shut_down
            self._shut_down = True
        if again:
            # Before the try below, whose finally would remove the scratch
            # dir a second time.
            frame = inspect.currentframe()
            caller = frame.f_back if frame is not None else None
            name = (
                f"{caller.f_globals.get('__name__', '?')}.{caller.f_code.co_name}"
                if caller is not None
                else "an unknown caller"
            )
            del frame, caller
            logger.info(
                "Compiler manager shutdown called again by %s; nothing to do", name
            )
            return
        try:
            with self._lock:
                records = list(self._active.values())
                for record in records:
                    # Marked before any kill, as _claim_newest marks a
                    # superseded one: a running compile's waiter reads its end
                    # of pipe as cancelled, never crashed, and a queued one
                    # never starts.
                    record.withdraw("cancelled", "the compiler manager's shutdown")
                self._active.clear()
                self._cache.clear()
            # Outside the lock to avoid deadlock with _wait threads
            # that need to acquire _lock in their finally block.
            # A finalizer that can start no thread can run this on one that
            # holds the lock. Those threads then wait until the processes are
            # gone, for ``_end`` needs none of them.
            self._end(records)
        finally:
            # Must run even if ending the processes above hit something
            # unexpected -- an orphaned scratch dir is a resource leak,
            # not just a skipped cleanup step.
            try:
                shutil.rmtree(self._scratch_dir, ignore_errors=False)
            except OSError as exc:
                logger.warning(
                    "Could not remove scratch dir %s: %s", self._scratch_dir, exc
                )

    def shutdown_from_finalizer(self) -> None:
        """Shut the manager down from a finalizer, such as ``weakref.finalize``'s.

        Python runs a finalizer on any thread that allocates, inside whatever
        locks that thread holds. So the shutdown, which takes the manager's lock
        and waits for the compiles to end, gets a thread of its own, and this
        returns at once. When it returns before the exit's callbacks begin, the
        exit waits for that thread, so no compile outlives the process. Nothing
        waits for the thread of a later call on another thread than the main one.

        On the main thread at the exit, and where no thread can be started, the
        shutdown is over when this returns. An owner that can be alive at the
        exit registers its finalizer with ``atexit`` too: ``weakref``'s own exit
        callback can run after the sweep of ``multiprocessing``'s children, which
        ends a compile and leaves what it started.
        """
        main = threading.main_thread()
        if threading.current_thread() is main and not main.is_alive():
            # The exit has begun. Nothing would wait for a thread that one of
            # its callbacks starts: it would leave the compiles' processes.
            self.shutdown()
            return
        # A daemon: up to Python 3.12, the start of any other thread waits for a
        # lock of ``threading``'s that is not reentrant and that this thread can
        # hold.
        thread = threading.Thread(
            target=self.shutdown, daemon=True, name="compiler-manager-shutdown"
        )
        try:
            thread.start()
        except RuntimeError:
            self.shutdown()
            return
        # Runs before the exit's sweep of ``multiprocessing``'s children, which
        # would end a compile and leave what it started.
        atexit.register(thread.join)

    def _closure_digest_on_disk(
        self, filepath: str, memo: Optional[Dict[str, _FileFacts]] = None
    ) -> Optional[str]:
        """Walk the include closure of *filepath* as it reads on disk now.

        Read in text mode, as the bulk compile reads a file before it
        submits it, so an unchanged file walks to the digest it was stored
        under. None when the file cannot be read.
        """
        try:
            with open(filepath) as f:
                source = f.read()
        except (OSError, UnicodeDecodeError) as exc:
            logger.debug("Cannot read %s to check its compile: %s", filepath, exc)
            return None
        # Parent side only, as in _submit.
        from ivy_lsp.core.verification import staging_target_for

        target, _ = staging_target_for(filepath, self._staging_dir, self._resolver)
        return include_closure_digest(
            source, os.path.dirname(target), filename=filepath, memo=memo
        )

    def _cached_entry(
        self, filepath: str, closure_digest: Optional[str]
    ) -> Optional[CompiledModuleIR]:
        """Return the entry for *filepath* stored under *closure_digest*.

        The caller walks the closure first, outside the lock. No digest is a
        miss; an entry older than the TTL is dropped.
        """
        with self._lock:
            entry = self._cache.get(filepath)
            if entry is None:
                return None
            if time.time() - entry.timestamp > self._cache_ttl:
                self._cache.pop(filepath, None)
                return None
            if closure_digest is None or entry.closure_digest != closure_digest:
                return None
            return entry.ir

    def _put_cache(
        self,
        sub: _Submission,
        closure_digest: Optional[str],
        ir: CompiledModuleIR,
    ) -> None:
        """Store *ir* for *sub*'s file under *closure_digest*.

        Nothing is stored without a digest, by a manager with no cache, or
        for a submission a newer one has marked: a newer source owns the file.
        """
        if self._cache_ttl <= 0:
            # No cache: an entry would never be read, and a backward clock
            # step could still serve it.
            return
        if closure_digest is None:
            return
        with self._lock:
            if sub.marker is not None:
                return
            self._cache[sub.filepath] = _CacheEntry(
                ir=ir, closure_digest=closure_digest, timestamp=time.time()
            )

    def _claim_newest(
        self, filepath: str, order: int
    ) -> Tuple[Optional[str], List[_Submission]]:
        """Make *order* the newest submission of *filepath*, unless it is withdrawn.

        The caller holds ``self._lock``. After the manager's shutdown every
        submission is withdrawn ``cancelled``, and it takes no order and
        supersedes nothing. Otherwise a submission asked for later that has
        registered or been served wins: this one is withdrawn ``superseded``,
        and it supersedes nothing. Otherwise *order* becomes the file's
        newest, and an older registration still queued or running leaves
        ``_active`` marked ``superseded``.

        Args:
            filepath: The file the submission is for.
            order: The submission's order, taken when the caller asked.

        Returns:
            The marker this submission is withdrawn with, or None when it
            stands, and the registration it superseded, if any, for the
            caller to end outside the lock.
        """
        if self._shut_down:
            return "cancelled", []
        newest = self._newest_order.get(filepath)
        if newest is not None and newest > order:
            return "superseded", []
        self._newest_order[filepath] = order
        record = self._active.pop(filepath, None)
        if record is not None:
            # Marked before the kill, so the old waiter reads its end of
            # pipe as superseded, never crashed -- and a queued one never
            # starts.
            record.withdraw("superseded", "a newer submission")
        return None, [record] if record is not None else []

    def _end(self, records: Iterable[_Submission]) -> None:
        """End the processes of *records* that run, each with all it started.

        Called outside the lock: it waits until they are gone, for
        ``cancel_grace`` and a few seconds more at the longest. A process that
        never started or has already ended is left alone.
        """
        # Parent side only, as in _cancel_grace.
        from ivy_lsp.infra.utils.async_subprocess import terminate_workers

        started = {r.proc: r.filepath for r in records if r.proc is not None}
        if not started:
            # A manager's shutdown can run in a finalizer, at any point of a
            # thread, so with nothing to end it asks for no configuration.
            return
        for proc in terminate_workers(started, _cancel_grace()):
            logger.warning(
                "The compile of %s was ended, but its process, "
                "or one it started, still runs",
                started[proc],
            )

    def _cancel(self, sub: _Submission) -> bool:
        """Withdraw *sub* for its caller, and end its process if it runs.

        Returns:
            Whether it had started: only then is its result about to come. A
            queued one's waits for a slot, though the compile is skipped.
        """
        with self._lock:
            sub.withdraw("cancelled", "its caller")
            if self._active.get(sub.filepath) is sub:
                self._active.pop(sub.filepath, None)
            started = sub.started_mono is not None
        self._end([sub])
        return started

    def _deliver_withdrawn(
        self,
        filepath: str,
        staging: str,
        order: int,
        callback: Callable[[CompiledModuleIR], None],
        marker: str,
    ) -> _Submission:
        """Deliver a withdrawn submission's result, on a thread of its own.

        The submission never registers and never starts. Its result, marked
        *marker* (``superseded`` behind a newer submission of its file,
        ``cancelled`` after the manager's shutdown), is delivered once,
        without waiting for a slot, on a thread named as a waiter is, so the
        caller's thread never reads it as a cache hit.

        Args:
            filepath: The file the submission was for.
            staging: The staging lookup's label, for the log record.
            order: The submission's order.
            callback: Receives the one result.
            marker: The marker ``_claim_newest`` withdrew it with.

        Returns:
            The submission's record, unregistered, so that ``compile_sync``
            waits for the delivery.
        """
        sub = _Submission(filepath=filepath, proc=None, staging=staging, marker=marker)
        withdrawn = CompiledModuleIR.empty(
            filepath,
            errors=[f"Compilation {marker} before it started"],
            marker=marker,
        )

        def _deliver() -> None:
            try:
                _log_marked(filepath, marker, staging)
            finally:
                # Whatever the log does: a wait on a record that never starts
                # has no deadline.
                _deliver_once(
                    callback, replace(withdrawn, submission_order=order), filepath
                )

        threading.Thread(
            target=_deliver,
            daemon=True,
            name=f"ivy-compile-{os.path.basename(filepath)}",
        ).start()
        return sub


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

    A profiled server's tool runs in this compile's process too, and its
    profile is saved when the compile ends (ivy-lsp-performance ticket 13).
    """
    from ivy_lsp.core.compilation.worker import compiler_worker
    from ivy_lsp.infra.observability.profile import save_active, start_child_profile
    from ivy_lsp.infra.utils.process import lead_own_session

    lead_own_session()
    start_child_profile()
    try:
        compiler_worker(source, filename, result_conn, cwd, scratch_dir, canonical_root)
    finally:
        save_active()
