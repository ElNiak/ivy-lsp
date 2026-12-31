"""Process utilities for multi-process worker pools."""

from __future__ import annotations

import contextlib
import math
import multiprocessing
import multiprocessing.connection
import os
import signal
import sys
import threading
import time
from concurrent.futures import Future, wait
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.child_python import use_the_library_of_z3s_package

if TYPE_CHECKING:
    from concurrent.futures import ProcessPoolExecutor

logger = get_logger(__name__)

#: What a process pool raises when the system refuses to start it, or to start
#: one of its workers: an ``OSError`` where that is not allowed, as in a sandbox,
#: ``NotImplementedError`` where the system has too few semaphores.
#: :func:`submit_to_pool` and :func:`wait_in_pool` raise one too, for a pool with no
#: thread to manage it. The deep index and the index build then read their files
#: themselves, one after the other.
POOL_REFUSALS = (OSError, NotImplementedError)

#: How often a wait looks whether the thread that manages the pool still runs.
_MANAGED_CHECK_SECONDS = 1.0


def submit_to_pool(
    pool: ProcessPoolExecutor, call: Callable[..., Any], /, *args: Any, **kwargs: Any
) -> Future:
    """Hand *call* to a process pool; a pool refused its managing thread is refused.

    At its first call a pool starts a worker, then the thread that manages it. No
    call is ever run when the system refuses that thread, so the caller gets one of
    :data:`POOL_REFUSALS`, as it does once that thread has ended early.

    Args:
        pool: The pool. :func:`no_worker_left` ends its worker.
        call: The function a worker runs.
        *args: Its arguments.
        **kwargs: Its keyword arguments.

    Returns:
        The call's place in the pool.

    Raises:
        OSError: The system refuses the pool a worker or the thread that manages it,
            or that thread has ended early.
        RuntimeError: The pool broke, or takes no more calls.
    """
    # With no thread to read it, the pipe that wakes the managing thread fills up, and
    # the pool then waits for ever. A broken or closed pool says so itself.
    manager = getattr(pool, "_executor_manager_thread", None)
    if manager is not None and not manager.is_alive():
        if not getattr(pool, "_shutdown_thread", False):
            raise BlockingIOError("the thread that manages the process pool has ended")
    try:
        return pool.submit(call, *args, **kwargs)
    except RuntimeError as exc:
        if "can't start new thread" not in str(exc):
            raise
        raise BlockingIOError(str(exc)) from exc


def wait_in_pool(
    pool: ProcessPoolExecutor, future: Future, timeout: Optional[float] = None
) -> bool:
    """Wait for a call that a process pool took, for as long as the pool is managed.

    The thread that manages a pool starts a second one, which feeds the pool's queue.
    When the system refuses that one, the managing thread ends. On Python 3.11 no call
    then gets a result, and a plain wait never returns; Python 3.13 breaks the pool.
    So this one looks at the managing thread too.

    Args:
        pool: The pool.
        future: The call's place in it.
        timeout: Seconds to wait; for as long as the call takes when ``None``.

    Returns:
        Whether the call has ended.

    Raises:
        BlockingIOError: The thread that manages the pool has ended, but not the
            call.
    """
    end = math.inf if timeout is None else time.monotonic() + timeout
    while True:
        # Read before the wait: where this thread ended as it should, each call has
        # ended by then too. The pool has no public name for it.
        manager = getattr(pool, "_executor_manager_thread", None)
        managed = manager is None or manager.is_alive()
        left = max(0.0, end - time.monotonic())
        if wait([future], min(left, _MANAGED_CHECK_SECONDS) if managed else 0).done:
            return True
        if not managed:
            raise BlockingIOError("the thread that manages the process pool has ended")
        if left <= _MANAGED_CHECK_SECONDS:
            return False


@contextlib.contextmanager
def no_worker_left(pool: ProcessPoolExecutor) -> Iterator[None]:
    """Close a process pool at the end of the block, and leave none of its workers.

    The thread that manages a pool ends the workers. When the system refused it, or
    it ended early, they would wait for ever, and Python waits for them at its own
    end. A call that no worker has yet is dropped: a block that ends before its calls
    do was stopped or lost the pool, and nobody reads their results.

    Args:
        pool: The pool. It takes no more calls after the block.

    Yields:
        Nothing.
    """
    try:
        yield
    finally:
        # The pool has no public name for these, and forgets them once closed.
        manager = getattr(pool, "_executor_manager_thread", None)
        workers = list((getattr(pool, "_processes", None) or {}).values())
        # A thread that was refused cannot be waited for.
        started = manager is None or manager.ident is not None
        pool.shutdown(wait=started, cancel_futures=True)
        for worker in workers:  # Where that thread did its work, each has ended.
            worker.kill()
            worker.join()


def _wait_for_parent_exit() -> bool:
    """Block until this process's ``multiprocessing`` parent has exited.

    Waits on the parent's sentinel: the read end of a pipe whose write end
    only the parent holds, so it turns readable (EOF) when the parent dies,
    however it dies -- and at once if it died before this call.

    Returns:
        False when this process has no ``multiprocessing`` parent, else True
        once the parent is gone.
    """
    parent = multiprocessing.parent_process()
    if parent is None:
        return False
    multiprocessing.connection.wait([parent.sentinel])
    return True


def _save_profile() -> None:
    """Save this worker's profile, if a profiled run started one, before ``os._exit``.

    ``save_active`` never raises; it is imported here, not at module top, for
    the reason ``worker_init`` gives (ivy-lsp-performance ticket 13).
    """
    from ivy_lsp.infra.observability.profile import save_active

    save_active()


def exit_when_parent_dies(
    wait_for_parent_exit: Callable[[], bool] = _wait_for_parent_exit,
    exit_: Callable[[int], None] = os._exit,
) -> Optional[threading.Thread]:
    """Start a daemon thread that ends this process once its parent is gone.

    A pool worker blocks forever on its call queue when the server dies
    without shutting the pool down: the server's signal path ends in
    ``os._exit``, which skips the ``concurrent.futures`` exit hook, and the
    worker holds both ends of the queue's pipe, so it never reads EOF. macOS
    has no parent-death signal, so the worker waits on its parent's sentinel
    instead. Polling ``os.getppid()`` against the PID seen at start is not
    enough: a parent killed while the worker was still importing leaves a
    worker that records PID 1 as its parent and never sees it change.

    Args:
        wait_for_parent_exit: Blocks until the parent is gone and returns
            True, or returns False at once when there is no parent to watch.
        exit_: Ends the process with the given code.

    Returns:
        The started watchdog thread, or None when this process has no
        ``multiprocessing`` parent.
    """
    if multiprocessing.parent_process() is None:
        return None

    def _watch() -> None:
        if wait_for_parent_exit():
            _save_profile()
            exit_(0)

    thread = threading.Thread(
        target=_watch, name="ivy-worker-parent-watch", daemon=True
    )
    thread.start()
    return thread


def _end_own_group(_code: int) -> None:
    """Kill this process and every process of the group it leads."""
    os.killpg(os.getpid(), signal.SIGKILL)


def lead_own_session() -> None:
    """Give this ``multiprocessing`` child a session, and so a group, of its own.

    What it starts joins that group, so whoever ends the child can end them all.
    A signal to the server's group no longer reaches the child; the child ends
    itself and its group once the server is gone (:func:`exit_when_parent_dies`).
    Does nothing in a process that is no ``multiprocessing`` child, and on Windows.
    """
    if sys.platform == "win32" or multiprocessing.parent_process() is None:
        return
    try:
        os.setsid()
    except PermissionError:
        logger.debug("Process %s leads a group already", os.getpid())
    exit_when_parent_dies(exit_=_end_own_group)


def worker_init(parent_sys_path: list[str], canonical_root: str | None = None) -> None:
    """Initialize worker process with parent's sys.path, then record its Ivy.

    ``ProcessPoolExecutor`` with the ``spawn`` start method creates fresh
    Python interpreters that may not inherit the parent's ``sys.path``
    (especially when running under ``uvx`` or similar tools).

    Also starts :func:`exit_when_parent_dies`, so a worker never outlives the
    server that spawned it.

    Never raises: a pool initializer that raises breaks the whole pool, so a
    failure to record, or to start the watchdog, is logged at WARNING and the
    worker goes on without it.

    Args:
        parent_sys_path: The parent's ``sys.path``; entries this process lacks
            are prepended.
        canonical_root: The parent's canonical Ivy root, recorded as-is. It
            defaults to None (the worker computes its own) because a running
            parent loaded before this parameter existed passes only
            *parent_sys_path*.
    """
    new_paths = [p for p in parent_sys_path if p not in sys.path]
    sys.path[0:0] = new_paths
    use_the_library_of_z3s_package()

    try:
        exit_when_parent_dies()
    except Exception as exc:
        logger.warning(
            "Index worker could not start its parent watchdog: %s: %s",
            type(exc).__name__,
            exc,
        )

    try:
        # Imported after the sys.path step, which may be what makes it
        # importable; and imported here at all, not at module top, so a
        # broken import costs the record, never the pool.
        from ivy_lsp.core.environment import record_ivy_install

        record_ivy_install("index_worker", canonical_root=canonical_root)
    except Exception as exc:
        logger.warning(
            "Index worker could not record its Ivy install (canonical_root=%s): "
            "%s: %s",
            canonical_root,
            type(exc).__name__,
            exc,
        )

    try:
        # A profiled server's tool, in this worker too (ivy-lsp-performance
        # ticket 13); imported here for the reason above.
        from ivy_lsp.infra.observability.profile import start_child_profile

        start_child_profile()
    except Exception as exc:
        logger.warning(
            "Index worker could not start its profile: %s: %s",
            type(exc).__name__,
            exc,
        )
