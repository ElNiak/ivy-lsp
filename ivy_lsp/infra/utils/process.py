"""Process utilities for multi-process worker pools."""

from __future__ import annotations

import logging
import multiprocessing
import multiprocessing.connection
import os
import sys
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)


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
