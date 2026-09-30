"""Process utilities for multi-process worker pools."""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)


def worker_init(parent_sys_path: list[str], canonical_root: str | None = None) -> None:
    """Initialize worker process with parent's sys.path, then record its Ivy.

    ``ProcessPoolExecutor`` with the ``spawn`` start method creates fresh
    Python interpreters that may not inherit the parent's ``sys.path``
    (especially when running under ``uvx`` or similar tools).

    Never raises: a pool initializer that raises breaks the whole pool, so a
    failure to record is logged at WARNING and the worker goes on unrecorded.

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
