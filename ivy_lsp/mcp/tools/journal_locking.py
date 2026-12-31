"""Cross-process locking for journal read-modify-write sequences and record writes.

Mirror of ``hooks/scripts/lib/workflow_state/locking.py`` in the
panther-ivy-plugin repo. Deliberately duplicated rather than shared: separate
packages, separate processes, no import path between them -- the same reason
``event_id`` is duplicated in :mod:`workflow_state`.

The two copies MUST agree on the lock paths, because ``flock`` is advisory and
only serialises writers that take the *same* lock. Both derive the journal's as
``<journal file>.lock`` beside ``workflow-journal.yaml``, and a home's record
lock as ``records.lock`` in its state directory. Changing either here without
changing the plugin silently reopens the race rather than failing.

Measured on the plugin side before locking existed: four concurrent writers
appending 50 events each left 52 of 200 entries on disk.

**The lock order.** A writer of a determination, ticket or effort takes the
record lock first and appends its journal row inside that hold;
``append_journal_event`` takes and releases the journal's lock on each call. So
the record lock is never taken while the journal's own lock is held, and
neither lock is re-entrant: a second ``flock`` on a fresh descriptor from the
thread that holds the first waits forever. Each thread keeps a note of the lock
files it holds, and a call that would break either rule raises
:class:`LockOrderError` before it takes anything, so a wrong order fails at once
instead of hanging. The note is keyed by the sidecar's path: ``journal_lock``
also guards files other than the journal, and holding one of those around a
record write is legal.
"""

from __future__ import annotations

import fcntl
import os
import threading
from contextlib import contextmanager
from typing import Iterator

from ivy_lsp.infra.utils.protocol_store import in_its_protocol, no_link_opener
from ivy_lsp.mcp.tools.record_schema import RECORD_LOCK_NAME

#: The journal's own sidecar; the record lock is never taken while it is held.
_JOURNAL_SIDECAR = "workflow-journal.yaml.lock"

_held = threading.local()


class LockOrderError(RuntimeError):
    """A lock taken out of order, or taken again by the thread that holds it."""


def _held_paths() -> set[str]:
    paths = getattr(_held, "paths", None)
    if paths is None:
        paths = _held.paths = set()
    return paths


@contextmanager
def _flock(lock_path: str) -> Iterator[None]:
    """Hold an exclusive ``flock`` on ``lock_path``, noted for this thread."""
    held = _held_paths()
    key = os.path.realpath(lock_path)
    if key in held:
        raise LockOrderError(
            f"lock is not re-entrant: this thread already holds {lock_path}"
        )
    # A link that came with the workspace would have the file made where it leads.
    with open(lock_path, "a", opener=no_link_opener) as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        held.add(key)
        try:
            yield
        finally:
            held.discard(key)
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)


@contextmanager
def journal_lock(journal_path: str) -> Iterator[None]:
    """Hold an exclusive lock covering one journal read-modify-write.

    Not re-entrant: take this once at the outermost operation and never inside
    a helper it calls. A second take of the same lock by the thread that holds
    it raises :class:`LockOrderError` instead of deadlocking.

    Args:
        journal_path: Absolute path to ``workflow-journal.yaml``. The lock is
            taken on a sibling ``<name>.lock`` rather than the journal itself,
            so a writer that replaces the journal inode cannot pull the file
            out from under a held descriptor.

    Yields:
        None, with the lock held. Released on exit, including on exception.

    Raises:
        LockOrderError: When this thread already holds this lock.
        LeadsOut: When a link takes the file, or its folder, out of its protocol.
    """
    os.makedirs(os.path.dirname(in_its_protocol(journal_path)), exist_ok=True)
    with _flock(journal_path + ".lock"):
        yield


@contextmanager
def record_lock(state_dir: str) -> Iterator[None]:
    """Hold a home's record lock, for one write of a determination, ticket or effort.

    Take it before the journal's lock and append the record's journal row
    inside the hold; never take it while holding the journal's lock.

    Args:
        state_dir: The home's state directory, ``<home>/.panther-ivy``. The
            lock is the sidecar ``records.lock`` in it.

    Yields:
        None, with the lock held. Released on exit, including on exception.

    Raises:
        LockOrderError: When this thread holds the journal's lock, or already
            holds this record lock.
        LeadsOut: When a link takes the state directory out of its protocol.
    """
    for held in _held_paths():
        if os.path.basename(held) == _JOURNAL_SIDECAR:
            raise LockOrderError(
                "the record lock is taken before the journal lock, never inside "
                f"it: this thread holds {held}"
            )
    os.makedirs(in_its_protocol(state_dir), exist_ok=True)
    with _flock(os.path.join(state_dir, RECORD_LOCK_NAME)):
        yield
