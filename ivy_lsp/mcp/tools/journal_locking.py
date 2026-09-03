"""Cross-process locking for journal read-modify-write sequences.

Mirror of ``hooks/scripts/lib/workflow_state/locking.py`` in the
panther-ivy-plugin repo. Deliberately duplicated rather than shared: separate
packages, separate processes, no import path between them -- the same reason
``event_id`` is duplicated in :mod:`workflow_state`.

The two copies MUST agree on the lock path, because ``flock`` is advisory and
only serialises writers that take the *same* lock. Both derive it as
``<journal file>.lock`` beside ``workflow-journal.yaml``. Changing that here
without changing the plugin silently reopens the race rather than failing.

Measured on the plugin side before locking existed: four concurrent writers
appending 50 events each left 52 of 200 entries on disk.
"""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def journal_lock(journal_path: str) -> Iterator[None]:
    """Hold an exclusive lock covering one journal read-modify-write.

    Not re-entrant: two ``flock`` calls on separate descriptors from one
    process deadlock, so take this once at the outermost operation and never
    inside a helper it calls.

    Args:
        journal_path: Absolute path to ``workflow-journal.yaml``. The lock is
            taken on a sibling ``<name>.lock`` rather than the journal itself,
            so a writer that replaces the journal inode cannot pull the file
            out from under a held descriptor.

    Yields:
        None, with the lock held. Released on exit, including on exception.
    """
    os.makedirs(os.path.dirname(journal_path), exist_ok=True)
    lock_path = journal_path + ".lock"
    with open(lock_path, "a") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)
