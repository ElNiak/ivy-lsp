"""An index of a workspace whose deep index has ended when the caller goes on."""

from __future__ import annotations

import threading

from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer


def index_to_the_end(indexer: WorkspaceIndexer, timeout: float = 30.0) -> None:
    """Index the workspace, then wait for the thread of the deep index it starts.

    A caller that patches what the deep index calls, or captures its log, does so
    around this call. A file is a test scope, and so is read by the deep index, when
    the first scan finds an ``export`` line in it. The files are read one after the
    other, or by a pool when there are more than three, the ``parse_workers``
    fixture sets another count than one, and the system does not refuse the pool.

    Args:
        indexer: The indexer.
        timeout: Seconds to wait for the thread.

    Raises:
        AssertionError: The deep index did not end in time, or its thread was not
            found and its window is still open.
    """
    before = set(threading.enumerate())
    indexer.index_workspace()
    for thread in set(threading.enumerate()) - before:
        if thread.name == "ivy-deep-index":
            thread.join(timeout)
            assert not thread.is_alive(), "the deep index did not end"
    window = indexer.deep_index_window()
    assert window is None or not window.open, "the deep index's window is still open"


def stop_deep_index(indexer: WorkspaceIndexer, timeout: float = 60.0) -> None:
    """Stop the deep index that ``indexer.index_workspace()`` started, and wait for it.

    For a test that reads only the first scan of a large workspace. The deep index
    ends at its next file; left alone, its thread goes on parsing under later tests.

    Args:
        indexer: The indexer. It indexes nothing more after this.
        timeout: Seconds to wait for the file that is being read.

    Raises:
        AssertionError: The deep index did not end in time.
    """
    indexer.request_stop()
    for thread in threading.enumerate():
        if thread.name == "ivy-deep-index":
            thread.join(timeout)
            assert not thread.is_alive(), "the deep index did not stop"
