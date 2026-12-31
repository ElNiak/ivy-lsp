"""The threads a test starts: tracked, joined and waited on, and no other test's."""

from __future__ import annotations

import gc
import threading
import time
import weakref

# Threads started while a test runs. A build leaked by another module in the same xdist
# worker is neither joined here nor allowed to add log records to an assertion.
STARTED: list[threading.Thread] = []


def track_started_threads(monkeypatch):
    """The body of an autouse fixture that lists each thread the test starts.

    Args:
        monkeypatch: The test's ``monkeypatch``.

    Yields:
        None, while ``STARTED`` lists the threads.
    """
    STARTED.clear()
    original = threading.Thread.start

    def _start(self):
        STARTED.append(self)
        return original(self)

    monkeypatch.setattr(threading.Thread, "start", _start)
    yield
    STARTED.clear()


def join_builder_threads() -> None:
    """Join each builder thread that ``STARTED`` lists, and fail if one runs on."""
    for thread in list(STARTED):
        if thread.name.endswith(("-build", "-deadline")):
            thread.join(timeout=10)
            assert not thread.is_alive(), f"{thread.name} did not exit"


def wait_for(predicate, timeout: float = 5.0) -> None:
    """Poll until *predicate* holds.

    Args:
        predicate: Asked every 10 ms.
        timeout: Seconds to wait.

    Raises:
        AssertionError: It did not hold in time.
    """
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached in time")


def wait_until_collected(*references: weakref.ref) -> None:
    """Collect until every one of *references* is dead.

    One ``gc.collect()`` is not enough: while another thread runs a collection it
    returns at once with nothing collected.

    Args:
        *references: Weak references to what nothing should hold any more.

    Raises:
        AssertionError: Something still holds one of them.
    """

    def dead() -> bool:
        gc.collect()
        return all(reference() is None for reference in references)

    wait_for(dead)
