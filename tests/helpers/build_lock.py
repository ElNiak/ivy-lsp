"""Ask the process-wide build lock itself whether it is free."""

from __future__ import annotations

import inspect
import threading
from typing import Any

import pytest

from ivy_lsp.core.parsing import parser_session
from ivy_lsp.core.parsing.parser_session import acquire_build_lock, release_build_lock

_turns: threading.Thread | None = None


def _take_two_turns() -> None:
    # The second turn ends only if the first one's release freed the lock.
    for _ in range(2):
        acquire_build_lock("probe")
        release_build_lock()


def build_lock_is_free(timeout: float = 2.0) -> bool:
    """Return whether the build lock can be taken, given back and taken again.

    ``build_lock_holder`` reads the holder's name only, so it answers None for a
    lock that is held with no name as it does for a free one. Here a thread takes
    the lock, because ``acquire_build_lock`` waits without a limit. If the lock is
    held, that thread keeps waiting and takes its turns once the lock is freed; the
    next call waits for the same thread and starts no other one.

    Args:
        timeout: Seconds to wait for the thread's two turns.

    Returns:
        True when both turns ended in time. False when the lock is held, or when
        ``release_build_lock`` does not free it: the thread's own first turn then
        leaves it held.
    """
    global _turns
    if _turns is None or not _turns.is_alive():
        _turns = threading.Thread(target=_take_two_turns, name="probe", daemon=True)
        _turns.start()
    _turns.join(timeout)
    return not _turns.is_alive()


def assert_fixture_asks_for_the_lock(
    request: pytest.FixtureRequest, fixture: Any, *args: Any
) -> None:
    """Assert that a file's lock fixture fails its test when the lock is not free.

    The fixture must run for the calling test, which does not ask for it: one that
    is no longer ``autouse`` guards no test of its file. A wider scope is not seen
    here: it would run the fixture once for the whole file.

    It then runs by hand, with a stand-in for its :func:`build_lock_is_free`: once
    the lock is not free when the test starts, once it is no longer free when the
    test ends. A fixture that stopped asking would let both pass.

    Args:
        request: The calling test's own ``request``.
        fixture: The fixture, as its file defines it. It yields once, and its file
            imports ``build_lock_is_free`` by name.
        *args: What the fixture takes.

    Raises:
        AssertionError: The fixture does not run for the calling test.
        pytest.fail.Exception: The fixture let one of the two pass.
    """
    checks = inspect.unwrap(fixture)
    assert (
        checks.__name__ in request.fixturenames
    ), f"{checks.__name__} does not run for this file's tests"
    for answers in ((False,), (True, False)):
        asked = iter(answers)
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(
                checks.__globals__, "build_lock_is_free", lambda *_: next(asked)
            )
            # The lock itself is free here, so the fixture may not release it.
            for names in (checks.__globals__, vars(parser_session)):
                if "release_build_lock" in names:
                    patch.setitem(names, "release_build_lock", lambda: None)
            run = checks(*args)
            for _ in answers[1:]:
                next(run)
            with pytest.raises(
                (AssertionError, pytest.fail.Exception), match="the build lock"
            ):
                next(run, None)
