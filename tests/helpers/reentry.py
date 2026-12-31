"""Run a call, with something else run on its thread at one line of a module's code.

It stands for what Python's garbage collector can do: run a finalizer on the thread
that is in the middle of a call.
"""

from __future__ import annotations

import sys
import threading
from typing import Callable

WAIT = 60.0  # seconds: the bound on one call, for a call that waits for itself


def run_with_a_reentry(
    call: Callable[[], object],
    reenter: Callable[[], object],
    step: int,
    *,
    filename: str,
) -> bool:
    """Run *call* on a thread of its own, and *reenter* on it at one step.

    A step is one line of *filename* that *call* comes to; a loop comes to its
    lines again and again.

    Args:
        call: What runs.
        reenter: What runs on the same thread before step number *step*.
        step: The step, counted from 0.
        filename: The module's file.

    Returns:
        Whether *call* came to that step.

    Raises:
        AssertionError: *call* did not end.
        Exception: What *call* raised.
    """
    steps, ended = 0, []

    def trace(frame, event, _argument):
        nonlocal steps
        if frame.f_code.co_filename != filename:
            return None
        if event == "line":
            steps += 1
            if steps == step + 1:
                reenter()
        return trace

    def run():
        sys.settrace(trace)
        try:
            call()
        except Exception as exc:
            ended.append(exc)
        else:
            ended.append(None)
        finally:
            sys.settrace(None)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=WAIT)
    assert ended, f"the call waits for itself at step {step}"
    if ended[0] is not None:
        raise ended[0]
    return steps > step
