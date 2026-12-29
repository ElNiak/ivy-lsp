"""Run a test's work in a Python process of its own, for a call that may never end.

A thread that waits for ever keeps the locks it holds. In the suite's own process the
end of the test, or a later test, would then wait for them too, and the run would stop
without naming a test.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Callable

_CHILD = """
import faulthandler
import importlib
import sys

within, module, work, *args = sys.argv[1:]
faulthandler.dump_traceback_later(float(within), exit=True)
getattr(importlib.import_module(module), work)(*args)
"""


def run_in_a_child(work: Callable[..., None], *args: str, within: float = 90.0) -> None:
    """Run *work* in a child process, with this one's environment and import path.

    Args:
        work: A function at the top level of an importable module.
        *args: Its arguments.
        within: Seconds after which the child shows what its threads wait for, and
            ends.

    Raises:
        AssertionError: *work* raised, or it did not end. The message is what the
            child wrote to its error stream.
    """
    argv = [str(within), work.__module__, work.__name__, *args]
    import_path = os.pathsep.join(entry for entry in sys.path if entry)
    ended = subprocess.run(
        [sys.executable, "-c", _CHILD, *argv],
        env={**os.environ, "PYTHONPATH": import_path},
        stderr=subprocess.PIPE,
        text=True,
    )
    assert ended.returncode == 0, ended.stderr
