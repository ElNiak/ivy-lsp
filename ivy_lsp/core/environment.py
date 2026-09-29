"""Environment detection utilities for native Ivy compilation."""

from __future__ import annotations

import functools
import logging
import os
import subprocess
import sys
from typing import Optional

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def detect_z3_dir() -> Optional[str]:
    """Detect the Z3 installation directory for native compilation.

    Checks in order:
    1. Z3DIR environment variable
    2. Homebrew prefix on macOS (brew --prefix z3)
    3. /usr/local/include/z3++.h
    4. /usr/include/z3++.h

    Returns:
        Path to the Z3 installation root, or None if not found.
    """
    z3dir = os.environ.get("Z3DIR")
    if z3dir and os.path.isdir(z3dir):
        return z3dir

    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["brew", "--prefix", "z3"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                brew_path = result.stdout.strip()
                if brew_path and os.path.isdir(brew_path):
                    return brew_path
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    for prefix in ("/usr/local", "/usr"):
        if os.path.isfile(os.path.join(prefix, "include", "z3++.h")):
            return prefix

    return None


def ivy_stdlib_dir() -> Optional[str]:
    """Return Ivy's own answer for its standard library include directory.

    Returns:
        Absolute path to the stdlib include directory, or None (with a WARNING
        naming the exception) when Ivy cannot say.
    """
    # Ask Ivy, rather than deriving the path from `ivy.__file__`: under an
    # editable install `ivy` resolves as a PEP 420 namespace package whose
    # `__file__` is None and whose `__path__` holds only generated parser
    # tables, so deriving the path yields TypeError and finds no stdlib.
    # Not cached: production resolvers carry the marker's stdlib override, so
    # the per-include call in `resolve()` reaches this only in a workspace
    # with no marker.
    try:
        import ivy.ivy_utils as iu

        return iu.get_std_include_dir()
    except Exception as exc:
        logger.warning(
            "Ivy could not report its standard library directory: %s: %s",
            type(exc).__name__,
            exc,
        )
        return None
