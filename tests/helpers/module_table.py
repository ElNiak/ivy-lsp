"""Take packages out of ``sys.modules`` for a block, then put the table back."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator


@contextlib.contextmanager
def packages_dropped(*packages: str) -> Iterator[None]:
    """Run a block with *packages* and their submodules out of ``sys.modules``.

    However the block ends, the table then holds what it held before: a module
    taken out or replaced is back, and a module added meanwhile is gone, whatever
    its package and whichever thread imported it. An attribute the block's imports
    set on a package outside *packages* stays.

    Args:
        *packages: Dotted names, each a package or a single module.

    Yields:
        None, once with the packages out of the table.
    """
    before = dict(sys.modules)
    for name in before:
        if any(name == p or name.startswith(f"{p}.") for p in packages):
            del sys.modules[name]
    try:
        yield
    finally:
        for name in sys.modules.keys() - before.keys():
            del sys.modules[name]
        sys.modules.update(before)
