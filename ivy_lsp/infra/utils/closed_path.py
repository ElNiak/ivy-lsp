"""Why a file or folder is closed to this process, and what opens it.

The module needs nothing beside the standard library, so an installation without the
optional extra ``mcp`` has the remedy in its messages too.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import Iterable


def _closed_folder(path: str) -> str:
    """The folder to open before *path* can be reached, links followed.

    The first folder on the way that may not be entered; when there is none, *path*
    itself, a folder that may not be listed or a file that may not be read.
    """
    real = os.path.realpath(path)
    for folder in reversed(Path(real).parents):
        if not os.access(str(folder), os.X_OK):
            return str(folder)
    return real


def closed_fault(exc: BaseException) -> tuple[str, str] | None:
    """Why the system refused to open or list a path, and the remedy.

    Args:
        exc: What the read or the listing raised.

    Returns:
        What is closed, as a clause that names the folder or the file to open, and
        the remedy, a sentence; None for an error of another kind.
    """
    if not isinstance(exc, PermissionError) or exc.errno != errno.EACCES:
        return None
    if not exc.filename:
        return None
    closed = _closed_folder(exc.filename)
    return f"{closed} cannot be read or entered", "Change its permissions."


def cannot_be_read(errors: Iterable[OSError]) -> str:
    """Name the folders that could not be read, and what opens the closed ones.

    Args:
        errors: What the listing of each folder raised.

    Returns:
        One text for all of them. Folders below one closed folder share its entry.
    """
    closed: dict[str, str] = {}
    others = []
    for error in errors:
        fault = closed_fault(error)
        if fault is None:
            others.append(f"{error.filename} cannot be read: {error.strerror}")
        else:
            what, remedy = fault
            closed[what] = remedy
    causes = "; ".join([*others, *closed])
    return ". ".join([causes, *dict.fromkeys(closed.values())])
