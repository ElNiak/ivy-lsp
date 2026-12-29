"""Folders and files that only their owner can read: Session folders and logs.

A log holds what tools were asked and what they answered, so other users of the
machine must not read it. A Session folder gets mode 0700; a log or record in it,
or a log in a temporary folder, gets 0600. An existing one that others can read is
closed when it is next opened here. The owner's own permissions never change.

The process's umask stays as it is: a subprocess would inherit another one.

A file system or an owner that refuses a mode stops no write: the first refusal
is told in one line on standard error, and later ones are silent. Nothing here
imports or logs, because the exit path of a signal handler writes its last row
through this module.
"""

from __future__ import annotations

import os
import stat
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

#: What the group and all others may do; a private path has none of it.
_OTHERS = stat.S_IRWXG | stat.S_IRWXO

_refusal_told = False


def close_to_owner(path: str | Path | int) -> None:
    """Take every permission on *path* away from all but its owner.

    A device such as ``/dev/null``, which a log path may name, is left as it is.

    Args:
        path: A folder or file, or the descriptor of an open one.

    Raises:
        OSError: *path* cannot be looked at. A refused change is told, not raised.
    """
    mode = os.stat(path).st_mode
    if not mode & _OTHERS or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
        return
    try:
        os.chmod(path, stat.S_IMODE(mode) & ~_OTHERS)
    except OSError as exc:
        _tell_refusal(exc)


def _tell_refusal(exc: OSError) -> None:
    """Say on standard error, once in this process, that a mode was refused."""
    global _refusal_told
    if _refusal_told:
        return
    _refusal_told = True
    try:
        sys.stderr.write(
            "[ivy-lsp-logging] a log or Session folder stays readable by other "
            f"users: {exc}\n"
        )
    except Exception:
        pass  # no stderr, a broken one, or a signal interrupted another write to it


def make_private_folder(folder: Path) -> None:
    """Create *folder* with mode 0700, or close it when it is there.

    Missing parents are created with the usual mode, and an existing parent is
    never changed: only *folder* is known to hold nothing but this session's files.

    Args:
        folder: The folder, such as a Session folder.

    Raises:
        OSError: The folder cannot be created.
    """
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    close_to_owner(folder)


def private_opener(path: str, flags: int) -> int:
    """Open *path* for ``open(..., opener=private_opener)``.

    A new file gets mode 0600; one that is there is closed to other users.

    Args:
        path: The file.
        flags: The flags ``open`` chose.

    Returns:
        The file's descriptor.

    Raises:
        OSError: The file cannot be opened.
    """
    descriptor = os.open(path, flags, 0o600)
    try:
        close_to_owner(descriptor)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


class PrivateRotatingFileHandler(RotatingFileHandler):
    """A rotating log that only its owner can read, after each rotation too."""

    def _open(self) -> Any:
        # The base class opens the first file and each later one through here.
        return self._builtin_open(  # type: ignore[attr-defined]
            self.baseFilename,
            self.mode,
            encoding=self.encoding,
            errors=self.errors,
            opener=private_opener,
        )
