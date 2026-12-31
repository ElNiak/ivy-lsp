"""Files and folders with foreseeable names in a folder that every user writes to.

The runtime folder and the temporary folder are ``/tmp`` by default. Another user of
the machine can put a file, a folder or a link there first, under a name the engine
will use: the session id file, the port files, the last logs, the folder of the
sessions. What stands under such a name is used only when it is this user's own.

A file is written there with
:func:`ivy_lsp.infra.utils.serialization.write_atomic`, which makes a new file and
renames it over the name, so a link there is replaced and never followed.

Nothing here logs, because the exit path of a signal handler reads a port file
through this module.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

from ivy_lsp.infra.utils.private_files import PrivateRotatingFileHandler, close_to_owner


def is_planted(path: str | Path) -> bool:
    """Whether what stands at *path* may be another user's.

    Args:
        path: A name in a folder that every user writes to.

    Returns:
        True for a link and for what another user owns. False for this user's own,
        for a name that is still free, and for one that cannot be looked at, where
        nothing can be written either.
    """
    try:
        found = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(found.st_mode) or found.st_uid != os.geteuid()


def _open_to_others(folder: str) -> bool:
    """Whether every user of the machine may write to *folder*, as to ``/tmp``."""
    return bool(os.stat(folder).st_mode & stat.S_IWOTH)


def _is_nobody_elses(path: str) -> bool:
    """Whether a name in a folder open to all is this user's own, or a folder of root's.

    Of a link, both the link and what it leads to have to be this user's. Of root's only
    a real folder counts: no other user can normally make one, and who is root can
    change everything anyway. On some systems another user can give a link or a file of
    root's a second name in such a folder.
    """
    found = os.lstat(path)
    if stat.S_ISDIR(found.st_mode) and found.st_uid == 0:
        return True
    return found.st_uid == os.stat(path).st_uid == os.geteuid()


def may_be_planted(
    folder: str, below: str = "", inside: str = "", *, named: bool = False
) -> bool:
    """Whether another user may have put a root, or something in it, where it was found.

    The engine takes a workspace marker, or PANTHER's program, from a folder that it
    finds as it goes up, and a walk up from a start below ``/tmp`` passes through it.
    A folder that all users may write to is never a root there, with or without the
    sticky bit, and a name in such a folder counts only when it is the user's own, or a
    real folder of root's, *folder* and each one above it included: whoever owns one of
    those decides what is below. The plugin's hooks and launchers have the same rule.

    Args:
        folder: The folder that the search came to.
        below: Where below it the root was found; "" for *folder* itself.
        inside: What the engine would use in the root, a path from there; "" for none.
        named: Whether the user named *folder*, or one below it, as the root
            (``IVY_WORKSPACE_ROOT`` or ``--workspace``). It may be open to others then,
            as some disks show every folder so, and only the owners of the names on the
            way count, those above it included.

    Returns:
        True for such a find, and for one that cannot be looked at.
    """
    try:
        if _stands_below_anothers(folder):
            return True
        root, theirs = _go_down(folder, below)
        if theirs or not named and _open_to_others(root):
            return True
        return _go_down(root, inside)[1]
    except OSError:
        return True


def _stands_below_anothers(folder: str) -> bool:
    """Whether *folder*, or one above it, may be another user's in a folder open to all.

    Asked of the path as it is written too: a link on the way may be another user's.
    """
    for path in {os.path.abspath(folder), os.path.realpath(folder)}:
        if _go_down(os.sep, path)[1]:
            return True
    return False


def _go_down(folder: str, below: str) -> tuple[str, bool]:
    """Go to *below*; whether a name on the way may be another user's comes second."""
    for name in filter(None, below.split(os.sep)):
        shared = _open_to_others(folder)
        folder = os.path.join(folder, name)
        if shared and not _is_nobody_elses(folder):
            return folder, True
    return folder, False


def _open_own(path: str | Path, flags: int) -> int:
    """Open a regular file of this user's, and never through a link.

    Args:
        path: The file; a new one, where *flags* ask for it, gets mode 0600.
        flags: The flags of ``os.open``.

    Returns:
        The file's descriptor.

    Raises:
        OSError: The file cannot be opened, is a link or no regular file, belongs to
            another user, or has a second name.
    """
    # Not blocking: a pipe that another user put there would wait for its other end.
    descriptor = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        found = os.fstat(descriptor)
        if not stat.S_ISREG(found.st_mode) or found.st_uid != os.geteuid():
            raise PermissionError(f"{path} is not a file of this user")
        # Another user can give a file of this user's a second name here: an old port
        # file would come back under its name, and a log would grow into another file.
        if found.st_nlink > 1:
            raise PermissionError(f"{path} is another name of a file")
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def read_own_text(path: str | Path) -> str:
    """Read a file of this user's own.

    Args:
        path: The file.

    Returns:
        Its text; a byte that is not UTF-8 becomes the replacement character.

    Raises:
        OSError: The file is missing or unreadable, is a link or no regular file,
            belongs to another user, or has a second name.
    """
    with open(
        _open_own(path, os.O_RDONLY), encoding="utf-8", errors="replace"
    ) as handle:
        return handle.read()


def own_log_opener(path: str, flags: int) -> int:
    """Open a log for ``open(..., opener=own_log_opener)``.

    Args:
        path: The log; a new one gets mode 0600, an old one is closed to other users.
        flags: The flags ``open`` chose.

    Returns:
        The log's descriptor.

    Raises:
        OSError: The log cannot be opened, is a link or no regular file, belongs to
            another user, or has a second name.
    """
    descriptor = _open_own(path, flags)
    try:
        close_to_owner(descriptor)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


class OwnRotatingFileHandler(PrivateRotatingFileHandler):
    """A private rotating log in a folder that every user writes to."""

    def _open(self) -> Any:
        # The base class opens the first file and each later one through here.
        return self._builtin_open(  # type: ignore[attr-defined]
            self.baseFilename,
            self.mode,
            encoding=self.encoding,
            errors=self.errors,
            opener=own_log_opener,
        )
