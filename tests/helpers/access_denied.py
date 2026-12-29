"""Folders and files the system keeps from the engine, for the tests of its replies.

Each is faked, so that a test gives the same answer when it is run as root.
"""

from __future__ import annotations

import builtins
import errno
import os
from pathlib import Path

import pytest


def _denied(path: object) -> PermissionError:
    return PermissionError(errno.EACCES, "Permission denied", str(path))


def deny_entering(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    """Make the system say that *folder* may be listed and not entered (mode 0444).

    Args:
        monkeypatch: The test's own, which takes the change back.
        folder: The one folder closed. What is in it is listed, and nothing more can
            be learned of it: it has no status and is neither listed nor opened.
    """
    allowed, stat, listdir, opened = os.access, os.stat, os.listdir, open
    scandir = os.scandir

    def below(path) -> bool:
        # Links followed, as the system does.
        return isinstance(path, (str, Path)) and (
            folder in Path(os.path.realpath(path)).parents
        )

    def closed_stat(path, *args, **kwargs):
        if below(path):
            raise _denied(path)
        return stat(path, *args, **kwargs)

    def closed_listdir(path="."):
        if below(path):
            raise _denied(path)
        return listdir(path)

    def closed_scandir(path="."):
        if below(path):
            raise _denied(path)
        return scandir(path)

    def closed_open(file, *args, **kwargs):
        if below(file):
            raise _denied(file)
        return opened(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", closed_open)
    monkeypatch.setattr(os, "stat", closed_stat)
    monkeypatch.setattr(os, "listdir", closed_listdir)
    monkeypatch.setattr(os, "scandir", closed_scandir)
    monkeypatch.setattr(
        os,
        "access",
        lambda path, mode: (
            not (below(path) or path == str(folder) and mode & os.X_OK)
            and allowed(path, mode)
        ),
    )


def deny_listing(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    """Make the system say that *folder* may be entered and not listed (mode 0333).

    Args:
        monkeypatch: The test's own, which takes the change back.
        folder: The one folder that is not listed.
    """
    listdir, scandir = os.listdir, os.scandir

    def closed_listdir(path="."):
        if str(path) == str(folder):
            raise _denied(path)
        return listdir(path)

    def closed_scandir(path="."):
        if str(path) == str(folder):
            raise _denied(path)
        return scandir(path)

    monkeypatch.setattr(os, "listdir", closed_listdir)
    monkeypatch.setattr(os, "scandir", closed_scandir)


def deny_reading(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """Make the system say that the file at *path* may not be read (mode 0000).

    Args:
        monkeypatch: The test's own, which takes the change back.
        path: The one file that is not opened.
    """
    opened = open

    def closed_open(file, *args, **kwargs):
        if str(file) == str(path):
            raise _denied(file)
        return opened(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", closed_open)


#: Runs a test once per way the store of preserved outputs can be closed. ``deny``
#: closes the folder at ``closed``, a path below the state folder.
CLOSED_STORES = pytest.mark.parametrize(
    "deny, closed",
    [
        (deny_entering, "preserved"),
        (deny_entering, "preserved/ai_output"),
        (deny_listing, "preserved/ai_output"),
    ],
    ids=["store-not-entered", "folder-not-entered", "folder-not-listed"],
)


def lock_file(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """Make the system keep the file at *path* as it is, as an immutable flag does.

    Args:
        monkeypatch: The test's own, which takes the change back.
        path: The one file that is neither opened for writing nor replaced.
    """
    opened, replaced = os.open, os.replace

    def locked(name) -> PermissionError:
        return PermissionError(errno.EPERM, "Operation not permitted", str(name))

    def locked_open(name, flags, *args, **kwargs):
        if str(name) == str(path) and flags & (os.O_WRONLY | os.O_RDWR):
            raise locked(name)
        return opened(name, flags, *args, **kwargs)

    def locked_replace(source, target, **kwargs):
        if str(target) == str(path):
            raise locked(target)
        return replaced(source, target, **kwargs)

    monkeypatch.setattr(os, "open", locked_open)
    monkeypatch.setattr(os, "replace", locked_replace)
