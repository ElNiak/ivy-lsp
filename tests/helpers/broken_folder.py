"""Folders that cannot be used, for the tests of what the engine says of one."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

#: Runs a test once per thing that can stand where a folder should be. ``fault``
#: and ``remedy`` are what a refusal says of it.
BROKEN_FOLDERS = pytest.mark.parametrize(
    "shape, fault, remedy",
    [
        (shape, "is a link that leads nowhere", "Repair or remove the link")
        for shape in ("a link to nothing", "a link to itself")
    ]
    + [
        (shape, "is not a folder", "Move or remove it")
        for shape in ("a file", "a link to a file")
    ],
)


def broken_folder(path: Path, shape: str) -> None:
    """Put one of the shapes of :data:`BROKEN_FOLDERS` at *path*.

    Args:
        path: The folder's place. Its parent folder is there and it is not.
        shape: The shape's name. The file a link leads to is made beside *path*.
    """
    if shape == "a file":
        path.write_text("", encoding="utf-8")
    elif shape == "a link to a file":
        target = path.with_name("a-file")
        target.write_text("", encoding="utf-8")
        path.symlink_to(target)
    else:
        path.symlink_to(path if shape == "a link to itself" else path.with_name("gone"))


def deny_writing(
    monkeypatch: pytest.MonkeyPatch, folder: Path, denied: int = os.W_OK
) -> None:
    """Make the system say that nothing can be written in *folder*, to root as well.

    Args:
        monkeypatch: The test's own, which takes the change back.
        folder: The one folder denied; every other path is answered as it is.
        denied: The permission it lacks. A file is made in a folder only by who may
            write in it (``os.W_OK``) and enter it (``os.X_OK``).
    """
    allowed = os.access
    monkeypatch.setattr(
        os,
        "access",
        lambda path, mode: (
            not (path == str(folder) and mode & denied) and allowed(path, mode)
        ),
    )
