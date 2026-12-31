"""Where a record keeps a file: relative to the Workspace root, absolute outside it.

The record action (``record.py``), and the plugin's question recorder and gate tally
writer (``hooks/scripts/lib/workflow_state/workspace_file.py``, this module's mirror:
hooks never import the engine, the plugin's ADR 0002), store a subject's ``file`` and a
``file`` citation's ``path`` in one form, so that the source stamp, which joins the
file to the Workspace root, finds what the record names:

- **The stored form.** Relative to the Workspace root (the directory holding
  ``protocol-testing/``) when the file lies under it, absolute when it lies outside,
  such as a G5 run directory. "Under" is decided by resolving the path, never by a
  ``protocol-testing/`` prefix: ``ivy/include/1.7/network_implementation.ivy`` lies
  under the root too. A file reached through a link under the root that leads out of
  it keeps its spelling under the root.
- **Placing.** A file given in another form is placed: each candidate is tried in
  order, and the first that names something is stored: (1) the path as given (an
  absolute one as is, a relative one under the root); (2) the path from its last
  ``protocol-testing/`` segment; (3) ``protocol-testing/`` plus a relative path. A
  file no candidate names is written as given, and the writer says so. No writer
  refuses.

What "names something" means is the writer's: a subject's file exists on disk; a
citation resolves through the writer's own pointer resolver, so a pointer at a commit
is tried at that commit.

The two copies are held to one table of cases,
``tests/fixtures/workspace_file_cases.json`` in each repository, the copies held
byte-equal by the plugin's ``tests/test_workspace_file_parity.py``. The Workspace root
is the context's ``root``, which an indexer not yet ready leaves empty: that is no
root.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

#: The directory a candidate is cut at, and prefixed with, as a path segment.
_SEGMENT = "protocol-testing/"

#: The subject kinds whose source stamp reads ``file`` from the Workspace root. A
#: plugin topic's stamp reads the plugin root, so its ``file`` is left as written.
_PLACED_KINDS = ("requirement_tag", "file_symbol")


@dataclass(frozen=True)
class Placed:
    """Where a file given to a writer was placed.

    Attributes:
        given: The path as the asker wrote it.
        stored: The path the record stores.
        candidate: The candidate that named something (1, 2 or 3), or ``None``.
        no_root: Whether there was no Workspace root to place it from.
    """

    given: str
    stored: str
    candidate: int | None
    no_root: bool = False

    @property
    def note(self) -> str | None:
        """What the writer tells the asker; ``None`` when nothing changed."""
        if self.no_root:
            return "not placed: no Workspace root"
        if self.candidate is None:
            return f"not placed: no file at '{self.given}', as given or from {_SEGMENT}"
        if self.stored != self.given:
            return f"placed from '{self.given}' as '{self.stored}'"
        return None


def _candidates(given: str) -> list[tuple[int, str]]:
    found = [(1, given)]
    cut = given.rfind(_SEGMENT)
    while cut > 0 and given[cut - 1] != "/":
        cut = given.rfind(_SEGMENT, 0, cut)
    if cut > 0:
        found.append((2, given[cut:]))
    if not os.path.isabs(given) and not given.startswith(_SEGMENT):
        found.append((3, _SEGMENT + given))
    return found


def _under(path: str, root: str) -> bool:
    try:
        return path != root and os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def stored_form(path: str, root: str) -> str:
    """The form a record stores ``path`` in: root-relative under it, else absolute.

    Args:
        path: An absolute path, or one relative to ``root``.
        root: The Workspace root.

    Returns:
        The POSIX path relative to the root when the path resolves under it, or when it
        is spelled under the root through a link that leads out; otherwise the
        normalised absolute path.
    """
    full = os.path.abspath(os.path.join(root, path))
    real, real_root = os.path.realpath(full), os.path.realpath(root)
    if _under(real, real_root):
        return PurePath(os.path.relpath(real, real_root)).as_posix()
    spelled_root = os.path.abspath(root)
    if _under(full, spelled_root):
        return PurePath(os.path.relpath(full, spelled_root)).as_posix()
    return full


def place(
    given: str, root: str | None, *, test: Callable[[str], bool] | None = None
) -> Placed:
    """Place a file given to a writer, trying each candidate in order.

    Args:
        given: The path as the asker wrote it.
        root: The Workspace root; ``None`` or ``""`` is no root, never the current
            directory.
        test: Whether a candidate's absolute path names something; the disk by
            default.

    Returns:
        Where it was placed: the stored form of the first candidate that names
        something, or the path as given when none does.
    """
    if not root:
        return Placed(given, given, None, no_root=True)
    names = test if test is not None else os.path.exists
    for number, candidate in _candidates(given):
        full = os.path.join(root, candidate)
        if names(full):
            return Placed(given, stored_form(full, root), number)
    return Placed(given, given, None)


def place_subject(
    subject: dict[str, Any] | None, root: str | None
) -> tuple[dict[str, Any] | None, Placed | None]:
    """A subject with its file placed, when its stamp reads a Workspace-root file.

    Args:
        subject: ``{kind, value[, file]}``, or ``None``.
        root: The Workspace root.

    Returns:
        A copy of the subject with its ``file`` stored as placed, and the placing; the
        subject itself and ``None`` when it names no file, or is a plugin topic.
    """
    if not subject or subject.get("kind") not in _PLACED_KINDS:
        return subject, None
    if not subject.get("file"):
        return subject, None
    placed = place(subject["file"], root)
    return {**subject, "file": placed.stored}, placed
