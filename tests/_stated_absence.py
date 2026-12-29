"""The stated-absence rule for what lies outside this repository.

Two things some tests read are not part of ivy-lsp: the protocol corpus, which is
the ``protocol-testing/`` folder of a ``panther_ivy`` checkout, and the
panther-ivy-plugin checkout beside this repository. When one is missing the test
**fails**: a test that passes by not running hides what it exists to catch. Set
``IVY_CORPUS_ABSENT=1`` or ``IVY_PLUGIN_ABSENT=1`` to state that the corpus or the
plugin is absent on purpose, as a clone of ivy-lsp alone must; the test is then
skipped, and the skip names the variable.

The corpus is there when its folder holds at least one ``.ivy`` file. The published
``panther_ms_ivy`` package installs a ``protocol-testing/`` folder that holds none,
and that is an absence. The plugin is there when its checkout holds anything but a
``.DS_Store``, which the macOS Finder leaves in a folder it shows. The empty folder of
a submodule that was not initialised is an absence too.

The statement covers the whole of a thing, never a part of it: a corpus or a plugin
that is there and lacks the path asked for is drift, and fails either way. What is
there is used whether or not its absence is stated.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import pytest

CORPUS_ABSENT = "IVY_CORPUS_ABSENT"
PLUGIN_ABSENT = "IVY_PLUGIN_ABSENT"


def _require(path: Path, root: Path, absence: str | None, variable: str) -> Path:
    """Return *path*, or apply the rule.

    *absence* says how *root*, the whole that *path* is a part of, is missing. It is
    None when *root* is there.
    """
    if absence is None:
        if path.exists():
            return path
        pytest.fail(f"{root} is there, but {path} is not: it moved or was removed")
    if os.environ.get(variable) == "1":
        pytest.skip(f"{absence}; {variable}=1 states that it is absent")
    pytest.fail(
        f"{absence}. A test does not pass by not running: put what is missing "
        f"there, or set {variable}=1 to state that it is absent on purpose."
    )


def _nearest(path: Path, name: str) -> Path:
    """Return the nearest folder called *name* among *path* and its parents."""
    return next(p for p in (path, *path.parents) if p.name == name)


@functools.cache
def _corpus_absence(root: Path) -> str | None:
    """Say how the corpus at *root* is missing, or None. Each root is read once."""
    if any(found.is_file() for found in root.rglob("*.ivy")):
        return None
    if not root.is_dir():
        return f"no protocol corpus: there is no folder {root}"
    names = ", ".join(sorted(entry.name for entry in root.iterdir())) or "nothing"
    return f"no protocol corpus: {root} has no .ivy file in it. It holds {names}"


def _plugin_absence(repository: Path) -> str | None:
    """Say how the plugin checkout at *repository* is missing, or None."""
    if not repository.is_dir():
        return f"no plugin checkout: there is no folder {repository}"
    if all(entry.name == ".DS_Store" for entry in repository.iterdir()):
        return f"no plugin checkout: {repository} is empty, or holds only a .DS_Store"
    return None


def require_corpus(path: Path) -> Path:
    """Return a path of the protocol corpus, under the stated-absence rule.

    Args:
        path: A folder or file under a ``protocol-testing`` folder, or that folder.

    Returns:
        *path*, which exists.

    Raises:
        pytest.fail.Exception: When the corpus is missing and ``IVY_CORPUS_ABSENT``
            is not ``1``, or when the corpus is there and *path* is not.
        pytest.skip.Exception: When the corpus is missing and its absence is stated.
    """
    root = _nearest(path, "protocol-testing")
    return _require(path, root, _corpus_absence(root), CORPUS_ABSENT)


def require_plugin(path: Path) -> Path:
    """Return a path of the plugin checkout, under the stated-absence rule.

    Args:
        path: The checkout's ``plugins/panther-ivy-plugin`` folder, or a path in it.

    Returns:
        *path*, which exists.

    Raises:
        pytest.fail.Exception: When the plugin is missing and ``IVY_PLUGIN_ABSENT``
            is not ``1``, or when the plugin is there and *path* is not.
        pytest.skip.Exception: When the plugin is missing and its absence is stated.
    """
    repository = _nearest(path, "panther-ivy-plugin").parents[1]
    return _require(path, repository, _plugin_absence(repository), PLUGIN_ABSENT)
