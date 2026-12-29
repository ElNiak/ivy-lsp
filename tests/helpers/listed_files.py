"""The source files that a whole-tree test reads, as git lists them.

In a checkout git lists the files it tracks and the new ones that the repository's
own ignore files do not cover, so a new module counts before it is staged. Where git
lists nothing (an export, a copy, a folder that another repository ignores) every
file is read, hidden folders left out.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

_GIT_TIMEOUT_S = 60


def _listed_by_git(root: Path, folders: tuple[str, ...]) -> list[Path]:
    """Return the paths git tracks or would track; empty when it lists none.

    A ``GIT_*`` variable inherited from a git hook would point git at another
    repository, so none is passed on. The user's own ignore file is not read: the
    listing is the same on every machine.
    """
    env = {key: value for key, value in os.environ.items() if key[:4] != "GIT_"}
    command = ["git", "ls-files", "-z", "--cached", "--others"]
    command += ["--exclude-per-directory=.gitignore", "--", *folders]
    try:
        done = subprocess.run(
            command, cwd=root, env=env, capture_output=True, timeout=_GIT_TIMEOUT_S
        )
    except OSError:
        return []
    if done.returncode != 0:
        return []
    return [Path(os.fsdecode(name)) for name in done.stdout.split(b"\0") if name]


def _walked(root: Path, folders: tuple[str, ...]) -> list[Path]:
    return [
        path.relative_to(root)
        for folder in folders
        for path in (root / folder).rglob("*")
    ]


def python_files(root: Path, folders: tuple[str, ...]) -> list[Path]:
    """List the Python files under the given folders of *root*.

    Args:
        root: The repository's root, which holds the folders.
        folders: The folders to read, relative to *root*.

    Returns:
        The sorted paths, relative to *root*, of every ``.py`` file that exists
        and has no hidden part.

    Raises:
        AssertionError: There is none, so the caller would check nothing.
    """
    listed = _listed_by_git(root, folders) or _walked(root, folders)
    found = sorted(
        path
        for path in listed
        if path.suffix == ".py"
        and not any(part.startswith(".") for part in path.parts)
        and (root / path).is_file()
    )
    assert found, f"no Python file to read under {', '.join(folders)} of {root}"
    return found
