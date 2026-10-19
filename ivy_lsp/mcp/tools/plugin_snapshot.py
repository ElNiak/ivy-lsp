"""Which plugin commit a session snapshot is, read from the snapshot itself.

A session launched through the plugin's ``ivy-claude`` launcher runs an export of one
commit of the plugin repository, at ``<PANTHER root>/.plugin-snapshots/<sha>/``, and this
server is started from it, so ``CLAUDE_PLUGIN_ROOT`` names the export. The export is not
a checkout: ``git`` run in it walks up and answers for the repository around it. Whoever
names the plugin's commit asks here first, and runs ``git`` only for a root that is not a
snapshot.

A root is a snapshot when its parent directory is ``.plugin-snapshots``. Its commit is
the ``sha`` the export wrote into ``.session-snapshot.json``; with no manifest, the
directory's own name, which the export names after the commit. An export never holds an
uncommitted edit, so a snapshot is never dirty.

This is the engine's copy of the plugin's ``hooks/scripts/lib/plugin_snapshot.py``; the
plugin's ``tests/test_plugin_snapshot.py`` holds the names both read equal.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import NamedTuple

#: The directory every session snapshot is exported into.
SNAPSHOTS_DIRNAME = ".plugin-snapshots"
#: The file the export writes into each snapshot, naming its commit.
MANIFEST = ".session-snapshot.json"
#: Where the snapshot's files sit in the plugin repository: the path of a plugin-topic
#: source stamp, as a checkout at the same commit gives it.
BUNDLE = "plugins/panther-ivy-plugin"

_COMMIT_ID = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")


class SnapshotIdentity(NamedTuple):
    """What a plugin root says about being a session snapshot.

    Attributes:
        is_snapshot: True when the root's parent directory is ``.plugin-snapshots``.
        sha: The snapshot's commit, or ``None`` when it is no snapshot or its commit
            could not be read.
        problem: Why a snapshot's commit could not be read, in words; ``None``
            otherwise.
    """

    is_snapshot: bool
    sha: str | None
    problem: str | None


def snapshot_identity(root: Path | str) -> SnapshotIdentity:
    """Say whether a plugin root is a session snapshot, and which commit it is.

    No ``git`` is run: inside a snapshot it would answer for the enclosing repository.

    Args:
        root: The plugin root.

    Returns:
        ``SnapshotIdentity(False, None, None)`` for a root that is no snapshot; for a
        snapshot, its commit, or ``None`` and the reason.
    """
    root = Path(root)
    if root.parent.name != SNAPSHOTS_DIRNAME:
        return SnapshotIdentity(False, None, None)
    name = root.name
    manifest = root / MANIFEST
    if not manifest.exists():
        if _COMMIT_ID.match(name):
            return SnapshotIdentity(True, name, None)
        problem = (
            f"{manifest} is absent and the directory name {name!r} is not a commit id"
        )
        return SnapshotIdentity(True, None, problem)
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        problem = f"{manifest} could not be read ({type(exc).__name__})"
        return SnapshotIdentity(True, None, problem)
    sha = data.get("sha") if isinstance(data, dict) else None
    if not isinstance(sha, str) or not _COMMIT_ID.match(sha):
        return SnapshotIdentity(True, None, f"{manifest} names no commit")
    if _COMMIT_ID.match(name) and name != sha:
        problem = f"{manifest} names commit {sha[:7]}, but its directory is {name[:7]}"
        return SnapshotIdentity(True, None, problem)
    return SnapshotIdentity(True, sha, None)
