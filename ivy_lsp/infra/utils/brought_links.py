"""The one rule for links: what a repository brings along decides nothing outside.

A folder of the workspace may be a symbolic link to a folder elsewhere, and the engine
follows it when the user made the link. One that the repository holds came with it: its
author chose where it leads, on the disk of whoever cloned it. The engine stores nothing
behind such a link that leads out of the workspace, and takes no record from there.
Models, requirement manifests and the protocol's ``.ivyworkspace`` marker behind it are
still read, as is a model file that is itself a link.

A link of the user's own can end in another repository. The links that this one holds
further on along the path are asked the same way: they may lead anywhere in it, and not
out of it. When the user's link points straight at a link of the other repository, both
are followed as one, and that is the user's.

Whoever is about to follow a folder of the workspace asks here first:
:mod:`ivy_lsp.infra.utils.protocol_store` for what the engine keeps for a protocol,
:mod:`ivy_lsp.infra.utils.workspace_bounds` for a file that a record names,
:mod:`ivy_lsp.infra.observability.session` for ``.observability``,
:mod:`ivy_lsp.mcp.tools.pointer_resolver` for another session's questions, and
:mod:`ivy_lsp.core.workspace.detection` for the place where PANTHER has its
``panther_ivy``.
"""

from __future__ import annotations

import os

from ivy_lsp.infra.utils.git_reads import (
    HELD_BY_THE_REPOSITORY,
    nearest_repository,
    not_the_users_link,
)

#: What git said of a link, by the link's entry in the file system. A link that is made
#: anew, as git does when it changes one, is another entry.
_known: dict[tuple[int, int, int], str | None] = {}


def brought_link_out(root: str, place: str) -> tuple[str, str] | None:
    """Find the link by which a repository leads a place out of a folder.

    Args:
        root: The folder, such as the workspace root. It may be a link itself, as the
            user named it.
        place: The place, a path from *root* without ``..``. It need not exist.

    Returns:
        The link's path, and what it is, a noun phrase. None when the place stays
        below *root*, and when each link that leads out is one that the user made. The
        repository in which such a link ends counts like *root* for the links after it.
    """
    workspace = os.path.realpath(root)
    other = None
    here = root
    for name in place.split(os.sep):
        here = os.path.join(here, name)
        if not os.path.islink(here):
            continue
        real = os.path.realpath(here)
        if any(stays_below(real, home) for home in (workspace, other) if home):
            continue
        what = _whose(here)
        if what is not None:
            return here, what
        other = nearest_repository(real)
    return None


def stays_below(real: str, folder: str) -> bool:
    """Say whether a real path is a folder, itself a real path, or lies in it."""
    return real == folder or real.startswith(os.path.join(folder, ""))


def _whose(link: str) -> str | None:
    """Ask :func:`not_the_users_link` once for each link; it can take git a while."""
    try:
        entry = os.lstat(link)
    except OSError:
        return not_the_users_link(link)
    key = (entry.st_dev, entry.st_ino, entry.st_ctime_ns)
    if key not in _known:
        said = not_the_users_link(link)
        if said not in (None, HELD_BY_THE_REPOSITORY):
            return said  # Git gave no answer. It may the next time.
        _known[key] = said
    return _known[key]
