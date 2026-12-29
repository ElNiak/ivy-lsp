"""Where a file lies in its workspace when its protocol's folder is a link.

The engine knows a file by its real path. A protocol's folder, or the one that holds
them all, may be a link to a folder elsewhere, so a real path need not lie under
``protocol-testing/``. What asks which protocol a file belongs to, or shows a path to
a user, turns the real path back into the file's place here.
"""

from __future__ import annotations

import functools
import os
import time
from typing import Iterable, List, Mapping, Optional, Tuple

from ivy_lsp.infra.utils.folder_exclusion import is_excluded_path, may_name_a_protocol

_PROTOCOLS = "protocol-testing"
_NO_PLACES: Mapping[str, str] = {}

#: The links of a workspace, as :func:`linked_protocol_folders` lists them.
Links = Tuple[Tuple[str, str], ...]

# The coarsest clock of a file system, FAT's, gives two changes less than this apart
# one time.
_COARSEST_CLOCK_NS = 2_000_000_000


def linked_protocol_folders(workspace_root: str) -> Links:
    """List the protocol folders of a workspace that are links, by where they lead.

    A folder that two links name is listed once, under the first name. A link to a
    folder below ``protocol-testing/`` itself is left out, as is one to a folder that
    holds the workspace's protocols: the files there keep their own place.
    ``protocol-testing/`` comes last when it is a link itself, unless it leads to a
    folder that holds the workspace.

    Args:
        workspace_root: The workspace root; "" for none, which has no folders.

    Returns:
        ``(folder, place)`` pairs: the real path a link leads to, and the link's path
        from the root, such as ``protocol-testing/quic``. An inner folder comes before
        the one that holds it.
    """
    if not workspace_root:
        return ()
    protocols = os.path.join(workspace_root, _PROTOCOLS)
    names = _names_of_links(workspace_root)
    is_link = os.path.islink(protocols)
    if not names and not is_link:
        return ()
    own = os.path.realpath(protocols)
    places: dict[str, str] = {}
    for name in names:
        # Followed at each call: what a link leads to can come, go or be another
        # folder while the protocols' folder stays as it is.
        folder = os.path.realpath(os.path.join(own, name))
        if (
            os.path.isdir(folder)
            and not is_excluded_path(folder, [own])
            and not is_excluded_path(own, [folder])
        ):
            places.setdefault(folder, os.path.join(_PROTOCOLS, name))
    links = sorted(places.items(), key=lambda pair: -len(pair[0]))
    if is_link and not is_excluded_path(os.path.realpath(workspace_root), [own]):
        links.append((own, _PROTOCOLS))
    return tuple(links)


def _names_of_links(workspace_root: str) -> Tuple[str, ...]:
    # Adding, removing or replacing a link moves the time the folder was last changed,
    # so the names are kept by that time. One that a later change could still have too
    # says nothing: the names are then read at each call. A folder that cannot be
    # listed has none.
    if not workspace_root:
        return ()
    protocols = os.path.join(workspace_root, _PROTOCOLS)
    try:
        state = os.stat(protocols)
        if time.time_ns() - state.st_mtime_ns > _COARSEST_CLOCK_NS:
            identity = (state.st_dev, state.st_ino)
            return _kept_names(protocols, state.st_mtime_ns, identity)
        return _links_below(protocols)
    except OSError:
        return ()


@functools.lru_cache(maxsize=32)
def _kept_names(
    protocols: str, changed: int, identity: Tuple[int, int]
) -> Tuple[str, ...]:
    # *identity* tells two folders of one time apart, when the path is a link.
    return _links_below(protocols)


def _links_below(protocols: str) -> Tuple[str, ...]:
    return tuple(
        name
        for name in sorted(os.listdir(protocols))
        if may_name_a_protocol(name) and os.path.islink(os.path.join(protocols, name))
    )


def linked_folder_of(
    path: str, workspace_root: str, links: Optional[Links] = None
) -> Optional[Tuple[str, str]]:
    """Find the protocol folder that holds a file, when a link leads to it.

    Args:
        path: The file's real path.
        workspace_root: The workspace root.
        links: What :func:`linked_protocol_folders` lists for the root, from a caller
            that asks for many files; None to read it here.

    Returns:
        The folder's real path and its place in the workspace, or None when the file
        is reached through no link. Where ``protocol-testing/`` itself is the link,
        the folder is that of the file's protocol; a file that lies directly in it
        belongs to none, and is paired with its own place.
    """
    if links is None:
        links = linked_protocol_folders(workspace_root)
    for folder, place in links:
        if is_excluded_path(path, [folder]):
            protocol = path[len(folder) + 1 :].partition(os.sep)[0]
            if place == _PROTOCOLS and protocol:
                return os.path.join(folder, protocol), os.path.join(place, protocol)
            return folder, place
    return None


def place_in_workspace(
    path: str, workspace_root: str, links: Optional[Links] = None
) -> str:
    """Return the place of a file or folder in its workspace.

    Args:
        path: An absolute path.
        workspace_root: The workspace root.
        links: As :func:`linked_folder_of` takes them.

    Returns:
        The path from the root: below a protocol folder that is a link, by the
        link's name; else as :func:`os.path.relpath` gives it.
    """
    linked = linked_folder_of(path, workspace_root, links)
    if linked is None:
        return os.path.relpath(path, workspace_root)
    folder, place = linked
    return os.path.normpath(os.path.join(place, os.path.relpath(path, folder)))


def files_at_their_place(
    files: Iterable[str],
    workspace_root: str,
    exclude_paths: Iterable[str],
    places_of_links: Mapping[str, str] = _NO_PLACES,
    links: Optional[Links] = None,
) -> List[Tuple[str, str]]:
    """Give each found file its place, and leave out those in an excluded folder.

    A walk that starts at the workspace root follows no link to a folder. It meets
    the files of a linked protocol where the link leads, when that is inside the
    workspace, while ``exclude_paths`` names a folder by its place below the link. A
    walk of an include path can start at a link, one that does not give the folder its
    name included: the files are placed by the name that does.

    Args:
        files: The files a search found, relative to the root or absolute.
        workspace_root: The workspace root.
        exclude_paths: The excluded folders, as
            :func:`~ivy_lsp.infra.utils.folder_exclusion.paths_in_one_form` writes
            them.
        places_of_links: The place of each absolute path of *files* that was reached
            by a link to the file alone, as the include resolver keeps it.
        links: As :func:`linked_folder_of` takes them.

    Returns:
        ``(place, path)`` pairs in the order given: the file's place, relative to the
        root, and the path as it was found.
    """
    excluded = tuple(exclude_paths)
    if links is None:
        links = linked_protocol_folders(workspace_root)
    names = _names_of_links(workspace_root)
    # A link's folder is known by its real path. What a walk found is real below the
    # real root but for the link that an include path started at, as the walk itself
    # follows no link to a folder.
    real_root = os.path.realpath(workspace_root) if links or names else workspace_root
    behind: dict[str, str] = {}  # Where each such link leads.
    placed = []
    for path in files:
        if os.path.isabs(path):
            place = places_of_links.get(path) or place_in_workspace(
                path, workspace_root, links
            )
        elif links or names:
            found = os.path.normpath(os.path.join(real_root, path))
            parts = os.path.relpath(found, real_root).split(os.sep)
            if parts[0] == _PROTOCOLS and len(parts) > 2 and parts[1] in names:
                name = parts[1]
                if name not in behind:
                    behind[name] = os.path.realpath(
                        os.path.join(real_root, _PROTOCOLS, name)
                    )
                found = os.path.join(behind[name], *parts[2:])
            place = place_in_workspace(found, real_root, links)
        else:
            place = path
        if not is_excluded_path(place, excluded):
            placed.append((place, path))
    return placed


def named_by_place(
    files: List[str], workspace_root: str, exclude_paths: Iterable[str]
) -> List[str]:
    """Name what a walk of the workspace found as every reader names it.

    Args:
        files: The files a walk from the root, or from folders below it, found.
        workspace_root: The workspace root.
        exclude_paths: As :func:`files_at_their_place` takes them.

    Returns:
        The place of each file outside the excluded folders, sorted and once. The list
        itself when no protocol's folder is a link: the walk left those folders out.
    """
    links = linked_protocol_folders(workspace_root)
    if not links and not _names_of_links(workspace_root):
        return files
    placed = files_at_their_place(files, workspace_root, exclude_paths, links=links)
    return sorted({place for place, _path in placed})
