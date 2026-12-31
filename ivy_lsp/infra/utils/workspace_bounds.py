"""Whether a path that a file of the workspace names may be read.

A record, or another file of the workspace, may have been written by someone else. A
path in it that leads out, by ``..``, as an absolute path or through a symbolic link,
could make the engine read or copy a private file of the user. So could one that leads
into a ``.git`` folder, whose settings can hold an access token.

The folder of a protocol, or ``protocol-testing/`` itself, may be a symbolic link to a
folder elsewhere, and what lies behind it belongs to the workspace. That holds for a
link that the user made. One that the repository holds came with it, so what is behind
it counts as outside, as does what is behind any other link that leads out.

Three places outside may be read all the same, as the user chose them, or git holds
them for the user: Ivy's standard library, the folders of the environment variable
``IVY_LSP_INCLUDE_PATHS`` (not those of a file in the workspace), and the tracked files
of the repository that holds the workspace.
"""

from __future__ import annotations

import os
from typing import Iterator

from ivy_lsp.infra.utils.brought_links import brought_link_out
from ivy_lsp.infra.utils.folder_exclusion import is_excluded_path
from ivy_lsp.infra.utils.git_reads import tracked_beside
from ivy_lsp.infra.utils.linked_folders import linked_folder_of
from ivy_lsp.infra.utils.protocol_store import LeadsOut, no_link_opener

_IN_GIT = "it leads into a .git folder, whose settings can hold an access token"


def real_path_in_workspace(path: str, workspace_root: str) -> str:
    """Return the real path of a file that a record names, when it may be read.

    Args:
        path: The path, absolute or from *workspace_root*. It need not exist.
        workspace_root: The workspace root; "" for none, which holds nothing.

    Returns:
        The path with every link in it followed. A caller opens this one, as *path*
        can lead elsewhere by then (:func:`read_in_workspace`).

    Raises:
        LeadsOut: The path leads out of the workspace and to none of the places that
            the module names, or into a ``.git`` folder, or it is no path at all. The
            text is a clause.
    """
    if not workspace_root:
        raise LeadsOut("there is no workspace root")
    root = os.path.realpath(workspace_root)
    try:
        real = os.path.realpath(os.path.join(root, path))
    except ValueError:
        raise LeadsOut("it is no path that a disk can hold") from None
    why = None
    if is_excluded_path(real, [root]):
        holder = root
    elif (linked := linked_folder_of(real, workspace_root)) is not None:
        # From the folder above: a protocol's own folder may be the one called .git.
        holder = os.path.dirname(linked[0])
        why = _way_through_a_link(linked[1], root)
    else:
        why = "it leads out of the workspace"
    if why is not None:
        found = next(_places_outside(real, workspace_root), None)
        if found is None:
            raise LeadsOut(why)
        holder = found
    if _is_in_a_git_folder(real, holder):
        raise LeadsOut(_IN_GIT)
    return real


def read_in_workspace(path: str, workspace_root: str) -> bytes:
    """Read a file that a record names.

    Args:
        path: As :func:`real_path_in_workspace` takes it.
        workspace_root: As :func:`real_path_in_workspace` takes it.

    Returns:
        The file's bytes.

    Raises:
        LeadsOut: As :func:`real_path_in_workspace` raises it.
        OSError: The file cannot be read, or became a link since it was looked at.
    """
    real = real_path_in_workspace(path, workspace_root)
    with open(real, "rb", opener=no_link_opener) as handle:
        return handle.read()


def _way_through_a_link(place: str, root: str) -> str | None:
    """Say why what lies behind the link at *place* is outside; None when it is not."""
    # The protocol's folder, protocol-testing/ that holds it, or both are links.
    found = brought_link_out(root, place)
    if found is None:
        return None
    link, what = found
    return (
        f"it leads out of the workspace through {os.path.relpath(link, root)}, {what}"
    )


def _places_outside(real: str, workspace_root: str) -> Iterator[str]:
    """Yield the folders outside the workspace that hold *real* and may be read."""
    from ivy_lsp.core.environment import ivy_stdlib_dir
    from ivy_lsp.infra.config import environment_include_paths

    folders = [ivy_stdlib_dir()]
    root = os.path.abspath(workspace_root)
    for name in environment_include_paths():
        folder = os.path.abspath(os.path.join(root, name))
        # One in the workspace names no place outside: a link there is judged as such.
        if not is_excluded_path(folder, [root, os.path.realpath(root)]):
            folders.append(folder)
    for folder in filter(None, folders):
        folder = os.path.realpath(folder)
        if is_excluded_path(real, [folder]):
            yield folder
    if tracked_beside(root, real):
        yield os.path.dirname(real)


def _is_in_a_git_folder(real: str, holder: str) -> bool:
    """Say whether *real* is ``.git``, or lies in one, somewhere below *holder*."""
    here = holder
    for name in os.path.relpath(real, holder).split(os.sep):
        below = os.path.join(here, name)
        # A file system can find the folder under other names than its own.
        if name.casefold() == ".git" or _are_one(below, os.path.join(here, ".git")):
            return True
        here = below
    return False


def _are_one(path: str, other: str) -> bool:
    try:
        return os.path.samestat(os.lstat(path), os.lstat(other))
    except OSError:
        return False
