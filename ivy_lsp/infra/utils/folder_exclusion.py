"""Which folders of a workspace are not searched: the one place that says so.

A folder is left out by its name or by its place. The names are fixed:
:data:`DEFAULT_EXCLUDE_DIRS` for every search, :data:`RESOLVER_EXCLUDE_DIRS` for the
include resolver's. The places are the project's own ``exclude_paths``: those of the
workspace's ``.ivyworkspace`` markers, which
:func:`~ivy_lsp.core.workspace.detection.workspace_exclude_paths` joins, or
``IVY_LSP_EXCLUDE_PATHS``. The include resolver, the MCP server's own search for
``.ivy`` files, the search for requirement manifests, the list of protocols and the
file counts all ask here.
"""

from __future__ import annotations

import fnmatch
import functools
import os
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Tuple

from ivy_lsp.infra.observability import get_logger

logger = get_logger(__name__)

# The names every search skips, at any depth: version control, build output,
# environments and caches.
DEFAULT_EXCLUDE_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        "build",
        "dist",
        "submodules",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
    }
)

# The names the include resolver skips: those of every search, and folders of
# tests, examples and documentation, whose files give noisy parse warnings. The
# other searches read these, so a requirement manifest in a folder named "test"
# counts.
RESOLVER_EXCLUDE_DIRS = DEFAULT_EXCLUDE_DIRS | {
    "test",
    "include",
    "doc",
    "examples",
    "notebooks",
    "patches",
}

# Glob-style patterns the include resolver matches folder names against as well.
_RESOLVER_EXCLUDE_PATTERNS = (
    "pytest-of-*",
    "pytest-*",
)


def resolver_skips(name: str) -> bool:
    """Say whether the include resolver skips every folder called *name*.

    Args:
        name: A folder's own name.

    Returns:
        True when the name is one of :data:`RESOLVER_EXCLUDE_DIRS` or matches a
        pattern of the folders that pytest makes.
    """
    return name in RESOLVER_EXCLUDE_DIRS or any(
        fnmatch.fnmatch(name, pattern) for pattern in _RESOLVER_EXCLUDE_PATTERNS
    )


def may_name_a_protocol(name: str) -> bool:
    """Say whether a folder of ``protocol-testing/`` called *name* can be a protocol's.

    Args:
        name: The folder's own name.

    Returns:
        False for a hidden folder and for one that every search skips.
    """
    return not name.startswith(".") and name not in DEFAULT_EXCLUDE_DIRS


def path_in_workspace(path: str, workspace_root: str) -> str:
    """Write *path* in the form a walk from *workspace_root* gives it.

    ``.`` and ``..`` parts and doubled or trailing separators go. An absolute path,
    or one that leaves the root and comes back, is cut at the root, whichever link
    the two name the root by. A link below the root is not followed, as the walks
    follow none.

    Args:
        path: A path relative to the workspace root, or an absolute one.
        workspace_root: The workspace root.

    Returns:
        The path relative to the root. An absolute path outside it stays absolute, and
        a relative one keeps its leading ``..``.
    """
    written = path = os.path.normpath(path)
    if path.split(os.sep, 1)[0] == os.pardir:
        path = os.path.abspath(os.path.join(workspace_root, path))
    if not os.path.isabs(path):
        return written
    root = os.path.realpath(workspace_root)
    for folder in (*reversed(Path(path).parents), path):
        if os.path.realpath(folder) == root:
            return os.path.relpath(path, folder)
    return written


def paths_in_one_form(
    exclude_paths: Iterable[str], workspace_root: str
) -> Tuple[str, ...]:
    """Write excluded paths as :func:`is_excluded_path` compares them.

    It does not look whether the folders are there, so it is for a list that is not
    the workspace's own of today (:func:`excluded_in_one_form` is for that), such as
    the one a stored index was built with.

    Args:
        exclude_paths: The paths as a marker or a setting writes them.
        workspace_root: The root they are relative to.

    Returns:
        Each path as :func:`path_in_workspace` writes it, in the order given. An
        empty name and a separator alone exclude nothing and are left out. So is a
        path that names the root itself or a folder above it: it would leave
        nothing to work on. One WARNING names it.
    """
    places = []
    for written in exclude_paths:
        if not written.rstrip(os.sep):
            continue
        place = path_in_workspace(written, workspace_root)
        if _holds_the_workspace(place, workspace_root):
            _warn_of_a_refused_path(written, workspace_root)
            continue
        places.append(place)
    return tuple(places)


def excluded_in_one_form(
    exclude_paths: Iterable[str], workspace_root: str
) -> Tuple[str, ...]:
    """Write the paths that a workspace excludes now as the walks compare them.

    Args:
        exclude_paths: The paths as a marker or a setting writes them.
        workspace_root: The workspace root they are relative to.

    Returns:
        The paths as :func:`paths_in_one_form` writes them. One WARNING names each
        folder that is only there in another letter case: the comparison is exact.
    """
    places = paths_in_one_form(exclude_paths, workspace_root)
    real_root = os.path.realpath(workspace_root)
    for place in places:
        if (listed := _in_another_letter_case(place, real_root)) is not None:
            _warn_of_another_letter_case(os.path.join(real_root, place), listed)
    return places


def _in_another_letter_case(place: str, real_root: str) -> Optional[str]:
    """Find the folder that has *place*'s letters in another case.

    A disk that ignores letter case opens the folder by either name, so the names are
    looked for in the listings, which is where a walk takes them from.

    Returns:
        The folder's path as listed, or None when *place* is there as written or no
        folder has its letters. A path outside the workspace is not looked for.
    """
    if os.path.isabs(place):
        return None
    folder = real_root
    differs = False
    for part in place.split(os.sep):
        try:
            names = os.listdir(folder)
        except OSError:
            return None
        listed = part
        if part not in names:
            alike = [
                name
                for name in sorted(names)
                if name.casefold() == part.casefold()
                and os.path.isdir(os.path.join(folder, name))
            ]
            if not alike:
                return None
            listed, differs = alike[0], True
        folder = os.path.join(folder, listed)
    return folder if differs else None


@functools.lru_cache(maxsize=None)
def _warn_of_another_letter_case(written: str, listed: str) -> None:
    # Cached, so each folder is named once however many readers and markers ask.
    logger.warning(
        "exclude_paths names %s, which does not exist; the folder %s, which differs "
        "in letter case, is not excluded",
        written,
        listed,
    )


def _holds_the_workspace(place: str, workspace_root: str) -> bool:
    """Whether *place* is the workspace root or a folder above it."""
    if not os.path.isabs(place) and place.split(os.sep, 1)[0] not in (
        os.curdir,
        os.pardir,
    ):
        return False
    folder = os.path.realpath(os.path.join(workspace_root, place))
    return is_excluded_path(os.path.realpath(workspace_root), [folder])


@functools.lru_cache(maxsize=None)
def _warn_of_a_refused_path(written: str, workspace_root: str) -> None:
    # Cached, so each entry is named once however many readers ask.
    logger.warning(
        "exclude_paths names %r, which is the workspace %s itself or a folder above "
        "it; that entry is ignored",
        written,
        workspace_root,
    )


def is_excluded_path(rel_path: str, exclude_paths: Iterable[str]) -> bool:
    """Say whether *rel_path* is an excluded path or lies beneath one.

    The one path-prefix rule for ``exclude_paths``: the resolver's walk, the MCP
    server's own and the search for requirement manifests prune with it, and the
    tools' file counts filter with it, so a count and the walk it
    describes agree. A sibling that merely shares a name prefix
    (``dnsx`` beside ``dns``) is not excluded.

    Args:
        rel_path: A path relative to the workspace root, or an absolute one
            when *exclude_paths* are absolute.
        exclude_paths: Excluded paths of the same form, without a trailing
            separator.

    Returns:
        True when *rel_path* equals an excluded path or is a descendant of one.
    """
    return any(
        rel_path == ep or rel_path.startswith(ep + os.sep) for ep in exclude_paths
    )


def excluded_folder(
    path: str,
    workspace_root: str,
    walk_roots: Iterable[str],
    exclude_paths: Iterable[str],
) -> Optional[str]:
    """Name the excluded folder that keeps *path* out of a walk of the workspace.

    A path beneath one of *walk_roots* is left out when a folder between that
    root and the path is pruned, by name or as one of *exclude_paths*, as
    the include resolver's walks prune: below a root that is a link, by the folder's
    place in the workspace and not by where the link leads. The resolver's
    ``excluded_by`` asks it with its own roots; a caller with no resolver asks it
    with a workspace marker's.

    Args:
        path: An absolute path.
        workspace_root: The workspace root the roots are relative to.
        walk_roots: The walk's roots, relative to *workspace_root*: each
            layer's include paths, or the workspace's include paths, or ``""``.
        exclude_paths: The workspace's excluded paths, as a marker writes them.

    Returns:
        The pruning folder, relative to *workspace_root*, or None when no walk
        root holds *path* or none of its folders is pruned.
    """
    real = os.path.realpath(path)
    excluded = paths_in_one_form(exclude_paths, workspace_root)
    for rel in walk_roots:
        root = os.path.realpath(os.path.join(workspace_root, rel))
        if not real.startswith(root + os.sep):
            continue
        current = path_in_workspace(rel, workspace_root)
        parts = os.path.relpath(os.path.dirname(real), root).split(os.sep)
        for part in [""] + [p for p in parts if p not in ("", ".")]:
            if part:
                current = os.path.normpath(os.path.join(current, part))
                if resolver_skips(part):
                    return current
            for ep in excluded:
                if is_excluded_path(current, [ep]):
                    return ep
    return None


def why_not_searched(
    folder: str, workspace_root: str, exclude_paths: Iterable[str]
) -> Optional[str]:
    """Say why a search from the workspace root does not read *folder*.

    Args:
        folder: A folder, relative to *workspace_root*.
        workspace_root: The workspace root.
        exclude_paths: The project's excluded folders, relative to
            *workspace_root* or absolute.

    Returns:
        A clause that names the skipped name or the excluded folder, or None when
        a search reads the folder. It speaks for :func:`searched_folders`, not
        for the include resolver, which skips more names.
    """
    for name in os.path.normpath(folder).split(os.sep):
        if name in DEFAULT_EXCLUDE_DIRS:
            return f"every search skips a folder named {name}"
    path = os.path.normpath(os.path.join(workspace_root, folder))
    for written in exclude_paths:
        if written and is_excluded_path(
            path, [os.path.normpath(os.path.join(workspace_root, written))]
        ):
            return f"the project excludes {written}"
    return None


def searched_folders(
    start: str,
    exclude_paths: Iterable[str],
    onerror: Optional[Callable[[OSError], None]] = None,
) -> Iterator[Tuple[str, List[str]]]:
    """Walk the folders of *start* that a search reads.

    An excluded folder is not entered, nor one named in
    :data:`DEFAULT_EXCLUDE_DIRS`, at any depth. Such a name does not count for
    *start* itself. A link to a folder is not followed.

    Args:
        start: The folder the walk starts in.
        exclude_paths: The project's excluded folders, absolute.
        onerror: Given the error of each folder that cannot be listed and is not
            excluded.

    Yields:
        Each folder's path, below *start* as it is written, and its files' names.
    """
    excluded = [os.path.normpath(path) for path in exclude_paths]

    def _tell(exc: OSError) -> None:
        if onerror is not None and not is_excluded_path(
            os.path.normpath(exc.filename), excluded
        ):
            onerror(exc)

    for dirpath, dirnames, filenames in os.walk(start, onerror=_tell):
        if is_excluded_path(os.path.normpath(dirpath), excluded):
            dirnames.clear()
            continue
        dirnames[:] = [name for name in dirnames if name not in DEFAULT_EXCLUDE_DIRS]
        yield dirpath, filenames
