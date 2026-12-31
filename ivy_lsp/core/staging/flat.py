"""Flat staging -- one directory with one symlink per .ivy file.

The Ivy parser resolves an include by bare name in one flat directory.
FlatStagingStrategy, extracted from IncludeResolver.create_staging_directory(),
builds that directory for external tools: a temp directory where each
basename maps to exactly one file. First sorted path wins for basename
collisions.

Per-layer staging (for multi-protocol workspaces) is not a strategy class;
it is ``IncludeResolver.build_layered_staging`` in
``ivy_lsp.core.indexer.include_resolver``.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Set, Tuple

from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.shared_folder import is_planted

logger = get_logger(__name__)

# Prefixes a link's name while it is made, before it is renamed over its real
# name. No include can name it (an Ivy module name never starts with a dot), and
# the sweep at the end of every relink removes one a crashed relink left behind.
_RELINK_PREFIX = ".ivy-lsp-relink-"

_STALE_THRESHOLD_SECS = 3600

# Names the process a staging directory belongs to. Without it the GC judges
# by mtime alone, and a long-lived server -- whose directory is created once
# at startup and never rewritten -- ages past the threshold and is deleted
# while still in use.
_OWNER_FILENAME = ".ivy-lsp-owner"

# Upper bound on how long a live owner protects its directory. PIDs are
# recycled, so a dead owner's PID can come back attached to an unrelated
# process and pin a directory indefinitely; past this age reclaim regardless.
_MAX_LIFETIME_SECS = 86400


class StagingDirRegistry:
    """A thread-safe set of staging directory paths, removed together by a drain."""

    def __init__(self) -> None:  # noqa: D107
        self._paths: Set[str] = set()
        self._paths_lock = threading.Lock()

    def add(self, path: str) -> None:
        """Register *path*; registering it twice keeps one entry.

        Args:
            path: A staging directory's path.
        """
        with self._paths_lock:
            self._paths.add(path)

    def discard(self, path: str) -> None:
        """Forget *path*, if it is registered.

        Args:
            path: A staging directory's path.
        """
        with self._paths_lock:
            self._paths.discard(path)

    def drain(self) -> None:
        """Remove every registered directory and empty the registry.

        Never logs, and is idempotent: a second call finds the registry
        empty. A directory already gone is skipped.
        """
        with self._paths_lock:
            paths = list(self._paths)
            self._paths.clear()
        for path in paths:
            shutil.rmtree(path, ignore_errors=True)

    def __contains__(self, path: object) -> bool:
        """Whether *path* is registered."""
        with self._paths_lock:
            return path in self._paths


# Every staging directory this process prepared and has not removed. A process
# that ends by os._exit skips atexit, so it drains this itself before exiting;
# one that leaves through the interpreter drains it from atexit.
staging_dirs = StagingDirRegistry()


def drain_staging_dirs() -> None:
    """Remove every directory in ``staging_dirs`` and empty it.

    Never logs, so it can run where logging is no longer safe. It takes the
    registry's lock, so it is not for a signal handler. Idempotent.
    """
    staging_dirs.drain()


atexit.register(drain_staging_dirs)


def _owner_is_alive(staging_dir: str) -> bool:
    """Whether *staging_dir* is claimed by a process that still exists.

    An unreadable, missing, or malformed marker returns ``False`` so that
    directories predating the marker keep the original mtime-only behaviour.

    Args:
        staging_dir: Absolute path to a candidate staging directory.
    """
    try:
        with open(os.path.join(staging_dir, _OWNER_FILENAME)) as fh:
            pid = int(json.load(fh)["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return False

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Alive, just owned by another user -- still must not be reclaimed.
        return True
    except OSError:
        return False
    return True


def relink_in_place(directory: str, links: Mapping[str, str]) -> Set[str]:
    """Make the links in *directory* exactly *links*, never leaving a kept name missing.

    A name whose link is absent or points elsewhere gets a new link under a
    temporary name in the same directory, renamed over the name in one step, so
    a compile reading the directory meanwhile finds either the old link or the
    new one. Links whose names are not in *links* are removed last. Regular
    files and folders in *directory* (the owner marker, the per-layer folders)
    are never touched.

    Args:
        directory: An existing staging directory.
        links: Link name -> the path the link points to.

    Returns:
        The names that point to their target when the call returns; a link
        that could not be made is logged and left out.
    """
    linked: Set[str] = set()
    tag = f"{_RELINK_PREFIX}{os.getpid()}-{threading.get_ident()}-"
    for name, target in links.items():
        path = os.path.join(directory, name)
        try:
            if os.path.islink(path) and os.readlink(path) == target:
                linked.add(name)
                continue
        except OSError:
            pass
        temporary = os.path.join(directory, tag + name)
        try:
            if os.path.lexists(temporary):
                os.unlink(temporary)
            os.symlink(target, temporary)
            os.replace(temporary, path)
            linked.add(name)
        except OSError as exc:
            logger.warning("Failed to link %s to %s: %s", path, target, exc)
            if os.path.lexists(temporary):
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
    for entry in os.scandir(directory):
        if entry.name in links or not entry.is_symlink():
            continue
        try:
            os.unlink(entry.path)
        except OSError as exc:
            logger.warning("Failed to remove stale link %s: %s", entry.path, exc)
    return linked


def _plan_links(source_files: List[str]) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Plan a flat directory's links: one per basename, the first sorted path wins.

    Args:
        source_files: Absolute paths of the files to stage.

    Returns:
        ``(links, collision_map)``: basename -> the path it links to, and
        basename -> every path sharing it, for the basenames more than one
        file has.
    """
    basename_to_paths: Dict[str, List[str]] = {}
    for filepath in source_files:
        basename_to_paths.setdefault(os.path.basename(filepath), []).append(filepath)
    collision_map = {
        basename: list(paths)
        for basename, paths in basename_to_paths.items()
        if len(paths) > 1
    }
    links: Dict[str, str] = {}
    for filepath in sorted(source_files):
        links.setdefault(os.path.basename(filepath), filepath)
    return links, collision_map


@dataclass(frozen=True)
class StagingResult:
    """Result of a staging preparation operation.

    Frozen to prevent mutation after creation.
    """

    staging_dir: Optional[str]
    staged_files: Dict[str, str]  # basename -> original absolute path
    collision_map: Dict[str, List[str]]  # basename -> all colliding paths


class FlatStagingStrategy:
    """Create a flat temp directory with one symlink per .ivy basename."""

    def __init__(self) -> None:  # noqa: D107
        self._staging_dir: Optional[str] = None
        self._staged_files: Dict[str, str] = {}
        self._collision_map: Dict[str, List[str]] = {}

    def prepare(self, source_files: List[str], workspace_root: str) -> StagingResult:
        """Create flat staging directory with symlinks."""
        self._cleanup_stale_dirs()

        staging = tempfile.mkdtemp(prefix="ivy-lsp-stage-")
        staging_dirs.add(staging)
        self._staging_dir = staging
        self._write_owner_marker(staging)
        self._staged_files.clear()
        links, self._collision_map = _plan_links(source_files)

        # Create symlinks (sorted order, first wins)
        for basename, filepath in links.items():
            link_path = os.path.join(staging, basename)
            if os.path.lexists(link_path):
                continue
            try:
                os.symlink(filepath, link_path)
                self._staged_files[basename] = filepath
            except OSError as exc:
                logger.warning("Failed to create symlink for %s: %s", filepath, exc)

        # C2 fix: detect total staging failure
        if source_files and not self._staged_files:
            logger.error(
                "Staging failed: %d source files but no symlinks created in %s. "
                "Include resolution will fall back to workspace root only.",
                len(source_files),
                staging,
            )

        return StagingResult(
            staging_dir=staging,
            staged_files=dict(self._staged_files),
            collision_map=dict(self._collision_map),
        )

    def relink(
        self, source_files: List[str], other_links: Mapping[str, str]
    ) -> StagingResult:
        """Re-link the existing staging directory in place for *source_files*.

        The links are planned by :meth:`prepare`'s rule. Another link is kept
        under each name no source file takes, as
        ``IncludeResolver.create_staging_directory`` stages them at start. The
        directory keeps its path; see :func:`relink_in_place`. A directory
        removed from under the server is made again at the same path, with
        its owner marker, and registered again for the drain.

        Args:
            source_files: Absolute paths of the files to stage now.
            other_links: The name of a link to a source file, or of a
                standard-library file -> the file's path.

        Returns:
            The directory, the files staged and the collision map.

        Raises:
            RuntimeError: When no staging directory has been prepared.
        """
        if self._staging_dir is None:
            raise RuntimeError("no staging directory to re-link")
        if not os.path.isdir(self._staging_dir):
            os.makedirs(self._staging_dir, exist_ok=True)
            staging_dirs.add(self._staging_dir)
            self._write_owner_marker(self._staging_dir)
        links, collision_map = _plan_links(source_files)
        wanted = dict(links)
        for name, target in other_links.items():
            wanted.setdefault(name, target)
        linked = relink_in_place(self._staging_dir, wanted)
        self._staged_files = {
            name: path for name, path in links.items() if name in linked
        }
        self._collision_map = collision_map
        return StagingResult(
            staging_dir=self._staging_dir,
            staged_files=dict(self._staged_files),
            collision_map=dict(self._collision_map),
        )

    def resolve(self, include_name: str, from_file: str) -> Optional[str]:
        """Resolve via the flat staging directory."""
        if not self._staging_dir:
            return None
        fname = include_name + ".ivy"
        candidate = os.path.join(self._staging_dir, fname)
        if os.path.isfile(candidate):
            return os.path.realpath(candidate)
        return None

    def cleanup(self) -> None:
        """Remove staging directory; drop it from the registry once it is gone.

        A removal that fails part way leaves the directory registered, for the
        drain. H4 fix: restore onerror logging.
        """
        if self._staging_dir and os.path.isdir(self._staging_dir):

            def _on_error(func, path, exc_info):
                logger.warning(
                    "Staging cleanup error: %s on %s: %s",
                    func.__name__,
                    path,
                    exc_info[1],
                )

            shutil.rmtree(self._staging_dir, onerror=_on_error)
        if self._staging_dir and not os.path.lexists(self._staging_dir):
            staging_dirs.discard(self._staging_dir)
        self._staging_dir = None
        self._staged_files.clear()
        self._collision_map.clear()

    @property
    def is_active(self) -> bool:
        """Whether staging has been prepared and is usable."""
        return self._staging_dir is not None and os.path.isdir(self._staging_dir)

    @property
    def collision_map(self) -> Dict[str, List[str]]:
        """Basename collision map from last prepare()."""
        return dict(self._collision_map)

    @property
    def staged_files(self) -> Dict[str, str]:
        """Basename -> original path from last prepare()."""
        return dict(self._staged_files)

    @staticmethod
    def _write_owner_marker(staging_dir: str) -> None:
        """Record which process owns *staging_dir*, so the GC can spare it."""
        try:
            with open(os.path.join(staging_dir, _OWNER_FILENAME), "w") as fh:
                json.dump({"pid": os.getpid(), "created": time.time()}, fh)
        except OSError:
            logger.debug(
                "Could not write staging owner marker in %s",
                staging_dir,
                exc_info=True,
            )

    def _cleanup_stale_dirs(self) -> None:
        """Remove staging directories that are stale AND unowned.

        Age alone is not evidence a directory is abandoned: the MCP server
        creates its staging directory once at startup and never rewrites it,
        so an hour later a live server's directory looks exactly like a
        leaked one. Deleting it breaks every subsequent include resolution.

        Another user's directory is passed over: only its owner may remove it, and
        its marker can be a pipe that nobody writes to.
        """
        tmpdir = tempfile.gettempdir()
        now = time.time()
        own = os.path.realpath(self._staging_dir) if self._staging_dir else None

        for entry in os.scandir(tmpdir):
            if not entry.name.startswith("ivy-lsp-stage-") or not entry.is_dir(
                follow_symlinks=False
            ):
                continue
            if is_planted(entry.path):
                continue
            if own is not None and os.path.realpath(entry.path) == own:
                continue
            try:
                age = now - entry.stat().st_mtime
                if age <= _STALE_THRESHOLD_SECS:
                    continue
                if age < _MAX_LIFETIME_SECS and _owner_is_alive(entry.path):
                    continue
                shutil.rmtree(entry.path, ignore_errors=True)
            except OSError:
                pass
