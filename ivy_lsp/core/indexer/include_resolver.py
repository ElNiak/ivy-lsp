"""Resolve Ivy ``include`` directives to absolute file paths."""

from __future__ import annotations

import errno
import os
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    AbstractSet,
    Any,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
)

from ivy_lsp.core.environment import ivy_stdlib_dir
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.folder_exclusion import (
    excluded_folder,
    excluded_in_one_form,
    is_excluded_path,
    path_in_workspace,
    resolver_skips,
)
from ivy_lsp.infra.utils.linked_folders import (
    Links,
    linked_folder_of,
    linked_protocol_folders,
    place_in_workspace,
)

if TYPE_CHECKING:
    from ivy_lsp.core.staging.flat import FlatStagingStrategy

logger = get_logger(__name__)


@dataclass(frozen=True)
class DiskRefresh:
    """The workspace files a refresh from disk found added and removed.

    Paths are as :meth:`IncludeResolver.find_all_ivy_files` reports them.
    """

    added: FrozenSet[str] = frozenset()
    removed: FrozenSet[str] = frozenset()


@dataclass
class _FileLinks:
    """The ``.ivy`` files that are links, as one walk of the workspace met them."""

    # Each link's place in the workspace -> the real path of its file.
    targets: Dict[str, str] = field(default_factory=dict)
    # The files the walk also met under their own name.
    direct: Set[str] = field(default_factory=set)

    def note(self, walked: str, place: str, real: str) -> None:
        """Put down a file the walk met at *walked*, its *place* below the root."""
        if os.path.islink(walked):
            self.targets[place] = real
        else:
            self.direct.add(real)

    def places(self) -> Dict[str, str]:
        """Return the place of each file that the walk met as a link only."""
        found: Dict[str, str] = {}
        for place, real in sorted(self.targets.items()):
            if real not in self.direct:
                found.setdefault(real, place)
        return found

    def names(self, folders: Iterable[str] = (os.curdir,)) -> Dict[str, str]:
        """Return each link's own name -> its file, of the links below *folders*."""
        below = tuple(folders)
        found: Dict[str, str] = {}
        for place, real in sorted(self.targets.items()):
            if os.curdir in below or is_excluded_path(place, below):
                found.setdefault(os.path.basename(place), real)
        return found


_STALE_THRESHOLD_SECS = 3600  # 1 hour


def discover_stdlib_modules(ivy_include_path: Optional[str] = None) -> frozenset:
    """Scan the Ivy stdlib directory and return all module basenames.

    Args:
        ivy_include_path: Explicit path to the stdlib directory.  If *None*,
            asks Ivy through :func:`ivy_lsp.core.environment.ivy_stdlib_dir`.

    Returns:
        frozenset of module basenames (e.g. ``{"order", "collections", "tls", ...}``).
        Empty, with a WARNING naming the reason, when Ivy cannot report a
        stdlib directory, the directory is missing, or it holds no ``.ivy``
        file.
    """
    std_dir = ivy_include_path
    if std_dir is None:
        std_dir = ivy_stdlib_dir()
        if std_dir is None:
            logger.warning(
                "No stdlib modules discovered: Ivy did not report a standard "
                "library directory"
            )
            return frozenset()

    if not os.path.isdir(std_dir):
        logger.warning("No stdlib modules discovered: directory %s is missing", std_dir)
        return frozenset()

    modules = frozenset(f[:-4] for f in os.listdir(std_dir) if f.endswith(".ivy"))
    if not modules:
        logger.warning(
            "No stdlib modules discovered: directory %s holds no .ivy file", std_dir
        )
    return modules


class IncludeResolver:
    """Resolve ``include X`` to absolute file paths.

    Search order:
    1. Same directory as the including file
    2. Staging directory (flat symlinks, when active)
    3. Workspace root directory
    4. Standard library (``ivy/include/1.7/``)
    """

    def __init__(
        self,
        workspace_root: str,
        ivy_include_path: Optional[str] = None,
        exclude_paths: Optional[List[str]] = None,
        include_paths: Optional[List[str]] = None,
        workspace_layers: Optional[List] = None,
    ) -> None:
        """Initialize resolver with workspace root and search paths."""
        self._workspace_root = os.path.realpath(workspace_root)
        self._ivy_include_path = ivy_include_path
        # The library's module names, with the directory they were listed from.
        self._stdlib_modules: Optional[Tuple[str, frozenset]] = None
        self._exclude_paths = excluded_in_one_form(
            exclude_paths or (), self._workspace_root
        )
        self._include_paths = [p.rstrip(os.sep) for p in (include_paths or [])]
        self._staging_dir: Optional[str] = None
        self._staged_files: Dict[str, str] = {}
        # Collision tracking: basename → list of all source paths that share it.
        self._collision_map: Dict[str, List[str]] = {}
        # Per-partition staging directories (populated by build_partitioned_staging).
        self._partition_staging: Dict[str, str] = {}
        # File → partition ID mapping (populated by build_partitioned_staging).
        self._file_to_partition: Dict[str, str] = {}
        self._workspace_layers = workspace_layers or []
        # File → layer ID mapping (populated when workspace_layers is set)
        self._file_to_layer: Dict[str, str] = {}
        # Layer ID → layer object mapping (populated by build_layered_staging)
        self._layer_by_id: Dict[str, Any] = {}
        # Track files we've already warned about (dedup layer routing warnings)
        self._warned_routing_miss: set = set()
        # Thread safety: protects staging rebuild during set_active_workspace
        self._staging_lock = threading.Lock()
        self._staging_strategy: Optional["FlatStagingStrategy"] = None
        # Currently active layers (empty set = all layers active)
        self._active_layers: set = set()
        # Each folder the last walk of the workspace's files read, with the
        # modification time it read there (None: the folder changed while the
        # walk ran, so the walk may have missed a file). Swapped whole, never
        # changed in place, so a check reads one walk's record.
        self._folder_mtimes: Dict[str, Optional[int]] = {}
        # The links to .ivy files the same walk met.
        self._file_links = _FileLinks()
        # One refresh from disk at a time: a check and a Re-index, or two
        # checks, never walk and swap the maps together.
        self._refresh_lock = threading.RLock()

    @property
    def exclude_paths(self) -> Tuple[str, ...]:
        """The workspace-relative folders this resolver's walks leave out."""
        return self._exclude_paths

    @property
    def collision_map(self) -> Dict[str, List[str]]:
        """Basename → list of all source paths sharing that basename."""
        return dict(self._collision_map)

    def to_config_dict(self) -> dict:
        """Serialize resolver configuration for cross-process transfer."""
        return {
            "workspace_root": self._workspace_root,
            "ivy_include_path": self._ivy_include_path,
            "exclude_paths": list(self._exclude_paths),
            "include_paths": list(self._include_paths),
            "staging_dir": self._staging_dir,
            "workspace_layers": [
                {
                    "id": layer.id,
                    "include_paths": layer.include_paths,
                    "priority": layer.priority,
                    "depends_on": layer.depends_on,
                }
                for layer in self._workspace_layers
            ],
        }

    @classmethod
    def from_config(cls, d: dict) -> "IncludeResolver":
        """Restore an IncludeResolver from a config dict.

        Reconstructs all staging state so that worker processes can resolve
        includes exactly as the main process did.  When a staging directory
        is present the method:

        1. Restores ``_staging_dir``.
        2. Scans for ``layer_<id>`` subdirectories and rebuilds
           ``_partition_staging``, ``_file_to_partition``,
           ``_file_to_layer``, and ``_layer_by_id`` by following the
           symlinks that ``build_layered_staging()`` placed there.
        """
        from ivy_lsp.core.workspace.detection import WorkspaceLayer

        layers = [
            WorkspaceLayer(
                id=layer["id"],
                include_paths=layer.get("include_paths", []),
                priority=layer.get("priority", 1),
                depends_on=layer.get("depends_on", []),
            )
            for layer in d.get("workspace_layers", [])
        ]
        instance = cls(
            d["workspace_root"],
            ivy_include_path=d.get("ivy_include_path"),
            exclude_paths=d.get("exclude_paths", []),
            include_paths=d.get("include_paths", []),
            workspace_layers=layers,
        )
        staging_dir = d.get("staging_dir")
        instance._staging_dir = staging_dir

        # Rebuild partition maps from existing layer_* subdirectories so that
        # worker processes can route resolves to the correct staging dir.
        if staging_dir and os.path.isdir(staging_dir) and layers:
            instance._layer_by_id = {layer.id: layer for layer in layers}
            for layer in layers:
                layer_dir = os.path.join(staging_dir, f"layer_{layer.id}")
                if not os.path.isdir(layer_dir):
                    continue
                instance._partition_staging[layer.id] = layer_dir
                # Walk symlinks to reconstruct file → partition/layer maps.
                for entry in os.scandir(layer_dir):
                    if not entry.is_symlink():
                        continue
                    target = os.path.realpath(entry.path)
                    if not os.path.isfile(target):
                        continue
                    # Only map files that actually belong to this layer
                    # (i.e. they live under one of the layer's include_paths).
                    # Dependency-injected symlinks point to files outside this
                    # layer's include_paths and are already mapped to their own
                    # layer, so we skip them here to avoid mis-routing.
                    target_rel = os.path.relpath(target, instance._workspace_root)
                    layer_paths = [
                        ip.rstrip(os.sep) for ip in (layer.include_paths or [])
                    ]
                    in_own_layer = any(
                        target_rel == ip or target_rel.startswith(ip + os.sep)
                        for ip in layer_paths
                    )
                    if in_own_layer:
                        instance._file_to_layer[target] = layer.id
                        instance._file_to_partition[target] = layer.id

            logger.debug(
                "from_config: rebuilt %d partition staging dirs, " "%d files mapped",
                len(instance._partition_staging),
                len(instance._file_to_partition),
            )

        return instance

    def resolve(self, include_name: str, from_file: str) -> Optional[str]:
        """Resolve an include name to an absolute file path.

        Thread-safe: snapshots staging state under a brief lock so that
        concurrent :meth:`set_active_workspace` calls can proceed without
        starving.  The actual resolution uses the snapshot and does not
        hold the lock.

        Resolution is delegated to a chain of four strategy methods:

        1. :meth:`_resolve_same_dir` — same directory as the including file
        2. :meth:`_resolve_via_layers` — layer-aware / partitioned staging
        3. :meth:`_resolve_via_flat_staging` — flat staging + workspace root
        4. :meth:`_resolve_via_stdlib` — standard library

        Args:
            include_name: The bare name from ``include X`` (without .ivy).
            from_file: Absolute path of the file containing the include.

        Returns:
            Absolute path to the resolved .ivy file, or None if not found.
        """
        # Snapshot mutable staging state under brief lock (microseconds).
        # This prevents starvation: the deep-indexer thread calls resolve()
        # in tight loops, but each call only holds the lock for the copy.
        with self._staging_lock:
            _staging_dir = self._staging_dir
            _partition_staging = dict(self._partition_staging)
            _file_to_partition = dict(self._file_to_partition)
            _file_to_layer = dict(self._file_to_layer)
            _collision_map = self._collision_map
            _layer_by_id = getattr(self, "_layer_by_id", {})
        # Active layers filter (set atomically by set_active_workspace,
        # no lock needed — Python set assignment is atomic).
        _active_layers = self._active_layers

        # --- Resolution uses snapshots only, no lock held ---
        fname = include_name + ".ivy"
        from_file_real = os.path.realpath(from_file)

        # Chain of resolution strategies
        result = self._resolve_same_dir(fname, from_file_real)
        if result:
            return result

        result = self._resolve_via_layers(
            fname,
            from_file,
            from_file_real,
            _partition_staging,
            _file_to_partition,
            _file_to_layer,
            _collision_map,
            _layer_by_id,
            _active_layers,
        )
        if result:
            return result

        result = self._resolve_via_flat_staging(
            fname,
            include_name,
            from_file_real,
            _staging_dir,
            _file_to_layer,
            _collision_map,
        )
        if result:
            return result

        return self._resolve_via_stdlib(fname)

    # ------------------------------------------------------------------
    # Resolution strategy sub-methods (pure refactoring of resolve())
    # ------------------------------------------------------------------

    def _resolve_same_dir(self, fname: str, from_file_real: str) -> Optional[str]:
        """Strategy 1: check same directory as the including file.

        Args:
            fname: The include filename with .ivy extension.
            from_file_real: Realpath of the file containing the include.

        Returns:
            Resolved absolute path, or None.
        """
        from_dir = os.path.dirname(from_file_real)
        candidate = os.path.join(from_dir, fname)
        if os.path.isfile(candidate):
            return os.path.realpath(candidate)
        return None

    def _resolve_via_layers(
        self,
        fname: str,
        from_file: str,
        from_file_real: str,
        _partition_staging: Dict[str, str],
        _file_to_partition: Dict[str, str],
        _file_to_layer: Dict[str, str],
        _collision_map: Dict[str, List[str]],
        _layer_by_id: Dict[str, Any],
        _active_layers: set,
    ) -> Optional[str]:
        """Strategy 2: layer-aware / partitioned staging.

        When partition staging is active, resolves via the layer that
        *from_file* belongs to, with cross-layer dependency and proximity
        fallbacks.

        Args:
            fname: The include filename with .ivy extension.
            from_file: Original (non-realpath) path of the including file.
            from_file_real: Realpath of the file containing the include.
            _partition_staging: Snapshot of partition_id -> staging dir.
            _file_to_partition: Snapshot of file -> partition_id.
            _file_to_layer: Snapshot of file -> layer_id.
            _collision_map: Snapshot of basename -> list of source paths.
            _layer_by_id: Snapshot of layer_id -> layer object.
            _active_layers: Currently active layer filter.

        Returns:
            Resolved absolute path, or None.
        """
        if not (_partition_staging and _file_to_partition):
            return None

        abs_from = from_file_real
        layer_id = _file_to_partition.get(abs_from)
        if layer_id and layer_id in _partition_staging:
            candidate = os.path.join(_partition_staging[layer_id], fname)
            if os.path.isfile(candidate):
                return os.path.realpath(candidate)
            # Layer found but file not in layer staging dir
            logger.warning(
                "Layer staging miss: '%s' not found in layer '%s' dir %s (from %s)",
                fname,
                layer_id,
                _partition_staging[layer_id],
                os.path.relpath(from_file, self._workspace_root),
            )
            # Cross-layer dependency fallback: try dependency layers
            layer_obj = _layer_by_id.get(layer_id)
            if layer_obj and layer_obj.depends_on:
                for dep_id in layer_obj.depends_on:
                    if _active_layers and dep_id not in _active_layers:
                        continue  # Skip non-active dependency layers
                    dep_staging = _partition_staging.get(dep_id)
                    if dep_staging:
                        candidate = os.path.join(dep_staging, fname)
                        if os.path.isfile(candidate):
                            return os.path.realpath(candidate)

            # No cross-layer proximity fallback. If a file isn't in own-layer
            # or depends_on, it's unresolved. This prevents cross-protocol
            # leakage (e.g., APT file resolving to standard QUIC variant).
            return None

        elif not layer_id and _file_to_layer:
            # File should be in a layer but isn't in _file_to_partition
            # Log WARNING on first occurrence per file, then DEBUG
            _rel = os.path.relpath(from_file, self._workspace_root)
            if _rel not in self._warned_routing_miss:
                self._warned_routing_miss.add(_rel)
                logger.warning(
                    "Layer routing miss: %s not in _file_to_partition (%d entries). "
                    "abs_from=%s",
                    _rel,
                    len(_file_to_partition),
                    abs_from[-80:],
                )
            else:
                logger.debug("Layer routing miss (repeat): %s", _rel)

        return None

    def _resolve_via_flat_staging(
        self,
        fname: str,
        include_name: str,
        from_file_real: str,
        _staging_dir: Optional[str],
        _file_to_layer: Dict[str, str],
        _collision_map: Dict[str, List[str]],
    ) -> Optional[str]:
        """Strategy 3: flat staging directory and workspace root fallback.

        Refuses to resolve colliding basenames via flat staging when layers
        are active. Falls through to a workspace-root lookup.

        Args:
            fname: The include filename with .ivy extension.
            include_name: The bare include name (without .ivy).
            from_file_real: Realpath of the file containing the include.
            _staging_dir: Snapshot of the flat staging directory path.
            _file_to_layer: Snapshot of file -> layer_id.
            _collision_map: Snapshot of basename -> list of source paths.

        Returns:
            Resolved absolute path, or None.
        """
        # When layers are active, resolution is strictly:
        # own-layer → depends_on → stdlib. Skip flat staging and workspace
        # root entirely to prevent cross-protocol leakage.
        if _file_to_layer:
            return None

        if self._staging_strategy is not None:
            result = self._staging_strategy.resolve(include_name, from_file_real)
            if result is not None:
                return result
        elif _staging_dir:
            candidate = os.path.join(_staging_dir, fname)
            if os.path.isfile(candidate):
                return os.path.realpath(candidate)

        # Workspace root fallback (non-layered workspaces only)
        candidate = os.path.join(self._workspace_root, fname)
        if os.path.isfile(candidate):
            return os.path.realpath(candidate)

        return None

    def _resolve_via_stdlib(self, fname: str) -> Optional[str]:
        """Strategy 4: standard library (``ivy/include/1.7/``).

        Args:
            fname: The include filename with .ivy extension.

        Returns:
            Resolved absolute path, or None.
        """
        std_dir = self._get_std_include_dir()
        if std_dir is not None:
            candidate = os.path.join(std_dir, fname)
            if os.path.isfile(candidate):
                return os.path.realpath(candidate)
        return None

    def resolve_stdlib(self, include_name: str) -> Optional[str]:
        """Resolve *include_name* against the standard library only.

        Public entry point for callers that need a real, loadable path for a
        stdlib module rather than a presence marker.  Resolution goes through
        the same directory this resolver stages from, so a name that is known
        to some other stdlib copy but absent here returns None instead of a
        path that cannot be opened.

        Args:
            include_name: The bare name from ``include X`` (without .ivy).

        Returns:
            Absolute path to the stdlib .ivy file, or None when the module is
            not present in the resolved standard library directory.
        """
        return self._resolve_via_stdlib(include_name + ".ivy")

    def stdlib_modules(self) -> frozenset:
        """Name the modules of the standard library this resolver resolves into.

        The directory is listed once and again only when it is another one, so a
        caller may ask at every edit and an empty library is said once.

        Returns:
            The module names; empty when Ivy cannot say where its library is or
            the directory holds none.
        """
        std_dir = self._get_std_include_dir()
        if std_dir is None:
            return frozenset()
        held = self._stdlib_modules
        if held is None or held[0] != std_dir:
            held = (std_dir, discover_stdlib_modules(std_dir))
            self._stdlib_modules = held
        return held[1]

    def workspace_modules(self) -> frozenset:
        """Name the modules of the workspace, as an include writes them.

        Returns:
            The names of the ``.ivy`` files; of the active layers' alone when
            an active workspace is set.
        """
        return frozenset(
            os.path.basename(path)[: -len(".ivy")]
            for path in self.find_all_ivy_files(filter_active=True)
        )

    def _prune_walk_dirs(self, dirpath: str, dirnames: List[str]) -> bool:
        """Prune *dirnames* in-place; return True if *dirpath* itself is skipped."""
        dirnames[:] = [d for d in dirnames if not resolver_skips(d)]
        if self._exclude_paths:
            rel_dir = os.path.relpath(dirpath, self._workspace_root)
            if is_excluded_path(rel_dir, self._exclude_paths):
                dirnames.clear()
                return True
        return False

    def _excluded_below_link(self, path: str, links: Links) -> Optional[str]:
        """Name the excluded path that holds *path* by its place below a link.

        Args:
            path: A folder or a file that was reached where the link leads, or by it.
            links: The workspace's links, as ``linked_protocol_folders`` lists them.

        Returns:
            The entry of ``exclude_paths``; None when it holds none of them, and when
            no protocol's link leads to a folder that holds *path*.
        """
        if not links or not self._exclude_paths:
            return None
        real = os.path.realpath(path)
        if linked_folder_of(real, self._workspace_root, links) is None:
            return None
        place = place_in_workspace(real, self._workspace_root, links)
        return next(
            (ep for ep in self._exclude_paths if is_excluded_path(place, [ep])), None
        )

    @staticmethod
    def _note_folder(
        folders: Dict[str, Optional[int]], dirpath: str, walk_start: int
    ) -> None:
        """Put *dirpath*'s modification time on *folders*, as a walk read it.

        A folder changed since *walk_start* is put down as None, never with
        its time: the walk listed it in that window and may have missed an
        entry, so the next check must find it moved.

        Args:
            folders: The walk's folder record, filled in place.
            dirpath: A folder the walk has just listed.
            walk_start: ``time.time_ns()`` read before the walk began.
        """
        try:
            mtime = os.stat(dirpath).st_mtime_ns
        except OSError:
            folders[dirpath] = None
            return
        folders[dirpath] = mtime if mtime < walk_start else None

    def _walk_ivy_files(
        self,
        root: str,
        folders: Optional[Dict[str, Optional[int]]],
        links: Optional[_FileLinks],
        unread: Optional[List[OSError]] = None,
    ) -> Iterator[str]:
        """Walk *root* and yield the path of each .ivy file, below *root* as written.

        A folder is pruned by its place in the workspace, whichever link *root*
        names the workspace by. One that a protocol's link leads to is pruned by its
        place below that link as well.

        Args:
            root: The folder to walk.
            folders: When given, each folder the walk lists is put on it with
                its modification time (see :meth:`_note_folder`).
            links: When given, each file is put on it.
            unread: When given, the error of each folder that may hold a file the
                walk cannot reach is put on it: one that cannot be listed, and one
                with .ivy files that cannot be entered. One that the walk would
                prune, or that is gone, is not.
        """
        walk_start = time.time_ns()
        start = path_in_workspace(root, self._workspace_root)
        protocols = linked_protocol_folders(self._workspace_root)

        def _place(folder: str) -> str:
            return os.path.normpath(os.path.join(start, os.path.relpath(folder, root)))

        def _not_listed(exc: OSError) -> None:
            if (
                unread is not None
                and not isinstance(exc, FileNotFoundError)
                and not is_excluded_path(_place(exc.filename), self._exclude_paths)
                and self._excluded_below_link(exc.filename, protocols) is None
            ):
                unread.append(exc)

        for dirpath, dirnames, filenames in os.walk(root, onerror=_not_listed):
            place = _place(dirpath)
            if self._prune_walk_dirs(
                os.path.join(self._workspace_root, place), dirnames
            ):
                continue
            if self._excluded_below_link(dirpath, protocols) is not None:
                dirnames.clear()
                continue
            if folders is not None:
                self._note_folder(folders, dirpath, walk_start)
            if (
                unread is not None
                and any(fn.endswith(".ivy") for fn in filenames)
                and not os.access(dirpath, os.X_OK)
            ):
                refused = errno.EACCES
                unread.append(PermissionError(refused, os.strerror(refused), dirpath))
            for fn in filenames:
                if fn.endswith(".ivy"):
                    walked = os.path.join(dirpath, fn)
                    if links is not None:
                        links.note(
                            walked,
                            os.path.normpath(os.path.join(place, fn)),
                            os.path.realpath(walked),
                        )
                    yield walked

    def _find_source_files(
        self,
        search_root: Optional[str] = None,
        folders: Optional[Dict[str, Optional[int]]] = None,
        links: Optional[_FileLinks] = None,
        unread: Optional[List[OSError]] = None,
    ) -> List[str]:
        """Walk the directory tree and return all .ivy file paths, sorted.

        When ``include_paths`` is set and no explicit *search_root* is given,
        only the specified subdirectories are walked.  Exclusions from
        ``exclude_paths`` and :func:`resolver_skips` still apply
        within each included path.

        Args:
            search_root: Directory to search. Defaults to workspace_root
                (or each include_path when set).
            folders: When given, each folder the flat walk lists is put on it
                with its modification time (see :meth:`_note_folder`). A
                layered walk records its folders itself.
            links: When given, each file the flat walk meets is put on it.
            unread: When given, the error of each folder that the flat walk could
                not read is put on it (see :meth:`_walk_ivy_files`).

        Returns:
            Sorted list of absolute paths to .ivy files: their real paths, or
            below *search_root* as it is written when one is given.
        """
        # Layer-aware discovery when v3 workspace layers are configured.
        if self._workspace_layers and search_root is None:
            layer_files = self._find_source_files_by_layer()
            all_files = []
            for files in layer_files.values():
                all_files.extend(files)
            return sorted(set(all_files))

        # Determine which root(s) to walk.
        if search_root:
            roots = [search_root]
        elif self._include_paths:
            roots = [
                os.path.join(self._workspace_root, ip) for ip in self._include_paths
            ]
        else:
            roots = [self._workspace_root]

        result: List[str] = []
        for root in roots:
            if not os.path.isdir(root):
                logger.warning("Include path does not exist: %s", root)
                continue
            result.extend(self._walk_ivy_files(root, folders, links, unread))
        if not result and self._include_paths:
            logger.error(
                "No .ivy files found: all include paths non-existent. "
                "Paths: %s, workspace: %s",
                [os.path.join(self._workspace_root, ip) for ip in self._include_paths],
                self._workspace_root,
            )
        if search_root:
            return sorted(result)
        return sorted(set(map(os.path.realpath, result)))

    def find_all_ivy_files(
        self,
        root: Optional[str] = None,
        filter_active: bool = False,
        unread: Optional[List[OSError]] = None,
    ) -> List[str]:
        """Return all .ivy file paths in the workspace, sorted.

        When a staging directory is active and *root* is ``None``, returns
        the original (dereferenced) source paths from the staging map
        instead of re-walking the filesystem.

        Args:
            root: Directory to search. Defaults to workspace_root.
            filter_active: When True, return only files belonging to
                currently active layers. Snapshot ``_active_layers``
                at call time to avoid TOCTOU races.
            unread: When given with a *root*, the error of each folder of it that
                may hold a file and could not be read is put on it. A folder that
                every search leaves out is not.

        Returns:
            Sorted list of absolute paths to .ivy files.
        """
        if self._file_to_layer and root is None:
            if filter_active and self._active_layers:
                active = set(self._active_layers)  # snapshot
                return sorted(
                    path
                    for path, layer in self._file_to_layer.items()
                    if layer in active
                )
            return sorted(self._file_to_layer.keys())
        if self._staging_dir and root is None:
            return sorted(self._staged_files.values())
        return self._find_source_files(root, unread=unread)

    def create_staging_directory(self) -> str:
        """Create a flat temp directory with one symlink per .ivy file.

        Delegates to FlatStagingStrategy for the actual staging work.
        Collision classification logging stays here because it needs
        ``_file_to_layer`` context that the strategy doesn't have.

        Returns:
            Absolute path to the staging directory.
        """
        from ivy_lsp.core.staging.flat import FlatStagingStrategy

        self._staging_strategy = FlatStagingStrategy()
        folders: Dict[str, Optional[int]] = {}
        links = _FileLinks()
        source_files = self._find_source_files(folders=folders, links=links)
        self._folder_mtimes = {**self._folder_mtimes, **folders}
        if not self._workspace_layers:
            self._file_links = links
        result = self._staging_strategy.prepare(source_files, self._workspace_root)
        self._staging_dir = result.staging_dir
        self._staged_files = dict(result.staged_files)
        self._collision_map = dict(result.collision_map)

        # Collision classification logging (needs _file_to_layer context)
        for basename, paths in result.collision_map.items():
            if self._file_to_layer:
                layers_involved = {
                    self._file_to_layer.get(os.path.realpath(p), "unknown")
                    for p in paths
                }
                if len(layers_involved) <= 1:
                    logger.warning(
                        "Intra-layer collision: %s has %d variants in layer '%s': %s",
                        basename,
                        len(paths),
                        next(iter(layers_involved)),
                        [os.path.relpath(p, self._workspace_root) for p in paths],
                    )
                else:
                    logger.debug(
                        "Cross-layer collision (expected): %s spans layers %s",
                        basename,
                        sorted(layers_involved),
                    )
            else:
                logger.warning(
                    "Basename collision: %s has %d variants: %s",
                    basename,
                    len(paths),
                    [os.path.relpath(p, self._workspace_root) for p in paths],
                )

        # Per-file collision logging (preserves existing test expectations)
        for basename, paths in result.collision_map.items():
            winner = self._staged_files.get(basename)
            skipped = [p for p in paths if p != winner]
            for skip_path in skipped:
                if self._file_to_layer:
                    logger.debug(
                        "Staging collision (layer-handled): %s (keeping "
                        "%s, skipping %s)",
                        basename,
                        (
                            os.path.relpath(winner, self._workspace_root)
                            if winner
                            else "?"
                        ),
                        os.path.relpath(skip_path, self._workspace_root),
                    )
                else:
                    logger.warning(
                        "Staging collision (ambiguous): %s (keeping %s, skipping %s) "
                        "— include resolution for this basename may be wrong",
                        basename,
                        (
                            os.path.relpath(winner, self._workspace_root)
                            if winner
                            else "?"
                        ),
                        os.path.relpath(skip_path, self._workspace_root),
                    )

        logger.info(
            "Staged %d files (%d collisions, %d unique basenames affected)",
            len(self._staged_files),
            sum(len(v) for v in result.collision_map.values()),
            len(result.collision_map),
        )
        assert self._staging_dir is not None

        # A file that is a link is included by the link's name too. A file's own
        # name takes priority.
        for name, target in self._file_links.names().items():
            link_path = os.path.join(self._staging_dir, name)
            if not os.path.lexists(link_path):
                try:
                    os.symlink(target, link_path)
                except OSError as exc:
                    logger.warning("Failed to link %s to %s: %s", name, target, exc)

        # Symlink stdlib files so ivy_check finds them in the staging CWD.
        # Project files take priority (skip if symlink already exists).
        std_dir = self._get_std_include_dir()
        if std_dir and os.path.isdir(std_dir):
            stdlib_count = 0
            for fn in os.listdir(std_dir):
                if fn.endswith(".ivy"):
                    link_path = os.path.join(self._staging_dir, fn)
                    if not os.path.exists(link_path):
                        try:
                            os.symlink(os.path.join(std_dir, fn), link_path)
                            stdlib_count += 1
                        except OSError as exc:
                            logger.debug("Could not symlink stdlib %s: %s", fn, exc)
            logger.info("Staged %d stdlib files from %s", stdlib_count, std_dir)

        return self._staging_dir

    def cleanup_staging(self) -> None:
        """Remove the staging directory and clear the staged file map."""
        if self._staging_strategy:
            self._staging_strategy.cleanup()
            self._staging_strategy = None
        elif self._staging_dir and os.path.isdir(self._staging_dir):

            def _on_error(func, path, exc_info):
                logger.warning("Staging cleanup error: %s on %s", func.__name__, path)

            shutil.rmtree(self._staging_dir, onerror=_on_error)
        self._staging_dir = None
        self._staged_files.clear()

    def get_staged_path(self, filepath: str) -> Optional[str]:
        """Return the staging symlink path for a file, or None.

        Looks up *filepath*'s basename in the staging directory.  Only
        returns a path when *filepath* is the file that was actually
        staged under that basename (not a collision victim with the
        same name).  Returns None when staging is inactive, the basename
        was not staged, the file is a collision victim, or the symlink
        no longer exists on disk.
        """
        if not self._staging_dir:
            return None
        basename = os.path.basename(filepath)
        original = self._staged_files.get(basename)
        if original is None:
            return None
        if os.path.realpath(filepath) != os.path.realpath(original):
            return None
        staged = os.path.join(self._staging_dir, basename)
        if os.path.isfile(staged):
            return staged
        logger.warning(
            "Staged symlink missing for %s (expected at %s)",
            filepath,
            staged,
        )
        return None

    # ------------------------------------------------------------------
    # Partition-aware staging (Phase 0.2)
    # ------------------------------------------------------------------

    def build_partitioned_staging(
        self, test_scopes: Dict[str, "frozenset[str]"]
    ) -> None:
        """Build per-partition staging directories from test scope closures.

        Groups test scopes into partitions where no two scopes in the same
        partition have conflicting basenames.  Each partition gets its own
        staging subdirectory with correct symlinks.

        Files not in any collision are placed in a shared "default" partition.

        Args:
            test_scopes: Mapping of test_file → include_closure (frozenset of
                absolute file paths).
        """
        # Layer staging takes precedence — do not overwrite layer partitions
        # with scope-based partitions (the two systems are incompatible).
        if self._workspace_layers and self._partition_staging:
            logger.info(
                "Skipping scope-based partitioned staging: layer staging active "
                "(%d layers, %d files)",
                len(self._partition_staging),
                len(self._file_to_partition),
            )
            return

        if not self._collision_map:
            # No collisions — every file can use the default staging.
            logger.info("No basename collisions — partitioned staging not needed")
            return

        if not self._staging_dir:
            logger.warning("Cannot build partitioned staging: no staging dir active")
            return

        # For each colliding basename, determine which test scopes contain
        # each variant.
        # collision_basename → {variant_path → set of test_file keys}
        basename_variant_scopes: Dict[str, Dict[str, List[str]]] = {}
        for basename, variant_paths in self._collision_map.items():
            variant_map: Dict[str, List[str]] = {}
            for variant_path in variant_paths:
                tests_using = []
                for test_file, closure in test_scopes.items():
                    if variant_path in closure:
                        tests_using.append(test_file)
                variant_map[variant_path] = tests_using
            basename_variant_scopes[basename] = variant_map

        # Assign test scopes to partitions via conflict graph coloring.
        # Two test scopes conflict if they need different files for the same
        # basename.  We use a greedy graph-coloring approach.
        #
        # test_file → partition_id (string)
        test_to_partition: Dict[str, str] = {}
        # Build conflict edges: test_a conflicts with test_b if they need
        # different variants of the same basename.
        conflict_graph: Dict[str, set] = {}
        for _basename, variant_map in basename_variant_scopes.items():
            # Group tests by which variant they use
            variant_groups = list(variant_map.values())
            for i in range(len(variant_groups)):
                for j in range(i + 1, len(variant_groups)):
                    for t_a in variant_groups[i]:
                        for t_b in variant_groups[j]:
                            conflict_graph.setdefault(t_a, set()).add(t_b)
                            conflict_graph.setdefault(t_b, set()).add(t_a)

        # Greedy coloring
        all_tests = sorted(test_scopes.keys())
        colors: Dict[str, int] = {}
        for test_file in all_tests:
            neighbor_colors = {
                colors[n] for n in conflict_graph.get(test_file, set()) if n in colors
            }
            color = 0
            while color in neighbor_colors:
                color += 1
            colors[test_file] = color

        # Assign partition IDs
        for test_file, color in colors.items():
            test_to_partition[test_file] = f"partition_{color}"

        # Tests not in any conflict get the default partition
        for test_file in all_tests:
            if test_file not in test_to_partition:
                test_to_partition[test_file] = "partition_0"

        # Build file → partition mapping
        self._file_to_partition.clear()
        for test_file, closure in test_scopes.items():
            partition_id = test_to_partition.get(test_file, "partition_0")
            for f in closure:
                # If a file belongs to multiple partitions, pick the first
                # (it's a shared module — any partition's staging works for
                # non-colliding basenames).
                if f not in self._file_to_partition:
                    self._file_to_partition[f] = partition_id

        # Create per-partition staging subdirectories
        unique_partitions = sorted(set(test_to_partition.values()))
        self._partition_staging.clear()
        for partition_id in unique_partitions:
            part_dir = os.path.join(self._staging_dir, partition_id)
            os.makedirs(part_dir, exist_ok=True)
            self._partition_staging[partition_id] = part_dir

        # Populate per-partition staging with correct symlinks
        for partition_id in unique_partitions:
            part_dir = self._partition_staging[partition_id]
            # Clean stale symlinks before repopulating
            for entry in os.scandir(part_dir):
                if entry.is_symlink():
                    os.unlink(entry.path)
            # Gather all files in scopes belonging to this partition
            partition_files: set = set()
            for test_file, pid in test_to_partition.items():
                if pid == partition_id:
                    partition_files |= test_scopes.get(test_file, frozenset())

            # Create symlinks for this partition's files
            staged_in_partition: Dict[str, str] = {}
            for filepath in sorted(partition_files):
                basename = os.path.basename(filepath)
                link_path = os.path.join(part_dir, basename)
                if basename in staged_in_partition:
                    continue  # Already staged in this partition
                if os.path.lexists(link_path):
                    os.unlink(link_path)
                try:
                    os.symlink(filepath, link_path)
                    staged_in_partition[basename] = filepath
                except OSError as exc:
                    logger.warning(
                        "Partition %s: symlink failed for %s: %s",
                        partition_id,
                        filepath,
                        exc,
                    )

        logger.info(
            "Built %d partition staging dirs (%d colliding basenames, %d test scopes)",
            len(unique_partitions),
            len(self._collision_map),
            len(test_scopes),
        )

    def get_partition_for_file(self, filepath: str) -> Optional[str]:
        """Return the partition ID for a file, or None if unpartitioned."""
        return self._file_to_partition.get(os.path.realpath(filepath))

    # ------------------------------------------------------------------
    # Layer-aware staging (v3 workspace layers)
    # ------------------------------------------------------------------

    def _find_source_files_by_layer(
        self, layers: Optional[List] = None
    ) -> Dict[str, List[str]]:
        """Walk each layer's include paths on their own; return the files by layer.

        Args:
            layers: Optional list of layers to scan.  When *None*, uses
                ``self._workspace_layers``.

        Returns:
            Mapping of layer_id -> list of absolute .ivy file paths.
        """
        _layers = layers if layers is not None else self._workspace_layers
        folders: Dict[str, Optional[int]] = {}
        links = _FileLinks()
        layer_files, file_to_layer = self._walk_layers(_layers, folders, links)
        self._file_links = links
        self._file_to_layer.update(file_to_layer)
        self._folder_mtimes = {**self._folder_mtimes, **folders}
        return layer_files

    def _walk_layers(
        self,
        layers: List,
        folders: Optional[Dict[str, Optional[int]]] = None,
        links: Optional[_FileLinks] = None,
    ) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
        """Walk each layer's include paths as they read on disk now.

        Args:
            layers: The layers to scan.
            folders: When given, each folder the walk lists is put on it with
                its modification time (see :meth:`_note_folder`).
            links: When given, each file the walk meets is put on it.

        Returns:
            ``(layer_files, file_to_layer)``: layer_id -> its sorted absolute
            .ivy paths, and each path -> the last layer that walked it. Nothing
            on the resolver is changed.
        """
        layer_files: Dict[str, List[str]] = {}
        file_to_layer: Dict[str, str] = {}
        for layer in layers:
            roots = [
                os.path.join(self._workspace_root, ip) for ip in layer.include_paths
            ]
            files: List[str] = []
            for root in roots:
                if not os.path.isdir(root):
                    logger.warning(
                        "Layer '%s' include path does not exist: %s",
                        layer.id,
                        root,
                    )
                    continue
                for walked in self._walk_ivy_files(root, folders, links):
                    filepath = os.path.realpath(walked)
                    files.append(filepath)
                    file_to_layer[filepath] = layer.id
            layer_files[layer.id] = sorted(files)
        return layer_files, file_to_layer

    def _validate_layer_deps(self) -> bool:
        """Check workspace layer dependencies for cycles using DFS.

        Returns:
            True if no cycles detected, False otherwise.
        """
        layer_ids = {layer.id for layer in self._workspace_layers}
        # WHITE=0, GRAY=1, BLACK=2
        color: Dict[str, int] = {lid: 0 for lid in layer_ids}
        dep_map: Dict[str, List[str]] = {
            layer.id: layer.depends_on for layer in self._workspace_layers
        }

        def _dfs(node: str, path: List[str]) -> bool:
            color[node] = 1  # GRAY — visiting
            for dep in dep_map.get(node, []):
                if dep not in layer_ids:
                    logger.warning(
                        "Layer '%s' depends_on unknown layer '%s' — skipping",
                        node,
                        dep,
                    )
                    continue
                if color[dep] == 1:  # Back edge → cycle
                    cycle = path[path.index(dep) :] + [dep]
                    logger.error(
                        "Cycle detected in layer dependencies: %s",
                        " -> ".join(cycle),
                    )
                    return False
                if color[dep] == 0:
                    if not _dfs(dep, path + [dep]):
                        return False
            color[node] = 2  # BLACK — done
            return True

        for lid in layer_ids:
            if color[lid] == 0:
                if not _dfs(lid, [lid]):
                    return False
        return True

    def build_layered_staging(self, layers: Optional[List] = None) -> None:
        """Build per-layer staging directories when workspace layers are configured.

        Each layer gets its own staging subdirectory. Collisions within a layer
        use first-wins semantics. Collisions across layers are expected (e.g.,
        APT and standard both have types.ivy) and don't conflict because they're
        in separate staging dirs.

        When a layer declares ``depends_on``, files from the whole ``depends_on``
        closure (dependencies of dependencies included) are injected as symlinks
        into the dependent layer's staging directory.  The closure is walked
        breadth-first in declared order, so precedence is own file > direct
        dependency > transitive dependency, and the first layer to provide a
        basename wins.

        Args:
            layers: Optional list of layers to build staging for.  When *None*,
                uses ``self._workspace_layers``.
        """
        _layers = layers if layers is not None else self._workspace_layers
        if not _layers:
            logger.info("No workspace layers -- layered staging not needed")
            return

        if not self._staging_dir:
            logger.warning("Cannot build layered staging: no staging dir active")
            return

        # Validate dependency graph before proceeding
        has_deps = any(layer.depends_on for layer in _layers)
        deps_valid = True
        if has_deps:
            deps_valid = self._validate_layer_deps()
            if not deps_valid:
                logger.error(
                    "Layer dependency cycle detected — "
                    "dependency injection will be skipped"
                )

        layer_files = self._find_source_files_by_layer(layers=_layers)
        self._layer_by_id = {layer.id: layer for layer in _layers}
        self._partition_staging.update(
            self._relink_layers(
                _layers,
                layer_files,
                has_deps and deps_valid,
                self._get_std_include_dir(),
                self._file_links,
            )
        )

        # Map files to their layer: resolve() routes through it
        # (_resolve_via_layers), and get_partition_for_file reads it.
        for filepath, layer_id in self._file_to_layer.items():
            self._file_to_partition[filepath] = layer_id

        logger.info(
            "Layered staging active: %d layers, %d files mapped to partitions",
            len(self._partition_staging),
            len(self._file_to_partition),
        )

    @staticmethod
    def _stdlib_links(std_dir: Optional[str]) -> Dict[str, str]:
        """Return each standard-library ``.ivy`` file name in *std_dir* -> its path."""
        if not std_dir or not os.path.isdir(std_dir):
            return {}
        return {
            fn: os.path.join(std_dir, fn)
            for fn in os.listdir(std_dir)
            if fn.endswith(".ivy")
        }

    def _relink_layers(
        self,
        layers: List,
        layer_files: Dict[str, List[str]],
        inject: bool,
        std_dir: Optional[str],
        links: _FileLinks,
    ) -> Dict[str, str]:
        """Link each layer's staging directory, ``<root>/layer_<id>``, in place.

        A layer's directory holds its own files (the first sorted path wins a
        basename), each also by the name of a link to it in the layer's folders;
        then, when *inject* is set, the files of its ``depends_on`` closure, walked
        breadth-first in declared order, under the basenames still free; then the
        standard library under the names left. A directory that already exists is
        re-linked one name at a time (see ``relink_in_place``), so a compile reading
        it never finds a kept name missing.

        Args:
            layers: The layers to stage.
            layer_files: layer_id -> its files, as walked.
            inject: Whether to inject the ``depends_on`` closures.
            std_dir: The standard-library directory, or None.
            links: The files that are links, as the same walk met them.

        Returns:
            layer_id -> its staging directory.
        """
        from ivy_lsp.core.staging.flat import relink_in_place

        assert self._staging_dir is not None
        layer_by_id = {layer.id: layer for layer in layers}
        named_files = {
            layer_id: [
                *((os.path.basename(path), path) for path in files),
                *links.names(
                    path_in_workspace(
                        os.path.join(self._workspace_root, folder), self._workspace_root
                    )
                    for folder in layer_by_id[layer_id].include_paths
                ).items(),
            ]
            for layer_id, files in layer_files.items()
        }
        stdlib_links = self._stdlib_links(std_dir)
        stdlib_staged = 0
        directories: Dict[str, str] = {}
        for layer in layers:
            layer_dir = os.path.join(self._staging_dir, f"layer_{layer.id}")
            os.makedirs(layer_dir, exist_ok=True)
            directories[layer.id] = layer_dir

            own: Dict[str, str] = {}
            for basename, filepath in named_files.get(layer.id, []):
                own.setdefault(basename, filepath)
            wanted = dict(own)

            # Own files take precedence, then the earlier dependency.
            injected: Dict[str, str] = {}
            visit_order: List[str] = []
            if inject and layer.depends_on:
                visited = {layer.id}
                pending = deque(layer.depends_on)
                while pending:
                    dep_id = pending.popleft()
                    if dep_id in visited:
                        continue
                    if dep_id not in layer_by_id:
                        continue  # Already warned in _validate_layer_deps
                    visited.add(dep_id)
                    visit_order.append(dep_id)
                    pending.extend(layer_by_id[dep_id].depends_on)
                    for basename, filepath in named_files.get(dep_id, []):
                        if basename not in wanted:
                            wanted[basename] = filepath
                            injected[basename] = filepath

            # Stdlib modules are shared by every layer; a layer's own name wins.
            stdlib = {
                name: path for name, path in stdlib_links.items() if name not in wanted
            }
            wanted.update(stdlib)

            linked = relink_in_place(layer_dir, wanted)
            logger.info(
                "Layer '%s' staging: %d own files in %s",
                layer.id,
                len(own.keys() & linked),
                layer_dir,
            )
            injected_count = len(injected.keys() & linked)
            if injected_count:
                transitive = [d for d in visit_order if d not in layer.depends_on]
                log_fmt = "Layer '%s' dependency injection: %d files from %s"
                log_args: List[Any] = [layer.id, injected_count, layer.depends_on]
                if transitive:
                    log_fmt += " (transitive: %s)"
                    log_args.append(transitive)
                logger.info(log_fmt, *log_args)
            stdlib_staged += len(stdlib.keys() & linked)

        if stdlib_staged:
            logger.info(
                "Stdlib staging: %d symlinks across %d layers (from %s)",
                stdlib_staged,
                len(layers),
                std_dir,
            )
        return directories

    def refresh_from_disk(self) -> DiskRefresh:
        """Read the workspace's files from disk again and re-link staging in place.

        The workspace is walked again, by layer when layers are configured, so
        files added since the last walk are found and files removed are
        dropped. The flat staging root and every layer directory keep their
        paths and are re-linked one name at a time (see ``relink_in_place``):
        a compile running in them meanwhile never finds a kept name missing,
        and names gone from disk are removed last. The file maps that
        :meth:`resolve` and the staging lookup read are then swapped in whole,
        under the staging lock, with the record of the folders the walk read
        (:meth:`folders_moved` compares the disk against it). Scope partitions
        are left to the next index. One refresh runs at a time.

        Returns:
            The files added and removed, as :meth:`find_all_ivy_files`
            reports them before and after.
        """
        with self._refresh_lock:
            folders: Dict[str, Optional[int]] = {}
            links = _FileLinks()
            before = set(self.find_all_ivy_files())
            std_dir = self._get_std_include_dir()
            if self._workspace_layers:
                layer_files, file_to_layer = self._walk_layers(
                    self._workspace_layers, folders, links
                )
                source_files = sorted(file_to_layer)
            else:
                layer_files, file_to_layer = {}, {}
                source_files = self._find_source_files(folders=folders, links=links)

            staged = None
            if self._staging_strategy is not None and self._staging_dir:
                staged = self._staging_strategy.relink(
                    source_files, {**self._stdlib_links(std_dir), **links.names()}
                )
            directories: Dict[str, str] = {}
            if self._workspace_layers and self._staging_dir and self._partition_staging:
                deps_valid = True
                if any(layer.depends_on for layer in self._workspace_layers):
                    deps_valid = self._validate_layer_deps()
                directories = self._relink_layers(
                    self._workspace_layers, layer_files, deps_valid, std_dir, links
                )

            with self._staging_lock:
                self._folder_mtimes = folders
                self._file_links = links
                if staged is not None:
                    self._staged_files = dict(staged.staged_files)
                    self._collision_map = dict(staged.collision_map)
                if self._workspace_layers:
                    self._file_to_layer = file_to_layer
                if directories:
                    self._partition_staging = directories
                    self._file_to_partition = dict(file_to_layer)
                    self._layer_by_id = {
                        layer.id: layer for layer in self._workspace_layers
                    }

            after = set(self.find_all_ivy_files())
            logger.info(
                "Workspace files read again from disk: %d added, %d removed",
                len(after - before),
                len(before - after),
            )
            return DiskRefresh(
                added=frozenset(after - before), removed=frozenset(before - after)
            )

    def folders_moved(self) -> bool:
        """Say whether a folder the last walk read has changed on disk since.

        Adding, removing or renaming a file changes its folder's modification
        time, so this is the one look a caller needs before trusting
        :meth:`find_all_ivy_files`: a stat of each folder, no walk. A folder
        that is gone, or that the walk put down as changed while it ran, has
        moved. Before any walk is recorded nothing has moved: a resolver with
        no layers and no staging walks the disk at every listing.

        Returns:
            True when at least one recorded folder no longer reads as it did.
        """
        for path, recorded in self._folder_mtimes.items():
            if recorded is None:
                return True
            try:
                if os.stat(path).st_mtime_ns != recorded:
                    return True
            except OSError:
                return True
        return False

    def refresh_if_moved(self) -> Optional[DiskRefresh]:
        """Read the workspace's files again from disk if a folder has moved.

        The look is taken again under the refresh lock, so of two callers that
        both saw a folder move, the second finds the first's refresh and walks
        nothing. Never called from :meth:`resolve`: it may walk the workspace.

        Returns:
            The refresh's added and removed files, or None when no folder had
            moved.
        """
        with self._refresh_lock:
            if not self.folders_moved():
                return None
            return self.refresh_from_disk()

    # The maps below are the resolver's own, not copies, as they are read once per
    # row of an answer. A refresh puts new ones in their place and changes none, so a
    # caller that needs two maps of one moment reads them under ``staging_lock``.

    @property
    def file_to_layer(self) -> Mapping[str, str]:
        """Each file's workspace layer, by the file's real path; not to be changed."""
        return self._file_to_layer

    @property
    def places_of_links(self) -> Mapping[str, str]:
        """The place of each file that the last walk met as a link only.

        By the file's real path: the link's path from the workspace root.
        """
        return self._file_links.places()

    @property
    def layer_by_id(self) -> Mapping[str, Any]:
        """Each workspace layer by its id; not to be changed."""
        return self._layer_by_id

    @property
    def partition_staging(self) -> Mapping[str, str]:
        """Each partition's staging directory by its id; not to be changed."""
        return self._partition_staging

    @property
    def staged_files(self) -> Mapping[str, str]:
        """Each staged file's source by its base name; not to be changed."""
        return self._staged_files

    @property
    def last_walk(self) -> Mapping[str, Optional[int]]:
        """The folders that the last walk of the files read, each with its time then.

        Every walk after a folder has moved puts a new object here, with a staging
        folder or without one, so the same object at two moments says that no look
        found a change in between. Not to be changed.
        """
        return self._folder_mtimes

    @property
    def active_layers(self) -> AbstractSet[str]:
        """The ids of the layers that answers are kept to; empty for every layer."""
        return self._active_layers

    @property
    def staging_dir(self) -> Optional[str]:
        """The staging directory, or None while there is none."""
        return self._staging_dir

    @property
    def staging_lock(self) -> threading.Lock:
        """The lock under which a refresh puts new staging maps in place."""
        return self._staging_lock

    @property
    def has_layers(self) -> bool:
        """Whether the workspace's files are walked layer by layer."""
        return bool(self._workspace_layers)

    def excluded_by(self, path: str) -> Optional[str]:
        """Name the excluded folder that keeps *path* out of every walk.

        A path beneath one of the walk's roots (each layer's include paths, or
        the workspace's include paths or its root) is left out when a folder
        between that root and the path is pruned, by name or as one of
        ``exclude_paths``, as :meth:`_prune_walk_dirs` decides, or by its place
        below a protocol's link.

        Args:
            path: An absolute path.

        Returns:
            The pruning folder, relative to the workspace root, or None when
            no walk root holds *path* or none of its folders is pruned.
        """
        if self._workspace_layers:
            rels = [
                ip for layer in self._workspace_layers for ip in layer.include_paths
            ]
        else:
            rels = self._include_paths or [""]
        pruned = excluded_folder(path, self._workspace_root, rels, self._exclude_paths)
        if pruned is not None:
            return pruned
        roots = [os.path.realpath(os.path.join(self._workspace_root, r)) for r in rels]
        if not is_excluded_path(os.path.realpath(path), roots):
            return None
        links = linked_protocol_folders(self._workspace_root)
        return self._excluded_below_link(path, links)

    def set_active_workspace(self, active_layers: set) -> None:
        """Set which workspace layers are visible to :meth:`resolve`.

        This is a **filter-only** operation — no staging rebuild.  The
        staging directories (built once at startup for ALL layers) remain
        unchanged.  :meth:`resolve` skips layers not in *active_layers*
        at query time, which is O(1) per layer check.

        Passing an empty set restores all layers (clears the restriction).

        Args:
            active_layers: Set of layer IDs to activate.  Empty set means
                "all layers" (no restriction).
        """
        prev = self._active_layers
        if active_layers == prev:
            logger.debug(
                "Active layers unchanged (%s), skipping", sorted(prev) or "all"
            )
            return

        # Atomic set swap — Python set assignment is thread-safe.
        # resolve() reads _active_layers WITHOUT holding _staging_lock,
        # so this update is immediately visible to concurrent calls.
        self._active_layers = set(active_layers)

        if active_layers:
            layer_names = sorted(active_layers)
        else:
            layer_names = ["all"]
        logger.info(
            "Active workspace set: %s (was: %s)", layer_names, sorted(prev) or "all"
        )

    def staging_health(self) -> Dict[str, Any]:
        """Return a summary of staging directory health.

        Returns:
            Dict with keys: total_staged, collisions, intra_layer_collisions,
            cross_layer_collisions, collision_basenames, symlink_failures,
            layers_active, layer_count, files_mapped_to_layers.
        """
        # Classify collisions as intra-layer vs cross-layer
        intra = 0
        cross = 0
        for _basename, paths in self._collision_map.items():
            if self._file_to_layer:
                layers_involved = set()
                for p in paths:
                    layer = self._file_to_layer.get(p) or self._file_to_layer.get(
                        os.path.realpath(p)
                    )
                    # Use per-path sentinel so unmapped files don't falsely
                    # match each other as "same layer".
                    layers_involved.add(layer if layer else f"_unmapped:{p}")
                if len(layers_involved) <= 1:
                    intra += 1
                else:
                    cross += 1
            else:
                intra += 1  # No layers → all collisions are "intra"

        result: Dict[str, Any] = {
            "total_staged": len(self._staged_files),
            "collisions": len(self._collision_map),
            "intra_layer_collisions": intra,
            "cross_layer_collisions": cross,
            "collision_basenames": sorted(self._collision_map.keys())[:20],
            "layers_active": bool(self._partition_staging),
            "layer_count": len(self._partition_staging),
            "files_mapped_to_layers": len(self._file_to_partition),
        }
        # Check for broken symlinks in staging dir
        symlink_failures = 0
        if self._staging_dir and os.path.isdir(self._staging_dir):
            for entry in os.scandir(self._staging_dir):
                if entry.is_symlink() and not os.path.exists(entry.path):
                    symlink_failures += 1
        result["symlink_failures"] = symlink_failures
        return result

    def std_include_dir(self) -> Optional[str]:
        """Return the standard library directory this resolver resolves into.

        Returns:
            The directory :meth:`resolve_stdlib` reads, or None when Ivy
            cannot say.
        """
        return self._get_std_include_dir()

    def _get_std_include_dir(self) -> Optional[str]:
        """Locate the Ivy standard library include directory.

        Returns:
            The explicit ``ivy_include_path`` override (constructor argument,
            or the ``.ivyworkspace`` marker's ``standard_library``) when set;
            otherwise Ivy's own answer from
            :func:`ivy_lsp.core.environment.ivy_stdlib_dir`; None when Ivy
            cannot say (that helper logs the reason).
        """
        if self._ivy_include_path is not None:
            return self._ivy_include_path
        return ivy_stdlib_dir()
