"""Unified workspace context for offline index consumption.

Loads pre-built ``.ivy-index/`` directories (one per protocol) into a
single ``WorkspaceContext`` that downstream consumers (LSP server, MCP
tools, CLI) can query without repeating detection or parsing logic.

The loading sequence is:

1. Detect the Ivy workspace via :func:`workspace_detection.detect_ivy_workspace`.
2. Walk every protocol's directory in ``protocol-testing/``: one with no ``.ivy``
   source is excluded (``empty``); the rest need a ``.ivy-index/manifest.json``.
3. For each protocol, load JSON artifacts and optional pickle files into a
   :class:`ProtocolIndex`.
4. Compute staleness by comparing manifest mtimes against actual file mtimes, and
   the excluded folders of the build against the workspace's.

Error recovery is strict: corrupt JSON skips that artifact (with a warning),
corrupt pickles yield ``None``, a missing manifest skips the entire protocol.
The loader never fails hard -- it always degrades to an empty index.
"""

from __future__ import annotations

import contextlib
import copyreg
import gzip
import importlib
import json
import os
import pickle
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import EnumMeta
from typing import Any, Dict, Iterator, List, Literal, Optional, Set, Tuple

from ivy_lsp.core.analysis.test_scope import ExportImportInfo
from ivy_lsp.core.parsing.symbols import IncludeGraph, IvySymbol, SymbolTable
from ivy_lsp.core.workspace.active_workspace import (
    ActiveWorkspace,
    restore_session_selection,
)
from ivy_lsp.core.workspace.detection import (
    WorkspaceConfig,
    detect_ivy_workspace,
    faulty_markers,
    one_name_per_folder,
    workspace_exclude_paths,
)
from ivy_lsp.core.workspace.unsaved_overlay import UnsavedOverlay
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.closed_path import cannot_be_read
from ivy_lsp.infra.utils.folder_exclusion import (
    excluded_folder,
    is_excluded_path,
    may_name_a_protocol,
    path_in_workspace,
    paths_in_one_form,
    searched_folders,
)
from ivy_lsp.infra.utils.hashing import content_unchanged
from ivy_lsp.infra.utils.protocol_store import in_its_protocol, way_out
from ivy_lsp.infra.utils.serialization import StalePickleFormat

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class FileChange:
    """A single file's change record from staleness detection."""

    rel_path: str
    reason: Literal["modified", "removed"]
    cached_sha256: Optional[str]


@dataclass
class StalenessInfo:
    """Staleness assessment for a single protocol index."""

    status: Literal["fresh", "stale_minor", "stale_major", "empty"]
    changed_files: int
    total_files: int
    file_changes: List[FileChange] = field(default_factory=list)
    #: Why an index is out of date whatever its files say
    #: (:func:`excluded_folders_changed`), or what hides them
    #: (:func:`closed_folders`); else None.
    reason: Optional[str] = None


@dataclass
class ProtocolIndex:
    """All indexed artifacts for a single protocol."""

    protocol: str
    index_dir: str
    manifest: dict
    symbols: Dict[str, List[dict]] = field(default_factory=dict)
    includes: IncludeGraph = field(default_factory=IncludeGraph)
    exports: Dict[str, ExportImportInfo] = field(default_factory=dict)
    #: As stored, its paths relative to the protocol directory; a reader merges
    #: the copy ``SemanticModel.placed_in`` gives.
    semantic_model: Optional[Any] = None
    requirement_graph: Optional[Any] = None
    #: Library declarations by library path (protocol-relative); navigation
    #: alone reads them, through :attr:`library_table`.
    library: Dict[str, List[dict]] = field(default_factory=dict)
    library_table: SymbolTable = field(default_factory=SymbolTable)
    staleness: StalenessInfo = field(
        default_factory=lambda: StalenessInfo(
            status="stale_major", changed_files=0, total_files=0
        )
    )


# ---------------------------------------------------------------------------
# WorkspaceContext
# ---------------------------------------------------------------------------


class WorkspaceContext:
    """Unified view of an Ivy workspace with pre-built index data.

    Use the :meth:`load` classmethod as the canonical entry point::

        ctx = WorkspaceContext.load("/path/to/project")
        if ctx.has_index():
            for proto in ctx.list_protocols():
                print(proto, ctx.protocol_indexes[proto].staleness.status)

    Attributes:
        workspace_root: Absolute path to the detected workspace root.
        project_type: One of ``"panther"``, ``"standalone"``, or ``"fallback"``.
        workspace_config: The full :class:`WorkspaceConfig` from detection.
        protocol_indexes: Mapping of protocol name to :class:`ProtocolIndex`.
        index_refusals: Mapping of protocol name to the reason
            :meth:`load_indexes` refused the stored index on disk for it, or failed
            to load it.
    """

    def __init__(
        self,
        workspace_root: str,
        project_type: str,
        workspace_config: WorkspaceConfig,
        protocol_indexes: Optional[Dict[str, ProtocolIndex]] = None,
    ) -> None:
        """Initialize workspace context with root, type, and config."""
        self.workspace_root = workspace_root
        self.project_type = project_type
        self.workspace_config = workspace_config
        self.protocol_indexes: Dict[str, ProtocolIndex] = protocol_indexes or {}
        self.index_refusals: Dict[str, str] = {}
        # Set when load_indexes returns, never when it raises: until then
        # protocol_indexes may hold only the protocols loaded so far.
        self._indexes_loaded = threading.Event()
        self.unsaved_overlay = UnsavedOverlay()
        self.active_workspace: ActiveWorkspace = ActiveWorkspace.cleared()
        # False until load_active_workspace has run: until then the cleared
        # selection above is a default, not this session's selection.
        self.selection_restored = False

    # -- Factory methods ----------------------------------------------------

    @classmethod
    def detect_only(cls, start_dir: str) -> "WorkspaceContext":
        """Detect workspace config without loading offline indexes.

        Returns a WorkspaceContext with empty protocol_indexes. Call
        :meth:`load_indexes` separately to populate them (can be done
        in a background thread).

        Args:
            start_dir: Directory to start workspace detection from.

        Returns:
            A WorkspaceContext with workspace metadata but no protocol indexes.
        """
        ws_config = detect_ivy_workspace(start_dir)
        return cls(
            workspace_root=ws_config.workspace_root,
            project_type=ws_config.project_type or "fallback",
            workspace_config=ws_config,
        )

    def load_indexes(self) -> None:
        """Load offline protocol indexes from .ivy-index directories.

        Populates ``self.protocol_indexes`` in place, one protocol at a time,
        and records in ``self.index_refusals`` why each stored index on disk
        was refused, or that its load failed: the load goes on with the next
        protocol then. Safe to call from a background thread — only writes to
        those two dicts, and marks the load returned as its last step
        (:meth:`indexes_loaded`); a load that raises is never marked.
        """
        for protocol_dir in protocol_directories(self.workspace_root):
            protocol = os.path.basename(protocol_dir)
            try:
                self._load_stored_index(protocol, protocol_dir)
            except Exception as exc:
                # One protocol's fault takes no other protocol's index away.
                logger.warning(
                    "Loading the stored index of protocol %s failed; the other "
                    "protocols are loaded without it",
                    protocol,
                    exc_info=True,
                )
                self.index_refusals[protocol] = (
                    f"its load failed: {type(exc).__name__}: {exc}"
                )

        if not self.protocol_indexes:
            logger.debug(
                "No .ivy-index directories found under %s",
                self.workspace_root,
            )
        self._indexes_loaded.set()

    def _load_stored_index(self, protocol: str, protocol_dir: str) -> None:
        """Load one protocol's stored index, when it has one and it is not refused."""
        index_dir = stored_index_path(protocol_dir)

        # Asked first: the next step moves a leftover index aside.
        why = way_out(index_dir)
        if why is not None:
            logger.warning(
                "The stored index of protocol %s is not loaded: %s", protocol, why
            )
            self.index_refusals[protocol] = why
            return

        # The source-less test comes before any manifest is read: a
        # leftover manifest must not make an empty directory a protocol.
        found, scan_errors = scan_for_ivy_sources(protocol_dir)
        if not found and not scan_errors:
            _exclude_empty_directory(protocol, index_dir)
            return
        if not found:
            # The walk could not see everything, so "no sources" is not
            # established and nothing may be moved on it. Treat the
            # directory as having sources and load it as usual. Accepted
            # degradation: a truly empty directory with an unreadable
            # subdirectory warns on every load and is never quarantined.
            logger.warning(
                "Protocol directory %s could not be fully scanned (%s); "
                "treating it as having sources, not excluding it",
                protocol,
                "; ".join(str(e) for e in scan_errors),
            )

        if not os.path.isfile(os.path.join(index_dir, "manifest.json")):
            return

        idx = self._load_protocol_index(protocol, index_dir, self.index_refusals)
        if idx is not None:
            self.protocol_indexes[protocol] = idx
            logger.info(
                "Loaded index for protocol %s (%s, %d symbols files)",
                protocol,
                idx.staleness.status,
                len(idx.symbols),
            )

    @classmethod
    def load(cls, start_dir: str) -> "WorkspaceContext":
        """Detect workspace and load all protocol indexes.

        Args:
            start_dir: Directory to start workspace detection from.

        Returns:
            A fully populated WorkspaceContext (possibly with empty indexes
            if no ``.ivy-index/`` directories are found).
        """
        ctx = cls.detect_only(start_dir)
        ctx.load_indexes()
        return ctx

    @classmethod
    def detect(cls, start_dir: str) -> dict:
        """Detect workspace and return a CLI-friendly dict.

        Suitable for JSON output in shell scripts or CLI tools.

        Args:
            start_dir: Directory to start workspace detection from.

        Returns:
            A dict with workspace metadata and staleness per protocol.
        """
        ctx = cls.load(start_dir)
        staleness_map = {}
        for proto, idx in ctx.protocol_indexes.items():
            staleness_map[proto] = idx.staleness.status

        return {
            "workspace_root": ctx.workspace_root,
            "project_type": ctx.project_type,
            "detected_by": ctx.workspace_config.detected_by,
            "protocols": sorted(ctx.protocol_indexes.keys()),
            "has_index": ctx.has_index(),
            "staleness": staleness_map,
        }

    # -- Active workspace state -------------------------------------------

    def load_active_workspace(self, session_id: Optional[str]) -> None:
        """Restore the selection of the session this server belongs to.

        The session's own selection file under this workspace root, else the
        starting workspace resolved against this root's groups, by the rule
        :func:`~ivy_lsp.core.workspace.active_workspace.restore_session_selection`
        holds for every server. Once it has run, ``selection_restored`` is
        true: a sidecar's ``/health`` states the selection only from then on.

        Args:
            session_id: The session this process serves, or ``None``.
        """
        self.active_workspace = restore_session_selection(
            self.workspace_root,
            self.workspace_config.workspace_groups,
            session_id,
        )
        self.selection_restored = True

    # -- Index loading (private) -------------------------------------------

    @classmethod
    def _load_protocol_index(
        cls, protocol: str, index_dir: str, refusals: Dict[str, str]
    ) -> Optional[ProtocolIndex]:
        """Load a single protocol's index from its ``.ivy-index/`` directory.

        Returns ``None`` if :func:`read_manifest` reads no manifest, or if
        :func:`stored_index_refusal` refuses it; that is asked before any
        other artifact is read, so an index of another format never reaches
        the pickle loaders. ``None`` too for a ``stale_major`` index of a protocol
        in which a build finds no file now (:func:`build_finds_sources`): nothing
        could bring it up to date.
        All other artifacts are optional and default to empty on failure.

        Args:
            protocol: The protocol's name.
            index_dir: Its ``.ivy-index/`` directory.
            refusals: Receives ``protocol`` -> the reason why a protocol that a
                build can index has no loaded index.
        """
        from ivy_lsp.lsp.library_index import LIBRARY_DECLARATIONS

        protocol_dir = os.path.dirname(index_dir)

        # 1. manifest.json (required)
        manifest = read_manifest(index_dir)
        refusal = (
            CORRUPT_MANIFEST
            if manifest is None
            else stored_index_refusal(manifest, protocol)
        )
        if refusal is not None:
            logger.warning(
                "Skipping protocol %s: its stored index in %s was not loaded: %s%s",
                protocol,
                index_dir,
                refusal,
                _then_rebuild(protocol_dir),
            )
            refusals[protocol] = refusal
            return None

        staleness = cls._check_staleness(manifest, protocol_dir)
        if staleness.status == "stale_major" and not build_finds_sources(
            protocol_dir, _workspace_of(protocol_dir)
        ):
            logger.info(
                "The stored index of protocol %s is not loaded: it is out of date, and "
                "a build finds no .ivy file in the protocol's folder",
                protocol,
            )
            return None
        if staleness.reason is not None:
            # An index without files has a closed folder for its reason, and that
            # names its remedy: a build before it is applied changes nothing.
            advice = _then_rebuild(protocol_dir) if manifest.get("files") else ""
            logger.warning(
                "The stored index of protocol %s is out of date: %s%s",
                protocol,
                staleness.reason,
                advice,
            )

        # 2. symbols.json (optional)
        symbols_raw = _load_json(os.path.join(index_dir, "symbols.json"))
        symbols: Dict[str, List[dict]] = (
            symbols_raw if isinstance(symbols_raw, dict) else {}
        )

        # 2b. library_declarations.json (optional), read by navigation alone
        library_raw = _load_json(os.path.join(index_dir, LIBRARY_DECLARATIONS))
        library: Dict[str, List[dict]] = (
            library_raw if isinstance(library_raw, dict) else {}
        )

        # 3. includes.json (optional)
        includes_raw = _load_json(os.path.join(index_dir, "includes.json"))
        if isinstance(includes_raw, dict):
            try:
                includes = IncludeGraph.from_edges(includes_raw)
            except Exception:
                logger.warning(
                    "Corrupt includes.json for protocol %s, using empty graph",
                    protocol,
                )
                includes = IncludeGraph()
        else:
            includes = IncludeGraph()

        # 4. exports.json (optional)
        exports_raw = _load_json(os.path.join(index_dir, "exports.json"))
        exports: Dict[str, ExportImportInfo] = {}
        if isinstance(exports_raw, dict):
            for file_key, info_dict in exports_raw.items():
                try:
                    exports[file_key] = ExportImportInfo.from_dict(info_dict)
                except Exception:
                    logger.warning(
                        "Corrupt export entry for %s in protocol %s, skipping",
                        file_key,
                        protocol,
                    )

        # 5. semantic_model.pickle.gz (optional)
        semantic_model = _load_pickle(
            os.path.join(index_dir, "semantic_model.pickle.gz"),
            "semantic_model",
            protocol,
        )

        # 6. requirement_graph.pickle.gz (optional)
        requirement_graph = _load_pickle(
            os.path.join(index_dir, "requirement_graph.pickle.gz"),
            "requirement_graph",
            protocol,
        )

        return ProtocolIndex(
            protocol=protocol,
            index_dir=index_dir,
            manifest=manifest,
            symbols=symbols,
            includes=includes,
            exports=exports,
            semantic_model=semantic_model,
            requirement_graph=requirement_graph,
            library=library,
            library_table=_library_table(library, protocol_dir, protocol),
            staleness=staleness,
        )

    @classmethod
    def _check_staleness(cls, manifest: dict, protocol_dir: str) -> StalenessInfo:
        """Compare manifest file mtimes against actual file mtimes.

        An index is ``stale_major``, however few of its files changed, when other
        folders that can hold them are excluded now (:func:`excluded_folders_changed`).

        Returns:
            A :class:`StalenessInfo` with status and per-file change details.
        """
        files_meta = manifest.get("files", {})
        if not files_meta:
            status = empty_manifest_status(protocol_dir)
            return StalenessInfo(status, 0, 0, reason=closed_folders(protocol_dir))

        vouched = vouched_files(manifest)
        total = len(vouched)
        changes: List[FileChange] = []

        for rel_path, meta in vouched.items():
            how = change_since_stored(os.path.join(protocol_dir, rel_path), meta)
            if how is not None:
                cached_sha = meta.get("sha256") if isinstance(meta, dict) else None
                changes.append(FileChange(rel_path, how, cached_sha))

        changed = len(changes)
        reason = excluded_folders_changed(
            manifest, protocol_dir, _workspace_of(protocol_dir)
        )
        if reason is not None:
            return StalenessInfo("stale_major", changed, total, changes, reason)
        if changed == 0:
            status: Literal["fresh", "stale_minor", "stale_major", "empty"] = "fresh"
        elif total > 0 and (changed / total) < 0.10:
            status = "stale_minor"
        else:
            status = "stale_major"

        return StalenessInfo(
            status=status,
            changed_files=changed,
            total_files=total,
            file_changes=changes,
        )

    # -- Query methods ------------------------------------------------------

    def has_index(self) -> bool:
        """Return True if any protocol index was loaded."""
        return len(self.protocol_indexes) > 0

    def indexes_loaded(self) -> bool:
        """Report whether a load of the stored indexes has returned.

        :meth:`has_index` is true once one protocol has loaded, while
        :meth:`load_indexes`, often on a background thread, may still be
        loading the others. Only once this is true does ``protocol_indexes``
        hold every stored index the load could read.

        Returns:
            True once :meth:`load_indexes` has returned; False before it, while
            it runs, and after a load that raised.
        """
        return self._indexes_loaded.is_set()

    def list_protocols(self) -> List[str]:
        """Return sorted list of indexed protocol names."""
        return sorted(self.protocol_indexes.keys())


# ---------------------------------------------------------------------------
# Shared staleness decision
# ---------------------------------------------------------------------------


def empty_manifest_status(protocol_dir: str) -> Literal["empty", "stale_major"]:
    """Classify a manifest whose ``files`` map is empty.

    An empty manifest is ambiguous: either the protocol genuinely has no
    ``.ivy`` files, or its index was destroyed. Only the second is stale.
    Calling both stale made a source-less protocol permanently
    ``stale_major``, and since ``build_mcp_model()`` accepts the offline index
    only when NOTHING was skipped, that one protocol forced a full workspace
    rebuild of the semantic model every time -- a rebuild that exceeds the
    600-second tool timeout. Calling it ``fresh`` hid it; a source-less
    directory is ``empty``, and the loader leaves it out of the index map.

    :meth:`WorkspaceContext._check_staleness` calls this, and the load then leaves
    out a ``stale_major`` index that no build can renew.
    :meth:`ivy_lsp.lsp.index_builder.IndexBuilder.check_status` has none to leave
    out: it asks :func:`build_finds_sources` itself and answers ``empty`` for such a
    protocol, and ``stale_major`` for every other that this names so.

    Args:
        protocol_dir: Absolute path to the protocol directory the manifest
            describes.

    Returns:
        ``"stale_major"`` when ``.ivy`` sources exist under *protocol_dir*, or can
        lie in a folder of it that cannot be opened; ``"empty"`` when none do.
    """
    return "stale_major" if any(scan_for_ivy_sources(protocol_dir)) else "empty"


def vouched_files(manifest: dict) -> Dict[str, Any]:
    """Return every file a stored index's manifest vouches for.

    The protocol's own files (``files``), and under ``foreign_files`` the
    other protocols' files its stored include graph names and every
    standard-library file of its include closure, by path relative to the
    protocol directory. A removed
    or changed file of either kind makes the stored index out of date, so both
    staleness surfaces count both, in their total as in their changes.

    Args:
        manifest: A stored index's manifest.

    Returns:
        The entries of both maps, own files first. A map that is missing or not
        a mapping contributes nothing.
    """
    vouched: Dict[str, Any] = {}
    for key in ("files", "foreign_files"):
        entries = manifest.get(key)
        if isinstance(entries, dict):
            vouched.update(entries)
    return vouched


def change_since_stored(
    abs_path: str, entry: Any
) -> Optional[Literal["modified", "removed"]]:
    """Say how a file changed since a stored index's manifest recorded it.

    The one comparison that both staleness surfaces make: the load's
    (:meth:`WorkspaceContext._check_staleness`) and the index status's.

    Args:
        abs_path: The file.
        entry: What the manifest holds for it.

    Returns:
        ``"removed"`` for a file that cannot be looked at, ``"modified"`` for one with
        other content and for any file whose entry records no time to compare, and
        None for an unchanged one.
    """
    if not isinstance(entry, dict) or entry.get("mtime") is None:
        return "modified"
    try:
        actual_mtime = os.path.getmtime(abs_path)
    except (OSError, ValueError):  # ValueError: a name that no disk can hold
        return "removed"

    # mtime is a cheap negative check, never the authority. A PANTHER
    # experiment run rewrites the mirrored sources under
    # apt_protocols/ with byte-identical content, so mtime alone
    # reported 121 of apt's 330 files "changed" immediately after a
    # successful --force rebuild. That made apt permanently
    # stale_major, and rebuilding its 330 files takes ~13 minutes
    # against a 600s model-build budget -- so the build could never
    # finish and ivy_coverage answered a false 0%.
    #
    # Allow 1-second tolerance for filesystem mtime granularity, then
    # let the recorded digest settle it. Only a file whose mtime
    # already disagrees is read.
    try:
        same_time = abs(actual_mtime - entry["mtime"]) <= 1.0
    except (TypeError, OverflowError):  # a damaged entry: its time is no number
        return "modified"
    if same_time or content_unchanged(abs_path, entry.get("sha256")):
        return None
    return "modified"


def excluded_folders_changed(
    manifest: dict, protocol_dir: str, workspace_root: str
) -> Optional[str]:
    """Say which excluded folders differ from those a stored index was built with.

    The lists are compared by what they exclude: a folder below one that the other list
    names changes nothing, and one below another folder of its own list adds nothing.

    A folder counts when it can hold a file or a requirement list of this index: when
    it lies in or above the protocol's own folder, or in or above the folder of a file
    of ``foreign_files``. The index then holds what no reader counts any more, or lacks
    what they do, and no file of its own need have changed. Any other folder that a
    marker excludes says nothing about it. A protocol's own files are left out by their
    place below its folder, so where a link of that name leads does not count. A file
    of ``foreign_files`` is recorded by its place below its protocol's link, or by its
    real place where there is none or it is the standard library's, and a layer can
    reach it through any link, so for those both places count. Both staleness surfaces
    ask, and the panther-ivy-plugin's ``lib/freshness.py`` gives the same text.

    Args:
        manifest: A stored index's manifest.
        protocol_dir: The protocol directory that holds the index.
        workspace_root: The workspace root its ``exclude_paths`` are relative to.

    Returns:
        A clause that names the folders, or None when none of them changes what the
        index can hold, and when the manifest records no list. When a folder is no
        longer excluded it names the faulty markers too, one of which may be why.
    """
    recorded = manifest.get("exclude_paths")
    if not isinstance(recorded, list):
        return None
    texts = [path for path in recorded if isinstance(path, str)]
    try:
        then = set(paths_in_one_form(texts, workspace_root))
    except ValueError:  # a name that no disk can hold
        then = set(texts)
    now = set(workspace_exclude_paths(workspace_root))
    added, dropped = _not_covered(now, then), _not_covered(then, now)
    if not added and not dropped:
        return None
    own = _written_place(
        path_in_workspace(os.path.abspath(protocol_dir), workspace_root), workspace_root
    )
    foreign = _folders_of_foreign_files(manifest, protocol_dir)

    def _that_count(changed: List[str]) -> str:
        return ", ".join(
            place
            for place in changed
            if _one_holds_the_other(_written_place(place, workspace_root), own)
            or any(
                _one_holds_the_other(path, folder)
                for path in _written_and_real(place, workspace_root)
                for folder in foreign
            )
        )

    changes = []
    if since := _that_count(added):
        changes.append(f"excluded since: {since}")
    if no_longer := _that_count(dropped):
        changes.append(f"no longer excluded: {no_longer}")
        if faulty := faulty_markers(workspace_root):
            changes.append(f"faulty and excluding nothing: {', '.join(faulty)}")
    if not changes:
        return None
    told = f"it was built with other excluded folders ({'; '.join(changes)})"
    # A recorded name can hold half of a character, which no reply can carry.
    return told.encode(errors="backslashreplace").decode()


def _not_covered(places: Set[str], others: Set[str]) -> List[str]:
    """List the places that lie in none of *others* and below no other of their own."""
    return [
        place
        for place in sorted(places)
        if not is_excluded_path(place, others | (places - {place}))
    ]


def _one_holds_the_other(first: str, second: str) -> bool:
    return is_excluded_path(first, [second]) or is_excluded_path(second, [first])


def _folders_of_foreign_files(manifest: dict, protocol_dir: str) -> Set[str]:
    """Name the folder of each file outside the protocol that its index includes."""
    foreign = manifest.get("foreign_files")
    # A build writes these relative to the place that a linked protocol leads to.
    names = foreign if isinstance(foreign, dict) else ()
    folders: Set[str] = set()
    for relative in {os.path.dirname(name) for name in names}:
        folders |= _written_and_real(relative, os.path.realpath(protocol_dir))
    return folders


def _written_place(path: str, folder: str) -> str:
    """Give the absolute place of *path* from *folder*, and follow no link in *path*."""
    return os.path.normpath(os.path.join(os.path.realpath(folder), path))


def _written_and_real(path: str, folder: str) -> Set[str]:
    """Give the absolute place of *path* from *folder*, and where its links lead."""
    written = _written_place(path, folder)
    try:
        return {written, os.path.realpath(written)}
    except ValueError:  # a name that no disk can hold
        return {written}


CORRUPT_MANIFEST = "manifest.json is corrupt or unreadable"
NO_STORED_INDEX = "no stored index"


def read_manifest(index_dir: str) -> Optional[dict]:
    """Read the manifest of a stored index.

    The one reader of the file: the load, the check at start, the index's status and
    a build all ask it, so a damaged manifest is :data:`CORRUPT_MANIFEST` for each of
    them, and a build replaces it.

    Args:
        index_dir: A protocol's ``.ivy-index/`` directory.

    Returns:
        The manifest; None when there is none, when it cannot be read or parsed, and
        when it or its ``files`` is no mapping. A WARNING names every cause but the
        first.
    """
    path = os.path.join(index_dir, "manifest.json")
    manifest = _load_json(path)
    if manifest is None:
        return None
    if not isinstance(manifest, dict):
        logger.warning("%s holds a %s, not a mapping", path, type(manifest).__name__)
        return None
    files = manifest.get("files", {})
    if not isinstance(files, dict):
        logger.warning(
            "The files of %s are a %s, not a mapping", path, type(files).__name__
        )
        return None
    return manifest


def rebuild_advice(protocol_dir: str, workspace_root: str) -> Optional[str]:
    """Say how to build a protocol's stored index again.

    Args:
        protocol_dir: The protocol directory.
        workspace_root: The workspace root.

    Returns:
        A clause with the calls that
        :func:`~ivy_lsp.lsp.index_builder.rebuild_calls` names, or None when a build
        finds no file in the directory (:func:`build_finds_sources`).
    """
    from ivy_lsp.lsp.index_builder import rebuild_calls

    if not build_finds_sources(protocol_dir, workspace_root):
        return None
    return f"rebuild it with {rebuild_calls(os.path.basename(protocol_dir))}"


def _then_rebuild(protocol_dir: str) -> str:
    """End a log line about a stored index with :func:`rebuild_advice`, if any."""
    advice = rebuild_advice(protocol_dir, _workspace_of(protocol_dir))
    return f"; {advice}" if advice else ""


def stored_index_refusal(manifest: dict, protocol: str) -> Optional[str]:
    """Say why this engine cannot read the stored index that a manifest describes.

    An index of another format cannot be read, and neither can one that was
    built for a protocol of another name: the ids of its graph begin with that
    name, so a folder copied under a new name would add its rows to the old
    protocol's. This is asked before any other artifact is read, by the load,
    the start-time read of the manifests and the index's status alike.

    Args:
        manifest: A stored index's manifest.
        protocol: The name of the protocol directory that holds the index.

    Returns:
        The refusal (``"its format version is 20; this engine reads 21"``), or
        None when this engine reads the index. A manifest that names no
        protocol is not refused for it.
    """
    from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION

    found_version = manifest.get("version")
    if found_version == INDEX_FORMAT_VERSION:
        built_for = manifest.get("protocol")
        if built_for is None or built_for == protocol:
            return None
        return f"it was built for the protocol {built_for!r}"
    return (
        f"its format version is {found_version!r}"
        if found_version is not None
        else "it records no format version"
    ) + f"; this engine reads {INDEX_FORMAT_VERSION}"


@dataclass(frozen=True)
class StoredManifest:
    """One protocol's stored-index manifest, read without loading the index.

    Attributes:
        protocol: The protocol directory's name.
        manifest: The manifest, or None when it is missing or unreadable.
        staleness: The manifest's staleness status, or None when the load
            would refuse the index before reading its files.
        refusal: Why the load would find no stored index or refuse it
            (:data:`NO_STORED_INDEX`, :data:`CORRUPT_MANIFEST`,
            :func:`stored_index_refusal`'s text, or :func:`closed_folders`'s when
            no index can be found or built before the folder is opened), or None.
        reason: Why the index is out of date whatever its files say
            (:class:`StalenessInfo`), or None.
    """

    protocol: str
    manifest: Optional[dict]
    staleness: Optional[str]
    refusal: Optional[str]
    reason: Optional[str]


def read_stored_manifests(workspace_root: str) -> List[StoredManifest]:
    """Read every protocol's stored-index manifest without loading its index.

    The start-time check: the manifests, their format and their staleness,
    which :meth:`WorkspaceContext.load_indexes` reads first, and nothing the
    load reads after them. A directory with no
    ``.ivy`` source is no protocol and is skipped, as the load skips it (the
    load, not this read, moves a leftover index out of it). One whose index is
    missing, refused or ``stale_major`` is skipped too when a build finds no file in
    it (:func:`build_finds_sources`): no call could give it a better one.

    Args:
        workspace_root: The workspace root.

    Returns:
        One reading per protocol directory with sources that a build reads, in
        directory order.
    """
    readings: List[StoredManifest] = []
    for protocol_dir in protocol_directories(workspace_root):
        protocol = os.path.basename(protocol_dir)
        found, scan_errors = scan_for_ivy_sources(protocol_dir)
        if not found and not scan_errors:
            continue
        index_dir = stored_index_path(protocol_dir)
        manifest = staleness = None
        if (why := way_out(index_dir)) is not None:
            refusal = why
        elif not os.path.isfile(os.path.join(index_dir, "manifest.json")):
            refusal = closed_folders(protocol_dir) or NO_STORED_INDEX
        elif (manifest := read_manifest(index_dir)) is None:
            refusal = CORRUPT_MANIFEST
        else:
            refusal = stored_index_refusal(manifest, protocol)
            if refusal is None:
                staleness = WorkspaceContext._check_staleness(manifest, protocol_dir)
        outdated = refusal is not None or staleness.status == "stale_major"
        if outdated and not build_finds_sources(protocol_dir, workspace_root):
            continue
        status = None if staleness is None else staleness.status
        reason = None if staleness is None else staleness.reason
        readings.append(StoredManifest(protocol, manifest, status, refusal, reason))
    return readings


def stored_index_dir(workspace_root: str, protocol: str) -> Optional[str]:
    """Find a protocol's stored index directory from the layout, loading nothing.

    For a reader that runs without the loaded copy: a section of ``ivy_rfc`` and
    ``ivy_coverage`` find the read-back records here on a server that holds
    none, and such a call never loads the copy. The layout is the one
    :meth:`WorkspaceContext.load_indexes` reads.

    Args:
        workspace_root: The workspace root.
        protocol: The protocol directory's name.

    Returns:
        ``<root>/protocol-testing/<protocol>/.ivy-index`` when that protocol
        directory exists and its manifest is there, else None.
    """
    for protocol_dir in protocol_directories(workspace_root):
        if os.path.basename(protocol_dir) != protocol:
            continue
        index_dir = stored_index_path(protocol_dir)
        if os.path.isfile(os.path.join(index_dir, "manifest.json")):
            return index_dir
        return None
    return None


def stored_index_path(protocol_dir: str) -> str:
    """Name the directory of a protocol's stored index, whether or not it is there.

    Args:
        protocol_dir: The protocol's directory.

    Returns:
        ``<protocol_dir>/.ivy-index``.
    """
    return os.path.join(protocol_dir, ".ivy-index")


def protocol_directories(workspace_root: str) -> List[str]:
    """List every directory directly under ``protocol-testing/`` that is a protocol's.

    The one enumeration of protocol directories: the loader, ``build_all``,
    ``ivy_index(action="status")`` and the ``protocols`` map all use it, so an
    empty directory is one vocabulary across them. A hidden directory is left
    out, and so is one with a name that every search skips, such as ``build``
    (:func:`~ivy_lsp.infra.utils.folder_exclusion.may_name_a_protocol`), and a
    second name that a link gives another protocol's folder
    (:func:`~ivy_lsp.core.workspace.detection.one_name_per_folder`).

    Args:
        workspace_root: The workspace root.

    Returns:
        Sorted absolute directory paths; empty when ``protocol-testing/`` is
        absent or cannot be listed (a WARNING names the cause).
    """
    pt_root = os.path.join(workspace_root, "protocol-testing")
    if not os.path.isdir(pt_root):
        return []
    try:
        entries = os.listdir(pt_root)
    except OSError as exc:
        logger.warning("Could not list protocol directories under %s: %s", pt_root, exc)
        return []
    found = []
    for entry in entries:
        candidate = os.path.join(pt_root, entry)
        if may_name_a_protocol(entry) and os.path.isdir(candidate):
            found.append(candidate)
    return one_name_per_folder(found)


def second_name_refusal(protocol_dir: str, workspace_root: str) -> Optional[str]:
    """Say which name counts when a protocol's folder is asked for by another.

    Args:
        protocol_dir: The folder, by the name that was asked for.
        workspace_root: The workspace root.

    Returns:
        A clause that names both, or None when the name is the one that
        :func:`protocol_directories` lists, and for a folder of no protocol.
    """
    asked = os.path.basename(protocol_dir)
    for listed in protocol_directories(workspace_root):
        counts = os.path.basename(listed)
        try:
            same = os.path.samefile(listed, protocol_dir)
        except OSError:
            continue  # one of them is gone
        if same and counts != asked:
            return (
                f"{asked!r} is another name for the folder of the protocol "
                f"{counts!r}, and only {counts!r} has a stored index"
            )
    return None


def scan_for_ivy_sources(protocol_dir: str) -> tuple[bool, list[OSError]]:
    """Walk *protocol_dir* for a ``.ivy`` file, collecting scan errors.

    A reader that would leave out a protocol without sources asks this and not
    :func:`has_ivy_sources`: a folder that cannot be opened may hold some, so its
    protocol is named and never left out in silence.

    Args:
        protocol_dir: Absolute path to a protocol directory.

    Returns:
        ``(found, errors)``. ``found`` False with no errors means the walk
        completed and there is no source; ``found`` False with errors means it
        could not see everything. A folder that is gone holds no source and is no
        error.
    """
    errors: list[OSError] = []

    def _unreadable(exc: OSError) -> None:
        logger.warning("Could not scan %s for .ivy sources: %s", exc.filename, exc)
        if not isinstance(exc, FileNotFoundError):
            errors.append(exc)

    for _dirpath, dirnames, filenames in os.walk(protocol_dir, onerror=_unreadable):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        if any(f.endswith(".ivy") for f in filenames):
            return True, errors
    return False, errors


def closed_folders(protocol_dir: str) -> Optional[str]:
    """Say what keeps the sources of a protocol from being found.

    Args:
        protocol_dir: Absolute path to a protocol directory.

    Returns:
        A text that names the folders that could not be read, with the remedy for
        closed ones, when they are why no ``.ivy`` file was found. None when one was
        found, and when the whole protocol could be read.
    """
    found, errors = scan_for_ivy_sources(protocol_dir)
    if found or not errors:
        return None
    return cannot_be_read(errors)


def has_ivy_sources(protocol_dir: str) -> bool:
    """Whether *protocol_dir* contains any ``.ivy`` file outside hidden dirs.

    Stops at the first hit, so the common (populated) case costs one
    directory read.

    Args:
        protocol_dir: Absolute path to a protocol directory.

    Returns:
        True when a ``.ivy`` source exists. A directory that cannot be read
        logs a WARNING and counts as having none. The loader does not act on
        that answer alone: see :meth:`WorkspaceContext.load_indexes`.
    """
    return scan_for_ivy_sources(protocol_dir)[0]


def build_finds_sources(protocol_dir: str, workspace_root: str) -> bool:
    """Say whether a build's search finds an ``.ivy`` file of a protocol.

    A build leaves out the folders that the workspace excludes
    (:func:`~ivy_lsp.core.workspace.detection.workspace_exclude_paths`) and those that
    the include resolver skips by name. A protocol whose every source lies in one of
    them has no index to build, and one that it still holds serves no reader.

    Args:
        protocol_dir: Absolute path to the protocol directory.
        workspace_root: The workspace root.

    Returns:
        True when the search finds a file, and when it meets a folder that cannot be
        opened: nothing can be said of what that one holds.
    """
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver

    resolver = IncludeResolver(
        workspace_root, exclude_paths=list(workspace_exclude_paths(workspace_root))
    )
    if resolver.find_all_ivy_files(root=protocol_dir):
        return True
    closed: List[str] = []
    for _ in searched_folders(
        protocol_dir, (), lambda exc: closed.append(exc.filename)
    ):
        pass
    place = os.path.relpath(protocol_dir, workspace_root)
    return any(
        excluded_folder(
            os.path.join(folder, "any.ivy"),
            workspace_root,
            [place],
            resolver.exclude_paths,
        )
        is None
        for folder in closed
    )


def _workspace_of(protocol_dir: str) -> str:
    """Name the workspace root that holds a protocol directory."""
    return os.path.dirname(os.path.dirname(os.path.abspath(protocol_dir)))


def _quarantine_stamp() -> str:
    """UTC stamp for ``.corrupt-<stamp>`` names (the journal's format)."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def _exclude_empty_directory(protocol: str, index_dir: str) -> None:
    """Log a source-less directory's exclusion; quarantine a leftover index.

    The leftover ``.ivy-index/`` moves whole (its own ``*`` ``.gitignore``
    goes with it) to ``.ivy-index.corrupt-<stamp>``. Once moved there is
    nothing left to move, so later loads log the line without the clause.
    """
    clause = ""
    if os.path.lexists(index_dir):
        stamp = _quarantine_stamp()
        try:
            os.rename(index_dir, f"{index_dir}.corrupt-{stamp}")
        except FileNotFoundError:
            pass  # another process quarantined it first
        except OSError as exc:
            logger.warning(
                "Could not quarantine leftover index %s of empty protocol "
                "directory %s: %s",
                index_dir,
                protocol,
                exc,
            )
        else:
            clause = f"; leftover index quarantined to .ivy-index.corrupt-{stamp}"
    logger.info(
        "Excluded protocol directory %s: no .ivy sources (empty)%s", protocol, clause
    )


def _pickle_failure_shape(exc: BaseException) -> str:
    """Name the shape of a pickle load failure for the quarantine log line."""
    message = str(exc)
    if isinstance(exc, gzip.BadGzipFile):
        return "garbage"
    if isinstance(exc, EOFError) and "end-of-stream" in message:
        return "truncated gzip"
    if isinstance(exc, EOFError) and "Ran out of input" in message:
        return "truncated pickle"
    if isinstance(exc, StalePickleFormat):
        return "stale"
    return f"unloadable ({type(exc).__name__}: {message})"


# ---------------------------------------------------------------------------
# Helper functions (module-private)
# ---------------------------------------------------------------------------


def _load_json(path: str) -> Optional[Any]:
    """Load a JSON file, returning None on any error."""
    if not os.path.isfile(path):
        return None
    try:
        with open(in_its_protocol(path), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError, RecursionError) as exc:
        logger.warning("Failed to load JSON from %s: %s", path, exc)
        return None
    if data is None:
        logger.warning("%s holds null", path)
    return data


# The engine's classes a stored index's pickles may name: every class that a build
# stores, or that a field of what it stores is declared to hold. The loader refuses
# an index that names a class missing here, so a new stored class is added in the
# same change.
_STORED_CLASSES = frozenset(
    {
        ("ivy_lsp.core.analysis.requirement_graph", "ActionNode"),
        ("ivy_lsp.core.analysis.requirement_graph", "EdgeType"),
        ("ivy_lsp.core.analysis.requirement_graph", "PropertyNode"),
        ("ivy_lsp.core.analysis.requirement_graph", "RequirementNode"),
        ("ivy_lsp.core.analysis.requirement_graph", "StateVarNode"),
        ("ivy_lsp.core.analysis.requirement_graph", "StateWrite"),
        ("ivy_lsp.core.analysis.test_scope", "ScopedRequirementModel"),
        ("ivy_lsp.core.analysis.test_scope", "TestScope"),
        ("ivy_lsp.core.semantic.edges", "SemanticEdgeType"),
        ("ivy_lsp.core.semantic.model", "SemanticModel"),
        ("ivy_lsp.core.semantic.nodes", "RfcAnnotation"),
        ("ivy_lsp.core.semantic.nodes", "RfcRequirement"),
        ("ivy_lsp.core.semantic.nodes", "SymbolNode"),
        ("ivy_lsp.core.semantic.nodes", "TypeNode"),
    }
)

# The containers a stored index's pickles may name beside the engine's classes.
_PLAIN_CONTAINERS = frozenset(
    {
        ("builtins", "dict"),
        ("builtins", "frozenset"),
        ("builtins", "list"),
        ("builtins", "set"),
        ("collections", "OrderedDict"),
        ("collections", "defaultdict"),
    }
)


def _enum_member(cls: Any, name: str) -> Any:
    """Return the member *name* of the enum *cls*: all that ``getattr`` may do here.

    It does not look at where *cls* comes from. A pickle gets a class only from
    :meth:`_StoredIndexUnpickler.find_class`, and no plain container is an enum, so
    the enum is one the engine defines.

    Args:
        cls: What the pickle asks an attribute of.
        name: The attribute it asks for.

    Returns:
        The member.

    Raises:
        pickle.UnpicklingError: *cls* is not an enum, or has no member *name*.
    """
    if isinstance(cls, EnumMeta):
        try:
            return cls[name]
        except KeyError:
            pass
    raise pickle.UnpicklingError(
        "it asks builtins.getattr for something other than a member of an enum "
        "the engine defines"
    )


class _StoredIndexUnpickler(pickle.Unpickler):
    """Load a stored index's pickle, and refuse any name it has no use for.

    A pickle can call whatever it names, so a file someone else wrote could run
    any function Python can import. This one is given one of ``_STORED_CLASSES``,
    one of ``_PLAIN_CONTAINERS``, or :func:`_enum_member` in place of ``getattr``,
    and nothing else; the module of any other name is not imported. It does not
    check what the file does with a class it is given: :func:`_classes_kept` does.
    """

    def find_class(self, module: str, name: str) -> Any:
        """Return what *name* of *module* stands for, when a stored index may name it.

        Args:
            module: The module's dotted name, as the pickle writes it.
            name: The qualified name in that module.

        Returns:
            The class, or what calls :func:`_enum_member` for ``builtins.getattr``.

        Raises:
            pickle.UnpicklingError: The name is not one of ``_STORED_CLASSES``, nor
                a plain container, nor ``builtins.getattr``.
        """
        if (module, name) in _STORED_CLASSES or (module, name) in _PLAIN_CONTAINERS:
            return super().find_class(module, name)
        if (module, name) == ("builtins", "getattr"):
            # Early releases of Python 3.11 pickle an enum's member as
            # ``getattr(<the enum>, <the member's name>)``. The file is given a
            # function of its own: what it sets on that one ends with the load.
            return lambda cls, member: _enum_member(cls, member)
        raise pickle.UnpicklingError(
            f"it names {module}.{name}, which is not one of the classes a stored "
            "index may name"
        )


#: Held for the length of a load, so that two loads never note one class while the
#: other's file has it changed.
_load_lock = threading.Lock()


def _noted(owner: Any, hidden: Tuple[str, ...]) -> Tuple[Any, dict, dict]:
    """Note what *owner*, a class or an enum's member, holds now.

    Its ``vars``, and the *hidden* attributes, which ``vars`` does not show.
    """
    names = hidden if isinstance(owner, type) else (*hidden, "__dict__")
    return owner, {name: getattr(owner, name) for name in names}, dict(vars(owner))


def _put_back(owner: Any, hidden: dict, held: dict) -> bool:
    """Give *owner* back what :func:`_noted` read of it; say whether it had changed."""
    changed = False
    setter = type.__setattr__ if isinstance(owner, type) else object.__setattr__
    for name, value in hidden.items():
        if getattr(owner, name) is not value:
            setter(owner, name, value)
            changed = True
    now = vars(owner)
    for name in [*now]:
        if name in held:
            continue
        if isinstance(owner, type):
            type.__delattr__(owner, name)
        else:
            del now[name]
        changed = True
    for name, value in held.items():
        if name in now and now[name] is value:
            continue
        if isinstance(owner, type):
            type.__setattr__(owner, name, value)
        else:
            now[name] = value
        changed = True
    return changed


@contextlib.contextmanager
def _classes_kept() -> Iterator[None]:
    """Keep the classes a stored index may name as they are while its file loads.

    A pickle can set any attribute of a class it names, or of an enum's member, and
    the change would last as long as the process.

    Yields:
        Nothing; the load runs inside.

    Raises:
        pickle.UnpicklingError: The load changed a class. The class is put back, as
            it is when the load itself fails.
    """
    with _load_lock:
        noted = []
        members = []
        for module, name in sorted(_STORED_CLASSES):
            cls = getattr(importlib.import_module(module), name)
            # Python adds these two to a class when they are first asked for, as a
            # pickle written by another thread asks: ask now, or that is a change.
            copyreg._slotnames(cls)
            getattr(cls, "__annotations__", None)
            noted.append(_noted(cls, ("__bases__", "__name__", "__qualname__")))
            if isinstance(cls, EnumMeta):
                members += [_noted(member, ("__class__",)) for member in cls]
        # The members last: each is read through its class, which must be whole by then.
        noted += members
        changed = []
        try:
            yield
        finally:
            for owner, hidden, held in noted:
                if _put_back(owner, hidden, held):
                    changed.append(owner)
        if changed:
            raise pickle.UnpicklingError(
                f"it changed {changed[0]!r}, which is put back"
            )


#: The class of the object that each file holds, as ``_STORED_CLASSES`` names it.
_CLASS_HELD = {
    "semantic_model": ("ivy_lsp.core.semantic.model", "SemanticModel"),
    "requirement_graph": ("ivy_lsp.core.analysis.test_scope", "ScopedRequirementModel"),
}


def _load_pickle(path: str, artifact_name: str, protocol: str) -> Optional[Any]:
    """Load a gzipped pickle file; quarantine it and return None if it fails.

    The file may name the engine's classes that an index stores, the members of the
    enums among them and plain containers only (:class:`_StoredIndexUnpickler`): one
    that names anything else fails to load, and so does one that changes such a
    class (:func:`_classes_kept`) or holds another object than *artifact_name* says.
    Every exception from opening or unpickling (``OSError`` included) renames
    the file to ``<path>.corrupt-<stamp>``, so the failure is not rediscovered
    every session, and returns None so the caller rebuilds. The WARNING names
    the shape: ``truncated gzip``, ``truncated pickle``, ``garbage``, ``stale``
    or ``unloadable (<ExcType>: <msg>)``.

    Args:
        path: The ``.pickle.gz`` file.
        artifact_name: What the pickle holds, a key of ``_CLASS_HELD``.
        protocol: The owning protocol, for the log.

    Returns:
        The unpickled object, or None when the file is missing or was
        quarantined.
    """
    if not os.path.isfile(path):
        return None
    opened: Optional[os.stat_result] = None
    try:
        with open(in_its_protocol(path), "rb") as raw:
            opened = os.fstat(raw.fileno())
            with gzip.GzipFile(fileobj=raw, mode="rb") as f, _classes_kept():
                loaded = _StoredIndexUnpickler(f).load()
        module, name = _CLASS_HELD[artifact_name]
        if not isinstance(loaded, getattr(importlib.import_module(module), name)):
            raise pickle.UnpicklingError(
                f"it holds a {type(loaded).__name__}, not a {name}"
            )
        return loaded
    except Exception as exc:
        shape = _pickle_failure_shape(exc)
        quarantine = f"{path}.corrupt-{_quarantine_stamp()}"
        try:
            # Rename only the file that was read: a writer may have replaced
            # it since, and the replacement is not the bad one.
            if opened is not None:
                now = os.stat(path)
                if (now.st_dev, now.st_ino) != (opened.st_dev, opened.st_ino):
                    logger.warning(
                        "%s pickle for protocol %s changed during the read "
                        "(%s); not quarantining %s",
                        artifact_name,
                        protocol,
                        shape,
                        path,
                    )
                    return None
            os.replace(path, quarantine)
        except FileNotFoundError:
            logger.info(
                "%s pickle for protocol %s (%s) was already quarantined: %s",
                artifact_name,
                protocol,
                shape,
                path,
            )
        except OSError as rename_exc:
            logger.warning(
                "Failed to load %s pickle for protocol %s (%s): %s; could not "
                "move %s to %s: %s",
                artifact_name,
                protocol,
                shape,
                exc,
                path,
                quarantine,
                rename_exc,
            )
        else:
            logger.warning(
                "Quarantined %s pickle for protocol %s (%s): %s; moved %s to %s",
                artifact_name,
                protocol,
                shape,
                exc,
                path,
                quarantine,
            )
        return None


def _library_table(
    library: Dict[str, List[dict]], protocol_dir: str, protocol: str
) -> SymbolTable:
    """Return a symbol table of a protocol's stored library declarations.

    Each row's file is its library file's absolute path. A row that cannot be
    read is skipped with a warning; the rest load.

    Args:
        library: Library path (protocol-relative) -> its top-level rows.
        protocol_dir: The protocol directory the paths are relative to.
        protocol: The protocol's name, for the warning.

    Returns:
        A table holding no symbol of the protocol's own.
    """
    table = SymbolTable()
    for library_path, rows in library.items():
        path = os.path.normpath(os.path.join(protocol_dir, library_path))
        for row in rows if isinstance(rows, list) else []:
            try:
                symbol = IvySymbol.from_dict(row)
            except (KeyError, TypeError, ValueError):
                logger.warning(
                    "Skipping an unreadable library declaration of %s in protocol %s",
                    library_path,
                    protocol,
                )
                continue
            symbol.set_file(path)
            table.add_symbol(symbol)
    return table
