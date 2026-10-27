"""Unified workspace context for offline index consumption.

Loads pre-built ``.ivy-index/`` directories (one per protocol) into a
single ``WorkspaceContext`` that downstream consumers (LSP server, MCP
tools, CLI) can query without repeating detection or parsing logic.

The loading sequence is:

1. Detect the Ivy workspace via :func:`workspace_detection.detect_ivy_workspace`.
2. Walk every non-hidden ``protocol-testing/*/`` directory: one with no ``.ivy``
   source is excluded (``empty``); the rest need a ``.ivy-index/manifest.json``.
3. For each protocol, load JSON artifacts and optional pickle files into a
   :class:`ProtocolIndex`.
4. Compute staleness by comparing manifest mtimes against actual file mtimes.

Error recovery is strict: corrupt JSON skips that artifact (with a warning),
corrupt pickles yield ``None``, a missing manifest skips the entire protocol.
The loader never fails hard -- it always degrades to an empty index.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import pickle
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from ivy_lsp.core.analysis.test_scope import ExportImportInfo
from ivy_lsp.core.parsing.symbols import IncludeGraph, IvySymbol, SymbolTable
from ivy_lsp.core.workspace.active_workspace import (
    ActiveWorkspace,
    restore_session_selection,
)
from ivy_lsp.core.workspace.detection import WorkspaceConfig, detect_ivy_workspace
from ivy_lsp.core.workspace.unsaved_overlay import UnsavedOverlay
from ivy_lsp.infra.utils.hashing import content_unchanged

logger = logging.getLogger(__name__)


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


@dataclass
class ProtocolIndex:
    """All indexed artifacts for a single protocol."""

    protocol: str
    index_dir: str
    manifest: dict
    symbols: Dict[str, List[dict]] = field(default_factory=dict)
    includes: IncludeGraph = field(default_factory=IncludeGraph)
    exports: Dict[str, ExportImportInfo] = field(default_factory=dict)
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
            :meth:`load_indexes` refused the stored index on disk for it.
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
        was refused. Safe to call from a background thread — only writes to
        those two dicts, and marks the load returned as its last step
        (:meth:`indexes_loaded`); a load that raises is never marked.
        """
        for protocol_dir in protocol_directories(self.workspace_root):
            protocol = os.path.basename(protocol_dir)
            index_dir = os.path.join(protocol_dir, ".ivy-index")

            # The source-less test comes before any manifest is read: a
            # leftover manifest must not make an empty directory a protocol.
            found, scan_errors = _scan_for_ivy_sources(protocol_dir)
            if not found and not scan_errors:
                _exclude_empty_directory(protocol, index_dir)
                continue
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
                continue

            idx = self._load_protocol_index(protocol, index_dir, self.index_refusals)
            if idx is not None:
                self.protocol_indexes[protocol] = idx
                logger.info(
                    "Loaded index for protocol %s (%s, %d symbols files)",
                    protocol,
                    idx.staleness.status,
                    len(idx.symbols),
                )

        if not self.protocol_indexes:
            logger.debug(
                "No .ivy-index directories found under %s",
                self.workspace_root,
            )
        self._indexes_loaded.set()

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

        Returns ``None`` if the manifest is missing or corrupt, or if it
        records a stored-index format other than the engine's own; the
        format is checked before any other artifact is read, so an index of
        another format never reaches the pickle loaders.
        All other artifacts are optional and default to empty on failure.

        Args:
            protocol: The protocol's name.
            index_dir: Its ``.ivy-index/`` directory.
            refusals: Receives ``protocol`` -> the reason whenever ``None`` is
                returned.
        """
        from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION
        from ivy_lsp.lsp.library_index import LIBRARY_DECLARATIONS

        # 1. manifest.json (required)
        manifest = _load_json(os.path.join(index_dir, "manifest.json"))
        if manifest is None:
            logger.warning(
                "Skipping protocol %s: manifest.json missing or corrupt in %s",
                protocol,
                index_dir,
            )
            refusals[protocol] = "manifest.json is corrupt or unreadable"
            return None

        found_version = manifest.get("version")
        if found_version != INDEX_FORMAT_VERSION:
            logger.warning(
                "Skipping protocol %s: its stored index has format version %s, "
                "this engine reads version %s; the index was not loaded and "
                "must be rebuilt with ivy_index (%s)",
                protocol,
                found_version,
                INDEX_FORMAT_VERSION,
                index_dir,
            )
            refusals[protocol] = (
                f"its format version is {found_version!r}"
                if found_version is not None
                else "it records no format version"
            ) + f"; this engine reads {INDEX_FORMAT_VERSION}"
            return None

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

        # 7. Staleness check
        protocol_dir = os.path.dirname(index_dir)
        staleness = cls._check_staleness(manifest, protocol_dir)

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

        Returns:
            A :class:`StalenessInfo` with status and per-file change details.
        """
        files_meta = manifest.get("files", {})
        if not files_meta:
            status = empty_manifest_status(protocol_dir)
            return StalenessInfo(status=status, changed_files=0, total_files=0)

        vouched = vouched_files(manifest)
        total = len(vouched)
        changes: List[FileChange] = []

        for rel_path, meta in vouched.items():
            if not isinstance(meta, dict):
                changes.append(
                    FileChange(rel_path=rel_path, reason="modified", cached_sha256=None)
                )
                continue
            expected_mtime = meta.get("mtime")
            cached_sha = meta.get("sha256")

            if expected_mtime is None:
                changes.append(
                    FileChange(
                        rel_path=rel_path, reason="modified", cached_sha256=cached_sha
                    )
                )
                continue

            abs_path = os.path.join(protocol_dir, rel_path)
            try:
                actual_mtime = os.path.getmtime(abs_path)
            except OSError:
                changes.append(
                    FileChange(
                        rel_path=rel_path, reason="removed", cached_sha256=cached_sha
                    )
                )
                continue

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
            if abs(actual_mtime - expected_mtime) > 1.0 and not content_unchanged(
                abs_path, cached_sha
            ):
                changes.append(
                    FileChange(
                        rel_path=rel_path, reason="modified", cached_sha256=cached_sha
                    )
                )

        changed = len(changes)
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

    Both staleness surfaces call this -- :meth:`WorkspaceContext._check_staleness`
    and :meth:`ivy_lsp.lsp.index_builder.IndexBuilder.check_status`. They were
    duplicate implementations that drifted apart once; re-implementing the
    branch in either of them reopens that gap.

    Args:
        protocol_dir: Absolute path to the protocol directory the manifest
            describes.

    Returns:
        ``"stale_major"`` when ``.ivy`` sources exist under *protocol_dir*,
        ``"empty"`` when none do.
    """
    return "stale_major" if has_ivy_sources(protocol_dir) else "empty"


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


def protocol_directories(workspace_root: str) -> List[str]:
    """List every non-hidden directory directly under ``protocol-testing/``.

    The one enumeration of protocol directories: the loader, ``build_all``,
    ``ivy_index(status=True)`` and the ``protocols`` map all use it, so an
    empty directory is one vocabulary across them.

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
        if not entry.startswith(".") and os.path.isdir(candidate):
            found.append(candidate)
    return sorted(found)


def _scan_for_ivy_sources(protocol_dir: str) -> tuple[bool, list[OSError]]:
    """Walk *protocol_dir* for a ``.ivy`` file, collecting scan errors.

    Returns:
        ``(found, errors)``. ``found`` False with no errors means the walk
        completed and there is no source; ``found`` False with errors means it
        could not see everything.
    """
    errors: list[OSError] = []

    def _unreadable(exc: OSError) -> None:
        logger.warning("Could not scan %s for .ivy sources: %s", exc.filename, exc)
        errors.append(exc)

    for _dirpath, dirnames, filenames in os.walk(protocol_dir, onerror=_unreadable):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        if any(f.endswith(".ivy") for f in filenames):
            return True, errors
    return False, errors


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
    return _scan_for_ivy_sources(protocol_dir)[0]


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
    if isinstance(exc, ValueError) and message.startswith(
        "Stale RequirementGraph pickle format"
    ):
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
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Failed to load JSON from %s: %s", path, exc)
        return None


def _load_pickle(path: str, artifact_name: str, protocol: str) -> Optional[Any]:
    """Load a gzipped pickle file; quarantine it and return None if it fails.

    Every exception from opening or unpickling (``OSError`` included) renames
    the file to ``<path>.corrupt-<stamp>``, so the failure is not rediscovered
    every session, and returns None so the caller rebuilds. The WARNING names
    the shape: ``truncated gzip``, ``truncated pickle``, ``garbage``, ``stale``
    or ``unloadable (<ExcType>: <msg>)``.

    Args:
        path: The ``.pickle.gz`` file.
        artifact_name: What the pickle holds (``semantic_model`` ...), for the log.
        protocol: The owning protocol, for the log.

    Returns:
        The unpickled object, or None when the file is missing or was
        quarantined.
    """
    if not os.path.isfile(path):
        return None
    opened: Optional[os.stat_result] = None
    try:
        with open(path, "rb") as raw:
            opened = os.fstat(raw.fileno())
            with gzip.GzipFile(fileobj=raw, mode="rb") as f:
                return pickle.load(f)  # noqa: S301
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
            stack = [symbol]
            while stack:
                each = stack.pop()
                each.file_path = path
                stack.extend(each.children)
            table.add_symbol(symbol)
    return table
