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

import glob
import gzip
import json
import logging
import os
import pickle
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from ivy_lsp.core.analysis.test_scope import ExportImportInfo, TestScope
from ivy_lsp.core.parsing.symbols import IncludeGraph
from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace
from ivy_lsp.core.workspace.detection import WorkspaceConfig, detect_ivy_workspace
from ivy_lsp.core.workspace.session_overlay import SessionOverlay, TestScopeView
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
    scopes: Dict[str, TestScope] = field(default_factory=dict)
    semantic_model: Optional[Any] = None
    requirement_graph: Optional[Any] = None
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
        self.overlay = SessionOverlay()
        self.active_views: Dict[str, TestScopeView] = {}
        self.active_workspace: ActiveWorkspace = ActiveWorkspace.cleared()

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

        Populates ``self.protocol_indexes`` in place. Safe to call from
        a background thread — only writes to ``protocol_indexes`` dict.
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

            idx = self._load_protocol_index(protocol, index_dir)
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

    def load_active_workspace(
        self,
        state_file_path: str,
        detected_protocol_id: Optional[str] = None,
    ) -> None:
        """Load workspace state with RF-5 tiebreak logic.

        Priority rules:

        - Persisted state with ``set_by="explicit"`` ALWAYS wins over any
          auto-detection result.
        - Persisted state with ``set_by="marker"`` is overridden by a new marker
          detection **only** when the marker's ``protocol_id`` differs from the
          persisted ``active_group``.
        - No persisted state (file missing or cleared): workspace stays cleared.
          A subsequent call to the ``ivy_workspace`` MCP tool will activate it.

        Args:
            state_file_path: Path to the ``.ivy-workspace-state.json`` file.
            detected_protocol_id: The ``protocol_id`` from the freshly detected
                :class:`~ivy_lsp.core.workspace.detection.WorkspaceConfig`, or
                ``None`` when detection did not produce a protocol ID.
        """
        persisted = ActiveWorkspace.load(state_file_path)

        if persisted.is_set():
            if persisted.set_by == "explicit":
                # Explicit always wins over auto-detection
                self.active_workspace = persisted
                return
            if persisted.set_by == "marker" and detected_protocol_id is not None:
                if persisted.active_group != detected_protocol_id:
                    # New marker detection overrides old marker state;
                    # the workspace tool will set the correct state later.
                    self.active_workspace = ActiveWorkspace.cleared()
                    return
            self.active_workspace = persisted
            return

        # No persisted state — stay cleared
        self.active_workspace = ActiveWorkspace.cleared()

    # -- Index loading (private) -------------------------------------------

    @classmethod
    def _load_protocol_index(
        cls, protocol: str, index_dir: str
    ) -> Optional[ProtocolIndex]:
        """Load a single protocol's index from its ``.ivy-index/`` directory.

        Returns ``None`` if the manifest is missing or corrupt.
        All other artifacts are optional and default to empty on failure.
        """
        # 1. manifest.json (required)
        manifest = _load_json(os.path.join(index_dir, "manifest.json"))
        if manifest is None:
            logger.warning(
                "Skipping protocol %s: manifest.json missing or corrupt in %s",
                protocol,
                index_dir,
            )
            return None

        # 2. symbols.json (optional)
        symbols_raw = _load_json(os.path.join(index_dir, "symbols.json"))
        symbols: Dict[str, List[dict]] = (
            symbols_raw if isinstance(symbols_raw, dict) else {}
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

        # 5. scopes/ directory (optional)
        scopes = _load_scopes(index_dir, protocol)

        # 6. semantic_model.pickle.gz (optional)
        semantic_model = _load_pickle(
            os.path.join(index_dir, "semantic_model.pickle.gz"),
            "semantic_model",
            protocol,
        )

        # 7. requirement_graph.pickle.gz (optional)
        requirement_graph = _load_pickle(
            os.path.join(index_dir, "requirement_graph.pickle.gz"),
            "requirement_graph",
            protocol,
        )

        # 8. Staleness check
        protocol_dir = os.path.dirname(index_dir)
        staleness = cls._check_staleness(manifest, protocol_dir)

        return ProtocolIndex(
            protocol=protocol,
            index_dir=index_dir,
            manifest=manifest,
            symbols=symbols,
            includes=includes,
            exports=exports,
            scopes=scopes,
            semantic_model=semantic_model,
            requirement_graph=requirement_graph,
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

        total = len(files_meta)
        changes: List[FileChange] = []

        for rel_path, meta in files_meta.items():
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

    def list_protocols(self) -> List[str]:
        """Return sorted list of indexed protocol names."""
        return sorted(self.protocol_indexes.keys())

    def list_tests(self, protocol: Optional[str] = None) -> List[str]:
        """Return test names across protocol indexes.

        Args:
            protocol: If given, only list tests for that protocol.

        Returns:
            Sorted list of test names (scope keys).
        """
        tests: List[str] = []
        if protocol is not None:
            idx = self.protocol_indexes.get(protocol)
            if idx is not None:
                tests.extend(idx.scopes.keys())
        else:
            for idx in self.protocol_indexes.values():
                tests.extend(idx.scopes.keys())
        return sorted(tests)

    def get_test_scope(self, test_name: str) -> Optional[TestScope]:
        """Look up a test scope by name across all protocol indexes.

        Args:
            test_name: The test name (scope key).

        Returns:
            The :class:`TestScope` if found, else ``None``.
        """
        for idx in self.protocol_indexes.values():
            scope = idx.scopes.get(test_name)
            if scope is not None:
                return scope
        return None

    def create_view(self, name: str, test_name: str) -> Optional[TestScopeView]:
        """Create a scoped view for a test, returns None if scope not found.

        Args:
            name: Unique name for this view (used as key in ``active_views``).
            test_name: The test name to scope the view to.

        Returns:
            A :class:`TestScopeView` if the test scope exists, else ``None``.
        """
        scope = self.get_test_scope(test_name)
        if scope is None:
            return None
        # Determine protocol from scope
        protocol = ""
        for proto_name, proto_idx in self.protocol_indexes.items():
            if test_name in proto_idx.scopes:
                protocol = proto_name
                break
        view = TestScopeView(name, test_name, protocol, scope, self.overlay)
        self.active_views[name] = view
        return view

    def resolve_include(
        self, name: str, from_file: Optional[str] = None  # noqa: ARG002
    ) -> Optional[str]:
        """Resolve an include name to a file path using the index.

        Searches include graphs across all protocol indexes for a file
        whose basename (without extension) matches *name*.

        Args:
            name: The include name (e.g. ``"quic_types"``).
            from_file: Optional file requesting the include (unused currently
                       but reserved for future context-aware resolution).

        Returns:
            Absolute file path if resolved, else ``None``.
        """
        for idx in self.protocol_indexes.values():
            # Search through include graph edges for a matching target
            edges = idx.includes.to_edges()
            for targets in edges.values():
                for target in targets:
                    basename = os.path.splitext(os.path.basename(target))[0]
                    if basename == name:
                        return target
            # Also check symbols keys (which are file paths)
            for file_path in idx.symbols:
                basename = os.path.splitext(os.path.basename(file_path))[0]
                if basename == name:
                    return file_path
        return None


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


def _load_scopes(index_dir: str, protocol: str) -> Dict[str, TestScope]:
    """Load test scopes from the ``scopes/`` subdirectory.

    Reads ``scopes/_meta.json`` (if present) and individual
    ``scopes/<test>.json`` files.

    Returns:
        Mapping of test name to :class:`TestScope`.
    """
    scopes_dir = os.path.join(index_dir, "scopes")
    if not os.path.isdir(scopes_dir):
        return {}

    result: Dict[str, TestScope] = {}

    # Try _meta.json first (bulk format: list of scope dicts)
    meta_path = os.path.join(scopes_dir, "_meta.json")
    meta_data = _load_json(meta_path)
    if isinstance(meta_data, list):
        for entry in meta_data:
            if not isinstance(entry, dict):
                continue
            try:
                scope = TestScope.from_dict(entry)
                test_name = entry.get(
                    "test", os.path.basename(scope.test_file).replace(".ivy", "")
                )
                result[test_name] = scope
            except Exception:
                logger.warning(
                    "Corrupt scope entry in _meta.json for protocol %s, skipping",
                    protocol,
                )

    # Also load individual <test>.json files
    scope_pattern = os.path.join(scopes_dir, "*.json")
    for scope_path in sorted(glob.glob(scope_pattern)):
        basename = os.path.basename(scope_path)
        if basename == "_meta.json":
            continue
        test_name = basename.replace(".json", "")
        if test_name in result:
            continue  # Already loaded from _meta.json

        scope_data = _load_json(scope_path)
        if isinstance(scope_data, dict):
            try:
                result[test_name] = TestScope.from_dict(scope_data)
            except Exception:
                logger.warning(
                    "Corrupt scope file %s for protocol %s, skipping",
                    scope_path,
                    protocol,
                )

    return result
