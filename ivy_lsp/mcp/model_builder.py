"""Standalone model-building functions extracted from McpServerState.

These functions are pure in the sense that all dependencies are passed as
explicit arguments rather than read from ``self``.  ``McpServerState``
delegates to these after Task 10.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from dataclasses import replace
from typing import Any, Callable, Iterable, NamedTuple, Optional

from ivy_lsp.core.analysis.requirement_extractor import extract_requirements
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor, tier1_available
from ivy_lsp.core.semantic.summaries import (
    FileRecord,
    classify_degradation,
    emit_build_summary,
)
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.observability.core import timed_calls

logger = get_logger(__name__)

# Staleness statuses under which a cached offline index (semantic model OR
# requirement graph) may be served as-is. A provenance-valid pickle whose
# source files have all since changed (stale_major) must not be trusted
# just because it was built the "right" way -- both offline routes read
# this one constant so they can never drift apart on the threshold.
_ACCEPTABLE_STALENESS = ("fresh", "stale_minor")

# ``RequirementNode.extraction_tier`` in the numbering ``FileRecord`` shares
# with ``TieredExtractor``: 1 parser (AST), 2 lexer, 3 regex.
_EXTRACTION_TIER_NUMBER = {"ast": 1, "lexer": 2, "regex": 3}

# ``RequirementGraph.built_from``: the stored indexes' merge, or the light build
# this process makes from the sources when any protocol's stored index cannot
# be taken.
STORED_INDEXES = "stored_indexes"
LIGHT_BUILD = "light_build"


def _light_route_tier(reqs: list) -> int:
    """Return the tier the light route extracted *reqs* at.

    Only requirements carry the tier stamp, so a light pass that extracted no
    requirement has none to report and reads ``0``.

    Args:
        reqs: The requirements ``extract_requirements`` returned for one file.

    Returns:
        The lowest-fidelity tier among *reqs* (they share one per file), or
        ``0`` when *reqs* is empty.
    """
    return max((_EXTRACTION_TIER_NUMBER[r.extraction_tier] for r in reqs), default=0)


def _protocol_files(all_files: list[str], root: str, protocol_dir: str) -> list[str]:
    """The subset of *all_files* inside *protocol_dir*, relative to it.

    Filters a list the caller already has rather than asking for a fresh
    one. ``find_ivy_files_cached`` ignores the search root it is handed
    once its cache is warm and returns the workspace-wide list, so asking
    it for a single protocol's files would hand back every file in the
    workspace -- rebuilding everything while appearing to rebuild one
    protocol, which is precisely what this path exists to avoid.

    Args:
        all_files: Paths relative to *root*.
        root: Workspace root the paths are relative to.
        protocol_dir: Absolute path of the protocol directory.

    Returns:
        Paths relative to *protocol_dir*.
    """
    prefix = os.path.relpath(protocol_dir, root)
    if prefix in (".", ""):
        return list(all_files)
    prefix += os.sep
    return [
        os.path.relpath(os.path.join(root, f), protocol_dir)
        for f in all_files
        if f.startswith(prefix)
    ]


def _rebuild_protocol_model(
    protocol_dir: str,
    files: list[str],
    resolver: Any,
    exclude_paths: Iterable[str],
) -> Any:
    """Rebuild one protocol's semantic model from source.

    ``build_semantic_model`` scopes manifest discovery to the root it is
    given, so pointing it at a protocol directory yields that protocol's
    model and nothing else.

    Args:
        protocol_dir: Absolute path of the protocol directory.
        files: That protocol's .ivy files, relative to *protocol_dir*.
        resolver: Include resolver instance, or None.
        exclude_paths: Absolute paths of the folders the project excludes.

    Returns:
        A SemanticModel, or None when the build failed.
    """
    from ivy_lsp.core.semantic.model_builder import build_semantic_model

    return build_semantic_model(
        root=protocol_dir,
        find_files_fn=lambda _root: files,
        include_resolver=resolver.resolve if resolver is not None else None,
        exclude_paths=exclude_paths,
        holder="semantic_model",
    )


def _staleness_fault(status: str | None, reason: str | None) -> str | None:
    """Name a staleness status, with why the index is out of date when it is known."""
    return status if reason is None else f"{status}: {reason}"


def _manifest_fault(
    manifest: dict, staleness_status: str | None, reason: str | None
) -> str | None:
    """Say why a protocol's stored-index manifest cannot vouch for a model.

    Args:
        manifest: The protocol's manifest, as loaded or as read at start.
        staleness_status: That manifest's staleness status.
        reason: Why the index is out of date whatever its files say, or None.

    Returns:
        ``"version mismatch"`` when another ivy-lsp version built the index,
        the staleness status and its reason when it is outside
        ``_ACCEPTABLE_STALENESS``, and ``None`` when the manifest is usable.
    """
    from ivy_lsp import __version__

    # Version fingerprint: reject index built by different ivy-lsp
    manifest_version = manifest.get("builder_version")
    if manifest_version and manifest_version != __version__:
        return "version mismatch"
    if staleness_status not in _ACCEPTABLE_STALENESS:
        return _staleness_fault(staleness_status, reason)
    return None


def stored_index_faults(readings: Iterable[Any]) -> dict[str, str]:
    """Each protocol whose stored index cannot vouch for a start, and why.

    The start-time check, made from the manifests alone
    (:func:`~ivy_lsp.core.workspace.context.read_stored_manifests`): the load's
    own refusals (no stored index, an unreadable manifest, another format) and
    :func:`_manifest_fault` (another ``builder_version``, a staleness outside
    ``_ACCEPTABLE_STALENESS``).

    Args:
        readings: ``StoredManifest`` readings, one per protocol.

    Returns:
        Protocol name -> its fault; empty when every stored index can vouch.
    """
    faults: dict[str, str] = {}
    for stored in readings:
        fault = stored.refusal or _manifest_fault(
            stored.manifest, stored.staleness, stored.reason
        )
        if fault is not None:
            faults[stored.protocol] = fault
    return faults


def _index_can_vouch(protocol_dir: str, idx: Any, fault: str | None) -> bool:
    """Decide whether a rebuilt model may be written into a protocol's index.

    The manifest is what the next start reads to trust the pickle beside it,
    and a model-only write does not refresh it: it also vouches for the
    symbols, includes and requirements artefacts, which a model rebuild does
    not produce. So the write is sound in two cases only -- the manifest is
    usable as it stands and the pickle alone was missing, or there is no
    manifest and the writer bootstraps one from the sources the model was just
    built from. A model written under a stale manifest would be rejected at
    the next start, and served as fresh if the sources were ever reverted.

    Args:
        protocol_dir: Absolute path of the protocol directory.
        idx: The protocol's loaded ``ProtocolIndex``, or None when none was
            loaded.
        fault: :func:`_manifest_fault` of *idx*; ignored when *idx* is None.

    Returns:
        True if the rebuilt model may be persisted.
    """
    if idx is not None:
        return fault is None
    # No index was loaded. A manifest that exists anyway was never read, so it
    # vouches for nothing.
    return not os.path.isfile(os.path.join(protocol_dir, ".ivy-index", "manifest.json"))


def _cannot_be_read(errors: Iterable[OSError]) -> str:
    """Name the folders that could not be read, and what opens the closed ones."""
    from ivy_lsp.mcp.tools.record_reader import closed_fault

    # Folders below one closed folder share its entry.
    closed: dict[str, str] = {}
    others = []
    for error in errors:
        fault = closed_fault(error)
        if fault is None:
            others.append(f"{error.filename} cannot be read: {error.strerror}")
        else:
            what, remedy = fault
            closed[what] = remedy
    causes = "; ".join([*others, *closed])
    return ". ".join([causes, *dict.fromkeys(closed.values())])


def _merge_protocol_models(
    workspace_context: Any,
    root: str,
    resolver: Any,
    find_ivy_files_fn: Any,
    exclude_paths: Iterable[str],
    write_model_fn: Callable[[dict[str, Any]], None] | None,
    stored_index_load_error: str | None,
) -> Any:
    """Build the workspace model one protocol directory at a time.

    Each protocol contributes its own model: the one cached in its
    ``.ivy-index/`` when that is usable, otherwise one rebuilt from that
    directory's sources alone. Nothing is ever split out of a merged model, so
    what is written back for a protocol is what its own build produced.

    A protocol with no loaded index is rebuilt under one of four causes:
    ``no stored index``, ``stored index refused: <reason>``, ``the
    stored-index load failed: <error>`` or ``stored indexes not loaded``.

    Args:
        workspace_context: Loaded WorkspaceContext, or None.
        root: Workspace root directory.
        resolver: Include resolver instance, or None.
        find_ivy_files_fn: Callable used for cached file discovery.
        exclude_paths: Absolute paths of the folders the project excludes.
        write_model_fn: Optional callback given ``{protocol_dir: model}`` for
            the rebuilt protocols whose index can vouch for the new model.
        stored_index_load_error: The failure text of the stored-index load
            when it failed (so *workspace_context* is None), else None.

    Returns:
        The merged SemanticModel, or None when the workspace has to be built
        whole: it has no protocol directories, a protocol's rebuild failed, or
        nothing was loaded or built.
    """
    from ivy_lsp.core.semantic.model import SemanticModel
    from ivy_lsp.core.workspace.context import (
        NO_STORED_INDEX,
        protocol_directories,
        rebuild_advice,
        scan_for_ivy_sources,
    )

    proto_dirs = protocol_directories(root)
    if not proto_dirs:
        return None

    indexes: dict[str, Any] = {}
    refusals: dict[str, str] = {}
    # The cause of a protocol with no loaded index and no recorded refusal, and
    # why such a protocol, rebuilt under a manifest that was never read, is not
    # written. Neither predicts the next start: the manifest may well load then.
    if workspace_context is not None:
        # Read even when no index loaded: every manifest may have been refused.
        refusals = workspace_context.index_refusals
        if workspace_context.has_index():
            indexes = workspace_context.protocol_indexes
        unloaded = NO_STORED_INDEX
        unread_why = "the stored-index load did not read the manifest on disk"
    elif stored_index_load_error is not None:
        unloaded = f"the stored-index load failed: {stored_index_load_error}"
        unread_why = f"the stored-index load failed ({stored_index_load_error})"
    else:
        unloaded = "stored indexes not loaded"
        unread_why = "the stored indexes were not loaded"

    all_files = find_ivy_files_fn(root)
    merged = SemanticModel()
    loaded: list[str] = []
    rebuilt: list[str] = []
    unwritten: list[str] = []
    unread: list[str] = []
    to_write: dict[str, Any] = {}
    for proto_dir in proto_dirs:
        proto = os.path.basename(proto_dir)
        idx = indexes.get(proto)
        if idx is not None:
            fault = _manifest_fault(
                idx.manifest, idx.staleness.status, idx.staleness.reason
            )
        elif proto in refusals:
            fault = f"stored index refused: {refusals[proto]}"
        else:
            fault = unloaded
        if fault is None and idx.semantic_model is not None:
            merged.merge_from(idx.semantic_model.placed_in(proto_dir))
            loaded.append(proto)
            continue

        # Rebuild only what the cache could not supply, rather than
        # discarding a valid merge because one protocol of seven went stale.
        files = _protocol_files(all_files, root, proto_dir)
        if not files:
            # A protocol with no sources contributes nothing; it is not a
            # failure (`patterns` is permanently empty). One whose sources
            # the finder returned none of is absent from the model, and reads
            # exactly like the empty case unless it is said out loud.
            found, scan_errors = scan_for_ivy_sources(proto_dir)
            if found:
                logger.warning(
                    "Protocol %s has .ivy sources but file discovery returned "
                    "none of them; it is absent from the semantic model",
                    proto,
                )
            elif scan_errors:
                logger.warning(
                    "Protocol %s is absent from the semantic model: %s",
                    proto,
                    _cannot_be_read(scan_errors),
                )
            continue
        sub_model = _rebuild_protocol_model(proto_dir, files, resolver, exclude_paths)
        if sub_model is None:
            logger.info(
                "Rebuild failed for protocol %s, falling back to full build", proto
            )
            return None
        # Served by the files' real paths, as a stored model is.
        merged.merge_from(sub_model.placed_in(proto_dir))
        rebuilt.append(f"{proto}({fault or 'no model'})")
        if _index_can_vouch(proto_dir, idx, fault):
            to_write[proto_dir] = sub_model
        elif idx is None and proto not in refusals:
            unread.append(proto)
        else:
            advice = rebuild_advice(proto_dir, root)
            unwritten.append(f"{proto} ({advice})" if advice else proto)

    # Files under no protocol directory belong to no index: built as one more
    # model so the workspace model stays whole, and never written.
    prefixes = tuple(os.path.relpath(d, root) + os.sep for d in proto_dirs)
    outside = [f for f in all_files if not f.startswith(prefixes)]
    if outside:
        extra = _rebuild_protocol_model(root, outside, resolver, exclude_paths)
        if extra is None:
            return None
        merged.merge_from(extra.placed_in(root))
        rebuilt.append(f"{len(outside)} file(s) outside every protocol")

    if merged.node_count() == 0:
        return None

    logger.info(
        "Loaded semantic model from offline index: %d nodes from %s%s",
        merged.node_count(),
        ", ".join(loaded) or "no protocol",
        f" (rebuilt {', '.join(rebuilt)})" if rebuilt else "",
    )
    if unwritten:
        logger.info(
            "Rebuilt in memory only, and again at every start until re-indexed: %s.",
            ", ".join(unwritten),
        )
    if unread:
        logger.info(
            "Rebuilt in memory only, because %s: %s.", unread_why, ", ".join(unread)
        )
    # Persist so the rebuilt protocols load from cache next time.
    if to_write and write_model_fn is not None:
        write_model_fn(to_write)
    return merged


@timed_calls("build_mcp_model", phase="model", channel="mcp")
def build_mcp_model(
    workspace_context: Any,
    root: str,
    exclude_dirs: Iterable[str],
    resolver: Any,
    find_ivy_files_fn: Any,
    *,
    write_model_fn: Callable[[dict[str, Any]], None] | None = None,
    stored_index_load_error: str | None = None,
) -> Any:
    """Build a lightweight semantic model from workspace files.

    Tries two strategies in order:
    1. One protocol directory at a time (:func:`_merge_protocol_models`):
       each protocol's model is loaded from its ``.ivy-index/`` when usable
       and rebuilt from that protocol's sources otherwise
    2. Full rebuild of the whole workspace via TieredExtractor

    Args:
        workspace_context: Loaded WorkspaceContext, or None.
        root: Workspace root directory.
        exclude_dirs: Workspace-relative folders the project excludes; the
            search for requirement manifests leaves them out.
        resolver: Include resolver instance, or None. With none, the model's
            files are recorded ``not_attempted`` / ``resolver_unavailable``.
        find_ivy_files_fn: Callable used for cached file discovery.
        write_model_fn: Optional callback ``(models) -> None`` given
            ``{protocol_dir: model}`` for the protocols strategy 1 rebuilt and
            whose index can vouch for the new model, so the caller can persist
            each one in its own ``.ivy-index/``. Never called with a
            whole-workspace model.
        stored_index_load_error: The failure text of the stored-index load
            when it failed (so *workspace_context* is None), else None; strategy
            1 names it as the cause of each protocol it rebuilds.

    Returns:
        A SemanticModel instance, or None if the build failed entirely.
    """
    # A protocol's model is built from its own directory, so the folders are named
    # in full.
    exclude_paths = [os.path.join(root, p) for p in exclude_dirs if p]

    # --- Strategy 1: Merge per-protocol models, cached or rebuilt ---
    try:
        merged = _merge_protocol_models(
            workspace_context,
            root,
            resolver,
            find_ivy_files_fn,
            exclude_paths,
            write_model_fn,
            stored_index_load_error,
        )
        if merged is not None:
            return merged
    except Exception:
        logger.warning(
            "Per-protocol model build failed, falling back to full build",
            exc_info=True,
        )

    # --- Strategy 2: Full rebuild from scratch ---
    from ivy_lsp.core.semantic.model_builder import build_semantic_model

    # Written to no .ivy-index/: a whole-workspace model belongs to no one
    # protocol, and putting it in each of them is what per-protocol storage ended.
    model = build_semantic_model(
        root=root,
        find_files_fn=find_ivy_files_fn,
        include_resolver=resolver.resolve if resolver is not None else None,
        exclude_paths=exclude_paths,
        holder="semantic_model",
    )
    return None if model is None else model.placed_in(root)


def _offline_graph_is_acceptable(
    manifest: dict, tier1_here: Callable[[], bool], staleness_status: str
) -> bool:
    """Decide whether a cached offline requirement graph may be reused.

    This is a provenance check, not a per-node inspection: it asks how the
    index *was built*, never what tier any individual requirement carries.
    Per-node inspection would reject any pickle with one timed-out file and
    force a live rebuild that hits the very same timeout -- the rule has to
    be policy (was this index built at Tier 1?) AND capability (can this
    process even do better right now?), combined with OR. Staleness is a
    separate, independent gate: a pickle can be provenance-valid and still
    describe source files that have since changed, so it is ANDed on top
    rather than folded into the OR above.

    Args:
        manifest: The offline index's manifest.json content.
        tier1_here: Probes whether this process can itself run Tier 1
            (``tier1_available``); called only for a graph not built at Tier 1,
            since the probe imports Ivy's parser.
        staleness_status: The protocol index's ``staleness.status``
            (``"fresh"`` | ``"stale_minor"`` | ``"stale_major"`` | ``"empty"``).

    Returns:
        True if the cached graph should be used as-is.
    """
    if staleness_status not in _ACCEPTABLE_STALENESS:
        return False

    from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION, TIER_AST

    built_at_tier1 = (
        manifest.get("version") == INDEX_FORMAT_VERSION
        and manifest.get("default_parse_tier") == TIER_AST
        and manifest.get("tier1_available") is True
    )
    return built_at_tier1 or not tier1_here()


class StoredGraphMerge(NamedTuple):
    """Every protocol's stored requirement graph merged into one, or why not.

    Attributes:
        graph: The merged graph, or None when a protocol's stored graph is
            missing or may not be reused (``skipped`` names each), or when no
            protocol index was given. A protocol whose folder cannot be read keeps
            no graph back: its own ``skipped_protocols`` names it.
        used: The protocols whose stored graph was merged, in load order.
        skipped: Each protocol whose stored graph is not taken, as
            ``name(reason)``. The reason of one with no loaded index also names
            the calls that build it, or the folder that cannot be read.
        skipped_protocols: The name alone of each entry of ``skipped``, in the
            same order: a folder's name may itself hold a ``(``.
    """

    graph: Optional[Any]
    used: list[str]
    skipped: list[str]
    skipped_protocols: tuple[str, ...]


def merge_stored_requirement_graphs(
    protocol_indexes: dict[str, Any], root: str, tier1_here: Callable[[], bool]
) -> StoredGraphMerge:
    """Merge every protocol's stored requirement graph, all readable ones or none.

    The rule both routes read a stored graph by: the stdio process when it
    builds its graph from the stored indexes, and a Language Server when it
    starts from them. Each stored graph is first remapped, in place, to its
    protocol's directory. A protocol below *root* that has ``.ivy`` sources and
    no loaded index, because none was built or the load refused it, is skipped
    like one whose index is out of date: the caller then reads it live. One whose
    folder cannot be read, so that nothing says whether it has sources, is skipped
    with a warning and keeps the other protocols' graph: a live reading could not
    open the folder either. One in which a build finds no file
    (:meth:`IndexBuilder.finds_sources`) is not skipped, as no call could ever give
    it an index, unless the workspace cannot be detected: then every protocol with
    sources and no loaded index is skipped.

    Args:
        protocol_indexes: Protocol name -> loaded protocol index; a copy is
            read, so a load still adding protocols changes nothing here.
        root: The workspace root the merged graph is rooted at.
        tier1_here: Probes whether this process can run Tier 1 itself
            (``tier1_available``), for :func:`_offline_graph_is_acceptable`.

    Returns:
        The merge, with the protocols used and skipped; a merged graph is marked
        ``built_from`` :data:`STORED_INDEXES`, and its ``skipped_protocols`` names
        each protocol whose folder cannot be read.
    """
    from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
    from ivy_lsp.core.workspace.context import (
        NO_STORED_INDEX,
        protocol_directories,
        scan_for_ivy_sources,
        stored_index_dir,
    )
    from ivy_lsp.core.workspace.detection import detect_ivy_workspace
    from ivy_lsp.lsp.index_builder import (
        INDEX_FORMAT_VERSION,
        IndexBuilder,
        rebuild_calls,
    )

    # Merge every protocol, never just the first. Returning one
    # protocol's graph as the workspace's made the other six
    # invisible: their requirements answered "absent" exactly as a
    # genuinely missing requirement does.
    merged = ScopedRequirementModel(root)
    used: list[str] = []
    reasons: dict[str, str] = {}
    loaded = dict(protocol_indexes)
    for proto, idx in loaded.items():
        if idx.requirement_graph is None:
            reasons[proto] = "no graph"
            continue
        status = idx.staleness.status
        if not _offline_graph_is_acceptable(idx.manifest, tier1_here, status):
            reasons[proto] = (
                _staleness_fault(status, idx.staleness.reason)
                if status not in _ACCEPTABLE_STALENESS
                else f"not a Tier 1 index of format {INDEX_FORMAT_VERSION}"
            )
            continue
        # IndexBuilder._build_models stores relative file/id on every node;
        # the live route always builds with abs_path. Remap so file-scoped
        # queries (remove_file, get_scoped_requirements, ...) work
        # identically whichever route the graph came from. Idempotent, so
        # safe even if already remapped.
        idx.requirement_graph.remap_paths(os.path.dirname(idx.index_dir))
        merged.merge_from(idx.requirement_graph)
        used.append(proto)

    unloaded = []
    closed: dict[str, str] = {}
    for protocol_dir in protocol_directories(root):
        if os.path.basename(protocol_dir) in loaded:
            continue
        found, scan_errors = scan_for_ivy_sources(protocol_dir)
        if found or scan_errors:
            unloaded.append(protocol_dir)
        if scan_errors and not found:
            closed[os.path.basename(protocol_dir)] = _cannot_be_read(scan_errors)
    if unloaded:
        try:
            # The builder that ivy_index would run.
            builder = IndexBuilder(root, detect_ivy_workspace(root))
        except Exception as exc:
            logger.warning(
                "Cannot detect the workspace at %s, so every protocol with .ivy "
                "sources and no loaded index is skipped: %r",
                root,
                exc,
            )
        else:
            unloaded = [folder for folder in unloaded if builder.finds_sources(folder)]
    for protocol_dir in unloaded:
        proto = os.path.basename(protocol_dir)
        if proto in closed:
            reasons[proto] = closed[proto]
            logger.warning(
                "Protocol %s is absent from the requirement graph: %s",
                proto,
                closed[proto],
            )
            continue
        reason = (
            NO_STORED_INDEX
            if stored_index_dir(root, proto) is None
            else "stored index not loaded"
        )
        reasons[proto] = f"{reason}; build it with {rebuild_calls(proto)}"

    # All protocols or none. A graph missing whole protocols cannot be
    # told apart from one whose requirements genuinely do not exist, so a
    # silent partial is worse than building the graph another way. No other way
    # reads a closed folder, so the graph names its protocol instead.
    graph = None
    if used and reasons.keys() <= closed.keys():
        merged.built_from = STORED_INDEXES
        merged.skipped_protocols = tuple(reasons)
        graph = merged
    skipped = [f"{proto}({reason})" for proto, reason in reasons.items()]
    return StoredGraphMerge(graph, used, skipped, tuple(reasons))


def _load_manifests_and_wire_coverage(
    graph: Any, root: str, exclude_dirs: Iterable[str]
) -> None:
    """Load the RFC requirement manifests into *graph* and wire COVERS edges.

    Both routes of :func:`build_requirement_graph` call this once: a stored
    graph holds no RFC entry, so its merge needs the step as much as a live
    build does. A manifest that cannot be read is left out with a warning. Every
    manifest is read before *graph* changes: an error in the reading leaves *graph*
    as it was, never with entries but no edges.

    Args:
        graph: The requirement graph to add the RFC entries and edges to.
        root: The workspace root the manifests are searched under.
        exclude_dirs: Workspace-relative folders the search leaves out.
    """
    try:
        from ivy_lsp.core.semantic.rfc_annotations import (
            find_manifests,
            load_requirement_manifest,
        )

        rfc_reqs = [
            rfc_req
            for manifest_path in find_manifests(root, exclude_paths=exclude_dirs)
            for rfc_req in load_requirement_manifest(manifest_path).values()
        ]
        for rfc_req in rfc_reqs:
            graph.add_rfc_requirement(rfc_req)

        if graph.rfc_requirements:
            graph.wire_coverage_edges()
        logger.info(
            "Requirement graph: %d RFC requirements loaded from manifests",
            len(graph.rfc_requirements),
        )
    except ImportError:
        logger.debug("rfc_annotations unavailable; skipping manifest loading")


@timed_calls("build_requirement_graph", phase="graph", channel="mcp")
def build_requirement_graph(
    root: str,
    ivy_files: list[str],
    resolver: Any,
    include_paths: list[str],
    exclude_dirs: Iterable[str],
    *,
    workspace_context: Any = None,
    find_ivy_files_cached_fn: Any = None,
    populate_semantic_model_fn: Callable[[Any], None] | None = None,
    file_records: list[FileRecord] | None = None,
) -> Any:
    """Build a RequirementGraph from workspace .ivy files.

    Tries the offline index first (per-protocol requirement graphs
    from .ivy-index/), then falls back to a full build using the
    light-mode extractor.

    Args:
        root: Workspace root directory.
        ivy_files: Pre-discovered list of .ivy file paths (relative to root).
        resolver: Include resolver instance, or None. With none, tier 1 is
            not attempted: every file is recorded ``not_attempted`` /
            ``resolver_unavailable`` and served by the light extraction.
        include_paths: Workspace-relative folders the discovery of the files was
            limited to, empty for the whole root. The build only writes them to
            its log.
        exclude_dirs: Workspace-relative folders the project excludes; the
            search for requirement manifests leaves them out.
        workspace_context: Loaded WorkspaceContext, or None.
        find_ivy_files_cached_fn: Callable for cached file discovery; used
            instead of *ivy_files* when provided (matches original behaviour).
        populate_semantic_model_fn: Optional callback ``(graph) -> None``
            called after a successful build to mirror graph data into the
            SemanticModel.
        file_records: Collector for the live build's per-file degradation
            records, one per discovered file; the offline route adds none.
            Held in memory only: nothing here persists them.

    Returns:
        A RequirementGraph instance, or None if the build failed. The light
        build's graph is marked ``built_from`` :data:`LIGHT_BUILD`, its
        ``skipped_protocols`` naming the protocols the merge skipped.
    """
    # The capability probe imports Ivy's parser, so it runs only where its answer
    # is read: by the merge, for a stored graph not built at Tier 1, and before
    # the live route, which may parse.

    # The protocols the merge skipped, by name, for the light build's mark.
    skipped_protocols: tuple[str, ...] = ()

    # Try offline index before doing the expensive build
    try:
        # Asked with no index loaded too: it names each protocol, and why.
        if workspace_context is not None:
            merge = merge_stored_requirement_graphs(
                workspace_context.protocol_indexes, root, tier1_available
            )
            if merge.graph is not None:
                logger.info(
                    "Loaded requirement graph from offline index: "
                    "%d requirements from %s",
                    len(merge.graph.requirements),
                    ", ".join(merge.used),
                )
                # A live build would meet the same error, so the stored graph
                # is served without RFC entries rather than thrown away.
                try:
                    _load_manifests_and_wire_coverage(merge.graph, root, exclude_dirs)
                except Exception:
                    logger.warning(
                        "RFC manifests could not be loaded; the stored "
                        "requirement graph is served without them",
                        exc_info=True,
                    )
                return merge.graph
            if merge.skipped:
                logger.info(
                    "Offline requirement graphs incomplete, falling back to "
                    "full build (skipped: %s)",
                    ", ".join(merge.skipped),
                )
                # The names alone; the reasons stay in the line above.
                skipped_protocols = merge.skipped_protocols
    except Exception:
        logger.warning(
            "Offline index lookup failed for requirement graph",
            exc_info=True,
        )

    try:
        from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
        from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols

        t0 = time.monotonic()
        graph = RequirementGraph(root)
        # Every file's rows, which name the graph's actions and state variables.
        symbols: list[IvySymbol] = []
        # Reads the rows of a file with no tree.
        light = TieredExtractor(skip_tier1=True)

        # Tier 1 resolves every include through the layer-aware resolver, as
        # build_mcp_model does, so the graph and the symbol model load the
        # same files. With no resolver there is nothing to resolve them with:
        # tier 1 is not attempted, rather than guessing by basename across
        # protocol boundaries.
        tier1_here = tier1_available()
        parser_wrapper = None
        if tier1_here and resolver is not None:
            parser_wrapper = IvyParserWrapper(
                resolve_callback=resolver.resolve,
                stdlib_resolve_callback=getattr(resolver, "resolve_stdlib", None),
            )
        elif tier1_here:
            # The build's one summary counts records by cause, so it names
            # not_attempted but not this detail.
            logger.warning(
                "Requirement graph: no include resolver (resolver_unavailable); "
                "tier 1 was not attempted for any file"
            )
        skip_detail = "parser_unavailable" if not tier1_here else "resolver_unavailable"

        discovered = (
            find_ivy_files_cached_fn(root)
            if find_ivy_files_cached_fn is not None
            else ivy_files
        )
        logger.info(
            "Requirement graph: discovered %d .ivy files "
            "(root=%s, include_paths=%s)",
            len(discovered),
            root,
            include_paths or "(all)",
        )
        if not discovered:
            logger.warning(
                "Requirement graph: no .ivy files found — graph will be empty. "
                "Check workspace root and include_paths."
            )
            return None

        files_scanned = 0
        # A parse that *returns* success=False degrades this file to the light
        # tier just as surely as one that raises, and a per-file WARNING for
        # each would be thousands of lines.  Every file gets one record
        # instead; the build's one summary counts them by cause, so a
        # systemic include-resolution fault is visible at WARNING without
        # drowning the log.
        records: list[FileRecord] = []
        for rel_path in discovered:
            # The stored graph and the semantic model name a file so too.
            abs_path = os.path.realpath(os.path.join(root, rel_path))
            try:
                with open(abs_path, encoding="utf-8", errors="replace") as f:
                    source = f.read()
            except OSError as exc:
                logger.warning("Skipping unreadable file %s: %s", rel_path, exc)
                records.append(classify_degradation(rel_path, 0, exc=exc))
                continue

            files_scanned += 1

            ast = None
            if parser_wrapper is None:
                record = FileRecord(rel_path, 0, "not_attempted", skip_detail)
            else:
                # Nothing may escape from the parse step: TimeoutError (lock
                # contention), RuntimeError (Z3/ivy missing), or anything
                # else falls back to the light-mode tier for this one file
                # rather than aborting the whole build.
                try:
                    pr = parser_wrapper.parse(
                        source, filename=abs_path, holder="requirement_graph"
                    )
                    if pr.success:
                        if pr.ast is not None:
                            rows = ast_to_symbols(pr.ast, abs_path, source)
                        ast = pr.ast
                        record = FileRecord(rel_path, 1, None, "")
                    else:
                        record = classify_degradation(rel_path, 0, errors=pr.errors)
                except Exception as exc:
                    # Lock contention here is a real quality degradation: the
                    # MCP server runs both LazyAsyncBuilders (semantic model +
                    # requirement graph) through the same process-global parser
                    # lock (server.py).  It must be visible without debug
                    # logging, and it is: the file's record reaches the build's
                    # WARNING summary, counted by cause.  So the per-file line
                    # is DEBUG, where it used to be a WARNING of its own.
                    logger.debug("Parse raised for %s", rel_path, exc_info=True)
                    record = classify_degradation(rel_path, 0, exc=exc)
                    ast = None

            if ast is None:
                rows = light.extract(source, abs_path).symbols
            reqs, writes = extract_requirements(source, abs_path, ast=ast)
            if record.cause is not None:
                # The light route served this file: record the tier it really
                # extracted at, not 0.
                record = replace(record, tier=_light_route_tier(reqs))
            records.append(record)
            symbols.extend(rows)

            # Bulk-add requirements + CONSTRAINS edges for this file
            graph.add_file_requirements(abs_path, reqs, writes)

        t1 = time.monotonic()
        emit_build_summary(
            logger,
            phase="graph_build",
            builder="Requirement graph",
            records=records,
            duration_s=t1 - t0,
        )
        if file_records is not None:
            file_records.extend(records)
        # Requirements per extraction tier, not files per parse tier: the
        # summary above does not carry it.
        tier_counts = Counter(r.extraction_tier for r in graph.requirements.values())
        logger.info("Requirement graph: extraction tiers — %s", dict(tier_counts))

        graph.wire_symbols(symbols)

        t2 = time.monotonic()
        logger.info(
            "Requirement graph: edge wiring done — %d vars in %.1fs",
            len(graph.state_vars),
            t2 - t1,
        )

        _load_manifests_and_wire_coverage(graph, root, exclude_dirs)

        t3 = time.monotonic()
        total = len(graph.requirements) + len(graph.actions) + len(graph.state_vars)
        logger.info(
            "Built requirement graph in %.1fs: %d requirements, %d actions, "
            "%d state vars, %d edges "
            "(indexing=%.1fs, wiring=%.1fs, manifests=%.1fs)",
            t3 - t0,
            len(graph.requirements),
            len(graph.actions),
            len(graph.state_vars),
            len(graph.edges),
            t1 - t0,
            t2 - t1,
            t3 - t2,
        )

        # --- Populate SemanticModel with the same data (sync bridge) ---
        if populate_semantic_model_fn is not None:
            populate_semantic_model_fn(graph)

        if total == 0:
            logger.warning(
                "Requirement graph built but empty: %d files scanned, "
                "0 requirements/actions/vars extracted. "
                "Files may lack monitors or RFC annotations.",
                files_scanned,
            )
            return None
        graph.built_from = LIGHT_BUILD
        graph.skipped_protocols = skipped_protocols
        return graph
    except ImportError as exc:
        logger.warning("Requirement graph build failed (missing dependency): %s", exc)
        return None
    except Exception:
        logger.warning(
            "Failed to build requirement graph",
            exc_info=True,
        )
        return None


def write_protocol_models(
    root: str,
    models: dict[str, Any],
    find_ivy_files_fn: Any,
) -> None:
    """Write each protocol's own SemanticModel into its ``.ivy-index/``.

    *models* maps a protocol directory to the model built from that directory
    alone, so no index ever holds another protocol's nodes. The caller passes
    a protocol only when its index can vouch for the model
    (:func:`_index_can_vouch`): an existing manifest is never rewritten here,
    and one is bootstrapped only where none exists. What is written is the
    model's relative copy (``SemanticModel.relative_to``): the caller's merged
    model shares the model's own nodes, so they keep their paths.

    The model goes through :func:`write_locked_pickle` (lock-guarded) and
    ``manifest.json`` / ``.gitignore`` through :func:`write_atomic`, so every
    write here is a temp-file-plus-rename.
    Bootstraps the index directories if they don't exist yet — this
    breaks the original deadlock where ``_write_model_to_index`` required
    pre-existing ``.ivy-index/`` dirs that only ``WorkspaceContext.load()``
    created (which in turn required ``manifest.json`` to exist).

    Where a manifest already exists, the pickle is written beside it, and the
    next ``WorkspaceContext.load()`` reads it only when that manifest records
    the engine's ``INDEX_FORMAT_VERSION``. The stub manifest this function
    bootstraps records version 1, which is not that format: the load refuses
    it, so a protocol whose manifest this function bootstraps is not loaded
    from its pickle on later starts. ``IndexBuilder.check_status()`` reads the
    stub as ``stale_major``, so an ``ivy_index`` build of all protocols
    replaces it with a full index.

    Args:
        root: Workspace root directory.
        models: ``{protocol_dir: SemanticModel}``, one entry per protocol to
            persist.
        find_ivy_files_fn: Callable ``(dir) -> list[str]`` used to enumerate
            .ivy files within each protocol directory for manifest generation.
    """
    import hashlib
    import json as _json

    from ivy_lsp import __version__
    from ivy_lsp.infra.utils.serialization import write_atomic, write_locked_pickle

    if not models:
        return

    try:
        # find_ivy_files() honours workspace-relative include_paths and returns
        # paths relative to the root it is handed, so it must be called once
        # with the workspace root and the results bucketed per protocol.
        # Calling it per protocol directory resolves every include_path against
        # the wrong base and yields nothing.
        try:
            discovered = [
                os.path.normpath(os.path.join(root, p)) for p in find_ivy_files_fn(root)
            ]
        except OSError:
            logger.debug("File discovery failed during index bootstrap", exc_info=True)
            discovered = []

        written: list[str] = []
        for proto_dir, model in models.items():
            proto = os.path.basename(proto_dir)
            index_dir = os.path.join(proto_dir, ".ivy-index")
            manifest_path = os.path.join(index_dir, "manifest.json")
            has_manifest = os.path.exists(manifest_path)

            # Build manifest.json with file mtimes for staleness tracking
            files_meta: dict[str, dict] = {}
            if not has_manifest:
                prefix = os.path.normpath(proto_dir) + os.sep
                for ivy_path in discovered:
                    if not ivy_path.startswith(prefix):
                        continue
                    try:
                        stat = os.stat(ivy_path)
                        with open(ivy_path, "rb") as fh:
                            sha = hashlib.sha256(fh.read()).hexdigest()
                        files_meta[os.path.relpath(ivy_path, proto_dir)] = {
                            "mtime": stat.st_mtime,
                            "size": stat.st_size,
                            "sha256": sha,
                        }
                    except OSError:
                        continue
                # An empty file map is never worth writing, and a pickle with
                # no manifest beside it is never loaded.
                if not files_meta:
                    logger.debug(
                        "No .ivy files discovered under %s; nothing written", proto
                    )
                    continue

            os.makedirs(index_dir, exist_ok=True)

            # Write .gitignore to prevent pickle commits
            gitignore_path = os.path.join(index_dir, ".gitignore")
            if not os.path.isfile(gitignore_path):
                try:
                    write_atomic(gitignore_path, "*\n")
                except OSError:
                    logger.warning("Failed to write %s", gitignore_path, exc_info=True)

            # This is a bootstrap, not a rebuild: an IndexBuilder manifest is
            # always richer (the engine's INDEX_FORMAT_VERSION, per-file parse
            # tiers) and replacing it with this stub both destroys the index
            # and downgrades the format version, which invalidates every
            # cached entry.
            if has_manifest:
                logger.debug(
                    "manifest.json already exists for %s; not overwriting", proto
                )
            else:
                manifest = {
                    "version": 1,
                    "protocol": proto,
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "builder_version": __version__,
                    "files": files_meta,
                }
                try:
                    write_atomic(manifest_path, _json.dumps(manifest, indent=2))
                    logger.info(
                        "Wrote manifest.json for %s (%d files)", proto, len(files_meta)
                    )
                except OSError:
                    logger.warning(
                        "Failed to write manifest for %s", proto, exc_info=True
                    )

            # Write semantic model pickle
            if write_locked_pickle(
                index_dir,
                "semantic_model.pickle.gz",
                model.relative_to(proto_dir),
                logger,
            ):
                written.append(proto)

        if written:
            logger.info(
                "[INDEX-BOOTSTRAP] Persisted the semantic model of %d protocol(s) "
                "to .ivy-index/, each its own: %s",
                len(written),
                ", ".join(written),
            )
    except Exception:
        logger.warning("Failed to write model to .ivy-index/", exc_info=True)
