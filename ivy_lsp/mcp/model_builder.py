"""Standalone model-building functions extracted from McpServerState.

These functions are pure in the sense that all dependencies are passed as
explicit arguments rather than read from ``self``.  ``McpServerState``
delegates to these after Task 10.
"""

from __future__ import annotations

import logging
import os
import time
from collections import Counter
from dataclasses import replace
from typing import Any, Callable

from ivy_lsp.core.analysis.requirement_extractor import extract_requirements
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.tiered_extractor import tier1_available
from ivy_lsp.core.semantic.summaries import (
    FileRecord,
    classify_degradation,
    emit_build_summary,
)
from ivy_lsp.infra.utils.name_utils import get_last_component

logger = logging.getLogger(__name__)

# Matches the index builder's default (index_builder.py's parser_timeout);
# bounds how long one file's parse can block a lazy build whose callers
# wait up to 15s for get_or_wait().
_PARSE_LOCK_TIMEOUT_S = 5.0

# Staleness statuses under which a cached offline index (semantic model OR
# requirement graph) may be served as-is. A provenance-valid pickle whose
# source files have all since changed (stale_major) must not be trusted
# just because it was built the "right" way -- both offline routes read
# this one constant so they can never drift apart on the threshold.
_ACCEPTABLE_STALENESS = ("fresh", "stale_minor")

# ``RequirementNode.extraction_tier`` in the numbering ``FileRecord`` shares
# with ``TieredExtractor``: 1 parser (AST), 2 lexer, 3 regex.
_EXTRACTION_TIER_NUMBER = {"ast": 1, "lexer": 2, "regex": 3}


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
    resolve_callback: Any,
    stdlib_modules: frozenset[str],
) -> Any:
    """Rebuild one protocol's semantic model from source.

    ``build_semantic_model`` scopes manifest discovery to the root it is
    given, so pointing it at a protocol directory yields that protocol's
    model and nothing else.

    Args:
        protocol_dir: Absolute path of the protocol directory.
        files: That protocol's .ivy files, relative to *protocol_dir*.
        resolver: Include resolver instance, or None.
        resolve_callback: Fallback resolve callable when *resolver* is None.
        stdlib_modules: Known stdlib module names.

    Returns:
        A SemanticModel, or None when the build failed.
    """
    from ivy_lsp.core.semantic.model_builder import build_semantic_model

    return build_semantic_model(
        root=protocol_dir,
        find_files_fn=lambda _root: files,
        include_resolver=(resolver.resolve if resolver else resolve_callback),
        stdlib_modules=stdlib_modules,
    )


def build_mcp_model(
    workspace_context: Any,
    root: str,
    include_paths: list[str],
    exclude_dirs: frozenset[str],
    resolver: Any,
    find_ivy_files_fn: Any,
    *,
    resolve_callback: Any = None,
    stdlib_modules: frozenset[str] = frozenset(),
    write_model_fn: Callable[[Any], None] | None = None,
) -> Any:
    """Build a lightweight semantic model from workspace files.

    Tries two strategies in order:
    1. Offline index merge (per-protocol models from .ivy-index/)
    2. Full rebuild via TieredExtractor

    After a successful build, calls *write_model_fn* (if provided) so the
    caller can persist the model back to .ivy-index/.

    Args:
        workspace_context: Loaded WorkspaceContext, or None.
        root: Workspace root directory.
        include_paths: Extra include paths for the resolver.
        exclude_dirs: Directory names to exclude when scanning.
        resolver: Include resolver instance, or None.
        find_ivy_files_fn: Callable used for cached file discovery.
        resolve_callback: Fallback resolve callable when *resolver* is None.
        stdlib_modules: Set of known stdlib module names.
        write_model_fn: Optional callback ``(model) -> None`` called after a
            successful full rebuild so the caller can persist the model.

    Returns:
        A SemanticModel instance, or None if the build failed entirely.
    """
    # --- Strategy 1: Merge per-protocol models from offline index ---
    try:
        if workspace_context is not None and workspace_context.has_index():
            from ivy_lsp import __version__
            from ivy_lsp.core.semantic.model import SemanticModel

            merged = SemanticModel()
            used_protos: list[str] = []
            skipped_protos: list[str] = []
            stale: list[tuple[str, str]] = []  # (protocol, protocol_dir)
            for proto, idx in workspace_context.protocol_indexes.items():
                # Version fingerprint: reject index built by different ivy-lsp
                manifest_version = idx.manifest.get("builder_version")
                reason = None
                if manifest_version and manifest_version != __version__:
                    reason = "version mismatch"
                elif idx.semantic_model is None:
                    reason = "no model"
                elif idx.staleness.status not in _ACCEPTABLE_STALENESS:
                    reason = idx.staleness.status
                if reason is not None:
                    skipped_protos.append(f"{proto}({reason})")
                    # Every reason means "the cache is unusable", never "the
                    # source is unusable", so each one is rebuildable.
                    stale.append((proto, os.path.dirname(idx.index_dir)))
                    continue
                merged.merge_from(idx.semantic_model)
                used_protos.append(proto)

            # Rebuild only what the cache could not supply, rather than
            # discarding a valid merge because one protocol of seven went
            # stale. Requires something worth keeping: with nothing usable
            # this is just a full rebuild spelled the long way.
            rebuilt: list[str] = []
            failed: list[str] = []
            if stale and used_protos:
                all_files = find_ivy_files_fn(root)
                for proto, proto_dir in stale:
                    files = _protocol_files(all_files, root, proto_dir)
                    if not files:
                        # A protocol with no sources contributes nothing; it
                        # is not a failure (`patterns` is permanently empty).
                        continue
                    sub_model = _rebuild_protocol_model(
                        proto_dir,
                        files,
                        resolver,
                        resolve_callback,
                        stdlib_modules,
                    )
                    if sub_model is None:
                        failed.append(proto)
                        continue
                    merged.merge_from(sub_model)
                    rebuilt.append(proto)

            if used_protos and merged.node_count() > 0 and not failed:
                logger.info(
                    "Loaded semantic model from offline index: %d nodes " "from %s%s",
                    merged.node_count(),
                    ", ".join(used_protos),
                    f" (rebuilt {', '.join(rebuilt)})" if rebuilt else "",
                )
                # Persist so the rebuilt protocols load from cache next
                # time; write_model_to_index splits per protocol already.
                if rebuilt and write_model_fn is not None:
                    write_model_fn(merged)
                return merged
            if skipped_protos:
                logger.info(
                    "Offline index incomplete, falling back to full build "
                    "(skipped: %s%s)",
                    ", ".join(skipped_protos),
                    f"; rebuild failed for {', '.join(failed)}" if failed else "",
                )
    except Exception:
        logger.debug(
            "Offline index merge failed, falling back to full build",
            exc_info=True,
        )

    # --- Strategy 2: Full rebuild from scratch ---
    from ivy_lsp.core.semantic.model_builder import build_semantic_model

    model = build_semantic_model(
        root=root,
        find_files_fn=find_ivy_files_fn,
        include_resolver=(resolver.resolve if resolver else resolve_callback),
        stdlib_modules=stdlib_modules,
    )

    # Write rebuilt model to .ivy-index/ so next startup uses Strategy 1
    if model is not None and write_model_fn is not None:
        write_model_fn(model)

    return model


def _offline_graph_is_acceptable(
    manifest: dict, tier1_here: bool, staleness_status: str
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
        tier1_here: Whether this MCP process can itself run Tier 1
            (``tier1_available()``).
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
    return built_at_tier1 or not tier1_here


def build_requirement_graph(
    root: str,
    ivy_files: list[str],
    resolver: Any,
    include_paths: list[str],
    exclude_dirs: frozenset[str],
    enrichment_adapter: Any = None,
    *,
    workspace_context: Any = None,
    find_ivy_files_cached_fn: Any = None,
    populate_semantic_model_fn: Callable[[Any], None] | None = None,
    resolve_callback: Callable[..., Any] | None = None,
    file_records: list[FileRecord] | None = None,
) -> Any:
    """Build a RequirementGraph from workspace .ivy files.

    Tries the offline index first (per-protocol requirement graphs
    from .ivy-index/), then falls back to a full build using the
    light-mode extractor.

    Args:
        root: Workspace root directory.
        ivy_files: Pre-discovered list of .ivy file paths (relative to root).
        resolver: Include resolver instance, or None.
        include_paths: Extra include paths for the resolver.
        exclude_dirs: Directory names to exclude when scanning.
        enrichment_adapter: Optional adapter for enriching the graph.
        workspace_context: Loaded WorkspaceContext, or None.
        find_ivy_files_cached_fn: Callable for cached file discovery; used
            instead of *ivy_files* when provided (matches original behaviour).
        populate_semantic_model_fn: Optional callback ``(graph) -> None``
            called after a successful build to mirror graph data into the
            SemanticModel.
        resolve_callback: Include-resolution fallback, used only when
            *resolver* is None. ``resolver.resolve`` takes precedence so the
            requirement graph and the symbol model resolve includes
            identically; a lint-oriented callback resolves by basename and
            would otherwise pull variants from other protocols.
        file_records: Collector for the live build's per-file degradation
            records, one per discovered file; the offline route adds none.
            Held in memory only: nothing here persists them.

    Returns:
        A RequirementGraph instance, or None if the build failed.
    """
    # Single capability probe for this build: decides both whether a cached
    # offline graph is acceptable and whether the live route may parse.
    tier1_here = tier1_available()

    # Try offline index before doing the expensive build
    try:
        if workspace_context is not None and workspace_context.has_index():
            from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel

            # Merge every protocol, never just the first. Returning one
            # protocol's graph as the workspace's made the other six
            # invisible: their requirements answered "absent" exactly as a
            # genuinely missing requirement does.
            merged = ScopedRequirementModel()
            used: list[str] = []
            skipped: list[str] = []
            for proto, idx in workspace_context.protocol_indexes.items():
                if idx.requirement_graph is None:
                    skipped.append(f"{proto}(no graph)")
                    continue
                if not _offline_graph_is_acceptable(
                    idx.manifest, tier1_here, idx.staleness.status
                ):
                    skipped.append(f"{proto}({idx.staleness.status})")
                    continue
                # index_builder.py:224-225 stores relative file/id on
                # every node; the live route below always builds with
                # abs_path. Mirror offline_index_loader.py:107 so
                # file-scoped queries (remove_file,
                # get_all_requirements_in_file, ...) work identically
                # whether the graph came from this route or that one.
                # Idempotent, so safe even if already remapped.
                idx.requirement_graph.remap_paths(os.path.dirname(idx.index_dir))
                merged.merge_from(idx.requirement_graph)
                used.append(proto)

            # All protocols or none. A graph missing whole protocols cannot be
            # told apart from one whose requirements genuinely do not exist,
            # so a silent partial is worse than the slower rebuild below.
            if used and not skipped:
                logger.info(
                    "Loaded requirement graph from offline index: "
                    "%d requirements from %s",
                    len(merged.requirements),
                    ", ".join(used),
                )
                return merged
            if skipped:
                logger.info(
                    "Offline requirement graphs incomplete, falling back to "
                    "full build (skipped: %s)",
                    ", ".join(skipped),
                )
    except Exception:
        logger.debug(
            "Offline index lookup failed for requirement graph",
            exc_info=True,
        )

    try:
        from ivy_lsp.core.analysis.requirement_graph import (
            ActionNode,
            RequirementGraph,
            StateVarNode,
        )

        t0 = time.monotonic()
        graph = RequirementGraph()
        all_writes: list[tuple[str, str, int]] = []
        known_vars: set[str] = set()

        parser_wrapper = None
        if tier1_here:
            # Prefer the layer-aware resolver, matching build_mcp_model above.
            # The lint callback's basename tier answers with the first match in
            # sort order ("sufficient for lint"), which crosses protocol
            # boundaries: a quic test would load the APT variant of quic_infer,
            # and quic files would load bgp's random_value. The callback remains
            # the fallback for callers that have no resolver.
            parser_wrapper = IvyParserWrapper(
                resolve_callback=(
                    getattr(resolver, "resolve", None)
                    if resolver is not None
                    else resolve_callback
                ),
                stdlib_resolve_callback=getattr(resolver, "resolve_stdlib", None),
            )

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
            abs_path = os.path.join(root, rel_path)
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
                record = FileRecord(rel_path, 0, "not_attempted", "parser_unavailable")
            else:
                # Nothing may escape from the parse step: TimeoutError (lock
                # contention), RuntimeError (Z3/ivy missing), or anything
                # else falls back to the light-mode tier for this one file
                # rather than aborting the whole build.
                try:
                    pr = parser_wrapper.parse(
                        source, filename=abs_path, timeout=_PARSE_LOCK_TIMEOUT_S
                    )
                    ast = pr.ast if pr.success else None
                    if pr.success:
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

            reqs, writes = extract_requirements(source, abs_path, ast=ast)
            if record.cause is not None:
                # The light route served this file: record the tier it really
                # extracted at, not 0.
                record = replace(record, tier=_light_route_tier(reqs))
            records.append(record)
            if not reqs and not writes:
                continue

            # Bulk-add requirements + CONSTRAINS edges for this file
            graph.add_file_requirements(abs_path, reqs, writes)

            # Collect write targets as known state vars
            for var_name, _fp, _line in writes:
                known_vars.add(var_name)
            all_writes.extend(writes)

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

        # Create ActionNodes from monitor_action references
        for req in graph.requirements.values():
            if req.monitor_action:
                graph.add_action_if_absent(
                    ActionNode(
                        id=req.monitor_action,
                        name=get_last_component(req.monitor_action),
                        qualified_name=req.monitor_action,
                        file=req.file,
                        line=req.line,
                    )
                )

        # Create StateVarNodes from write targets
        for var_name, filepath_w, line_w in all_writes:
            if var_name not in graph.state_vars:
                graph.add_state_var(
                    StateVarNode(
                        id=var_name,
                        name=get_last_component(var_name),
                        qualified_name=var_name,
                        file=filepath_w,
                        line=line_w,
                    )
                )

        # Wire READS edges from requirements to state vars
        if known_vars:
            try:
                graph.wire_state_var_edges(known_vars)
            except ImportError:
                logger.debug(
                    "formula_analyzer unavailable; " "skipping READS edge wiring"
                )

        t2 = time.monotonic()
        logger.info(
            "Requirement graph: edge wiring done — %d vars in %.1fs",
            len(known_vars),
            t2 - t1,
        )

        # Load RFC requirement manifests and wire COVERS edges
        try:
            from ivy_lsp.core.semantic.rfc_annotations import (
                find_manifests,
                load_requirement_manifest,
            )

            for manifest_path in find_manifests(root):
                reqs_dict = load_requirement_manifest(manifest_path)
                for rfc_req in reqs_dict.values():
                    graph.add_rfc_requirement(rfc_req)

            if graph.rfc_requirements:
                graph.wire_coverage_edges()
        except ImportError:
            logger.debug("rfc_annotations unavailable; skipping manifest loading")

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


def write_model_to_index(
    root: str,
    model: Any,
    workspace_context: Any,
    find_ivy_files_fn: Any,
) -> None:
    """Write a SemanticModel to .ivy-index/ per-protocol directories.

    The model goes through :func:`write_locked_pickle` (lock-guarded) and
    ``manifest.json`` / ``.gitignore`` through :func:`write_atomic`, so every
    write here is a temp-file-plus-rename. Source-less protocol directories
    are skipped.
    Bootstraps the index directories if they don't exist yet — this
    breaks the original deadlock where ``_write_model_to_index`` required
    pre-existing ``.ivy-index/`` dirs that only ``WorkspaceContext.load()``
    created (which in turn required ``manifest.json`` to exist).

    After this function runs, the next ``WorkspaceContext.load()`` will find
    ``manifest.json`` files and populate ``protocol_indexes``, enabling
    Strategy 1 (instant model load from pickle) on subsequent startups.

    Args:
        root: Workspace root directory.
        model: SemanticModel instance to persist.
        workspace_context: Loaded WorkspaceContext, or None.
        find_ivy_files_fn: Callable ``(dir) -> list[str]`` used to enumerate
            .ivy files within each protocol directory for manifest generation.
    """
    import hashlib
    import json as _json

    from ivy_lsp import __version__
    from ivy_lsp.core.workspace.context import has_ivy_sources, protocol_directories
    from ivy_lsp.infra.utils.serialization import write_atomic, write_locked_pickle

    try:
        # --- Discover protocol directories ---
        # If workspace_context has protocol_indexes, use those.
        # Otherwise, walk protocol-testing/*/ to bootstrap.
        proto_dirs: dict[str, str] = {}  # protocol_name -> protocol_dir

        if workspace_context is not None and workspace_context.protocol_indexes:
            for proto, idx in workspace_context.protocol_indexes.items():
                if idx.index_dir:
                    proto_dirs[proto] = os.path.dirname(idx.index_dir)
        else:
            # Bootstrap: discover protocol dirs from filesystem
            # A source-less directory is skipped: creating an index there
            # would re-create the leftover the loader quarantines.
            for candidate in protocol_directories(root):
                if has_ivy_sources(candidate):
                    proto_dirs[os.path.basename(candidate)] = candidate
                else:
                    logger.debug("Skipping empty protocol directory %s", candidate)

        if not proto_dirs:
            logger.debug("No protocol directories found for index bootstrap")
            return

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

        written = 0
        for proto, proto_dir in proto_dirs.items():
            index_dir = os.path.join(proto_dir, ".ivy-index")
            os.makedirs(index_dir, exist_ok=True)

            # Write .gitignore to prevent pickle commits
            gitignore_path = os.path.join(index_dir, ".gitignore")
            if not os.path.isfile(gitignore_path):
                try:
                    write_atomic(gitignore_path, "*\n")
                except OSError:
                    logger.warning("Failed to write %s", gitignore_path, exc_info=True)

            # Build manifest.json with file mtimes for staleness tracking
            prefix = os.path.normpath(proto_dir) + os.sep
            files_meta: dict[str, dict] = {}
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

            manifest_path = os.path.join(index_dir, "manifest.json")

            # This is a bootstrap, not a rebuild: an IndexBuilder manifest is
            # always richer (format v2, per-file parse tiers) and replacing it
            # with this stub both destroys the index and downgrades the format
            # version, which invalidates every cached entry. An empty file map
            # is likewise never worth writing.
            if not files_meta:
                logger.debug(
                    "No .ivy files discovered under %s; leaving manifest alone", proto
                )
            elif os.path.exists(manifest_path):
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
                index_dir, "semantic_model.pickle.gz", model, logger
            ):
                written += 1

        if written:
            logger.info(
                "[INDEX-BOOTSTRAP] Persisted model to %d protocol index(es). "
                "Next startup will use Strategy 1 (instant load).",
                written,
            )
    except Exception:
        logger.debug("Failed to write model to .ivy-index/", exc_info=True)
