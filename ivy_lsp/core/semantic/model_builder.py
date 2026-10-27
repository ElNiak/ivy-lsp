"""Shared semantic model builder for LSP and MCP servers.

Extracts the model-building logic that was previously inlined in
``mcp_server._build_model()`` into a reusable function.  Both the
MCP server's lazy model builder and the LSP server's
``AnalysisPipeline`` can delegate to this module to ensure
consistent model construction.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ivy_lsp.core.semantic.summaries import (
    FileRecord,
    classify_degradation,
    emit_build_summary,
)
from ivy_lsp.infra.observability.core import timed_calls
from ivy_lsp.infra.utils.name_utils import get_last_component

# The tier a file is built at when nothing degraded it (the parser).
_FULL_TIER = 1


@dataclass
class PrecomputedFileData:
    """Pre-computed extraction results for a single .ivy file.

    Produced by the index builder's parallel extraction phase (Phase B)
    and consumed by ``build_semantic_model`` to skip redundant re-extraction.
    """

    symbols: list[dict]
    includes: list[str]
    tier_used: int


logger = logging.getLogger(__name__)


def _extraction_record(
    rel_path: str, result: Any, *, tier1_probe: bool, has_resolver: bool
) -> FileRecord:
    """Record why a live extraction ended below the full tier.

    ``TieredExtractor`` keeps the tier-1 failure on ``result.errors``; the
    shared classifier turns it into the record's cause.

    ``skip_tier1`` makes the extractor report ``parser_unavailable`` for every
    file, whichever reason set it, so the builder's own two facts decide which
    detail that was. The parser check runs first.

    Args:
        rel_path: The file's workspace-relative path.
        result: The extractor's result for the file.
        tier1_probe: Whether the one-time ``tier1_available()`` probe passed.
        has_resolver: Whether the build was handed an include resolver.

    Returns:
        The file's degradation record.
    """
    tier = result.tier_used
    if result.parser_unavailable:
        detail = (
            "resolver_unavailable"
            if tier1_probe and not has_resolver
            else "parser_unavailable"
        )
        return FileRecord(rel_path, tier, "not_attempted", detail)
    err = next((e for e in result.errors if e.tier == _FULL_TIER), None)
    if err is not None:
        return classify_degradation(
            rel_path,
            tier,
            error_type=err.error_type,
            errors=[err.message],
            holder=err.holder,
            held_s=err.held_s,
        )
    if tier == 0:
        detail = "no extraction tier produced a result"
    else:
        detail = f"tier {tier} served; no tier-1 error recorded"
    return FileRecord(rel_path, tier, "parse_error", detail)


@timed_calls("build_semantic_model", phase="model", channel="core")
def build_semantic_model(
    root: str,
    find_files_fn: Callable[[str], list[str]],
    include_resolver: Any | None = None,
    stdlib_modules: frozenset[str] | None = None,
    precomputed_extractions: dict[str, "PrecomputedFileData"] | None = None,
    file_records: list[FileRecord] | None = None,
    holder: Optional[str] = None,
) -> Optional[Any]:
    """Build a SemanticModel from workspace files.

    Shared between the MCP server's standalone model builder and the
    LSP server's AnalysisPipeline.

    Parameters
    ----------
    root:
        Absolute path to the workspace root directory.
    find_files_fn:
        Callable that takes a root path and returns a list of relative
        ``.ivy`` file paths within the workspace.
    include_resolver:
        Optional resolve callback for the TieredExtractor parser tier.
        Signature: ``(include_name: str, from_file: str) -> Optional[str]``.
        With ``None``, tier 1 is not attempted and live extractions are
        recorded ``not_attempted`` / ``resolver_unavailable``.
    stdlib_modules:
        Known Ivy standard library module names.  When ``None``, defaults
        to the standard set (order, collections, ip, etc.).
    precomputed_extractions:
        Pre-computed extraction results keyed by absolute file path.
        When provided, skips ``TieredExtractor`` and uses deserialized
        symbols instead.  ``None`` falls back to live extraction.
    file_records:
        Collector for the build's per-file degradation records, one per
        file in ``find_files_fn``'s list.  Held in memory only: nothing
        here persists them.
    holder:
        Label the parser lock carries during each file's tier-1 parse
        (``semantic_model``, ``index``, ...).  ``None`` uses the thread name.

    Returns:
        SemanticModel or ``None`` when required dependencies are missing
        (logged at WARNING).
    """
    # Import required modules -- narrow ImportError to just these imports
    try:
        from ivy_lsp.core.semantic.model import SemanticModel
        from ivy_lsp.core.semantic.rfc_annotations import (
            find_manifests,
            load_requirement_manifest,
            parse_file_rfc_annotations,
        )
    except ImportError:
        logger.warning(
            "Semantic model unavailable: required modules "
            "(ivy_lsp.core.semantic.model or ivy_lsp.core.semantic.rfc_annotations) "
            "could not be imported. Install ivy-lsp[semantic] to enable "
            "traceability tools.",
            exc_info=True,
        )
        return None

    model = SemanticModel()

    # Load manifests
    for manifest_path in find_manifests(root):
        reqs = load_requirement_manifest(manifest_path)
        for req in reqs.values():
            model.add_node(req)

    from ivy_lsp.core.parsing.reference_extraction import extract_references_regex
    from ivy_lsp.core.parsing.symbol_to_model import populate_model_from_symbols
    from ivy_lsp.core.parsing.symbols import IvySymbol

    # Only create TieredExtractor if we need it (no precomputed data).
    # Lazy-init: even when precomputed data is provided, a file may be
    # missing from the dict (e.g., added after Phase B). The extractor
    # is created on first miss to avoid silently skipping files.
    # Either way it is built once, behind the same one-time capability probe
    # the requirement-graph builder runs, so both record a parser-less
    # process's files as not_attempted / parser_unavailable. With a parser but
    # no include resolver tier 1 is skipped too, and the records say
    # resolver_unavailable instead.
    from ivy_lsp.core.parsing.tiered_extractor import tier1_available

    extractor = None
    tier1_probe = tier1_available()

    def _new_extractor() -> Any:
        from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

        if tier1_probe and include_resolver is None:
            # The build's one summary counts records by cause, so it names
            # not_attempted but not this detail.
            logger.warning(
                "Model: no include resolver (resolver_unavailable); "
                "tier 1 was not attempted for any file"
            )
        return TieredExtractor(
            resolve_callback=include_resolver,
            skip_tier1=not tier1_probe or include_resolver is None,
            holder=holder,
        )

    if precomputed_extractions is None:
        extractor = _new_extractor()

    file_includes: dict[str, list[str]] = {}
    file_references: dict[str, list] = {}
    basename_to_path: dict[str, str] = {}
    tier_counts: dict[int, int] = {1: 0, 2: 0, 3: 0}
    total_symbols = 0
    records: list[FileRecord] = []
    build_start = time.monotonic()

    all_files = find_files_fn(root)
    for i, rel_path in enumerate(all_files):
        if i > 0 and i % 100 == 0:
            logger.info("Model build progress: %d/%d files", i, len(all_files))
        abs_path = os.path.join(root, rel_path)
        stem = os.path.splitext(os.path.basename(rel_path))[0]
        basename_to_path.setdefault(stem, abs_path)
        try:
            with open(abs_path, encoding="utf-8", errors="replace") as f:
                source = f.read()
        except OSError as exc:
            logger.warning("Skipping unreadable file %s: %s", rel_path, exc)
            records.append(classify_degradation(rel_path, 0, exc=exc))
            continue

        # RFC annotations (operates on comments, not declarations)
        for ann in parse_file_rfc_annotations(source, abs_path):
            model.add_node(ann)

        # --- Extraction: precomputed or live ---
        pre = (
            precomputed_extractions.get(abs_path)
            if precomputed_extractions is not None
            else None
        )

        if pre is not None:
            # Deserialize symbols from Phase B dicts
            symbols = [IvySymbol.from_dict(d) for d in pre.symbols]
            tier_used = pre.tier_used
            includes = pre.includes
            # Phase B stores the tier, not why a file missed the full one.
            record = (
                None
                if tier_used == _FULL_TIER
                else FileRecord(
                    rel_path,
                    tier_used,
                    "parse_error",
                    f"precomputed tier {tier_used}; cause not recorded",
                )
            )

            # Extract references via cheap regex (not stored in Phase B)
            references = extract_references_regex(source, abs_path, symbols)
        else:
            # Fallback: file not in precomputed dict (or no precomputed data).
            # Lazy-init extractor on first miss to avoid silently skipping files.
            if extractor is None:
                extractor = _new_extractor()
            result = extractor.extract(source, abs_path)
            record = (
                _extraction_record(
                    rel_path,
                    result,
                    tier1_probe=tier1_probe,
                    has_resolver=include_resolver is not None,
                )
                if result.tier_used != _FULL_TIER
                else None
            )
            if result.tier_used == 0:
                records.append(record)
                continue
            symbols = result.symbols
            tier_used = result.tier_used
            includes = result.includes
            references = result.references

        records.append(record or FileRecord(rel_path, _FULL_TIER, None, ""))

        if tier_used > 0:
            count = populate_model_from_symbols(
                model, symbols, abs_path, tier_used=tier_used
            )
            total_symbols += count
            tier_counts[tier_used] = tier_counts.get(tier_used, 0) + 1
            file_includes[abs_path] = includes
            if references:
                file_references[abs_path] = references

    emit_build_summary(
        logger,
        phase="model_build",
        builder="Model",
        records=records,
        duration_s=time.monotonic() - build_start,
        extra={
            "tiers": {str(t): tier_counts.get(t, 0) for t in (1, 2, 3)},
            "symbols": total_symbols,
        },
    )
    if file_records is not None:
        file_records.extend(records)

    # -- Wire semantic edges --
    _wire_semantic_edges(model, basename_to_path, file_includes, file_references)

    return model


def _wire_semantic_edges(
    model: Any,
    basename_to_path: dict[str, str],
    file_includes: dict[str, list[str]],
    file_references: dict[str, list] | None = None,
) -> None:
    """Wire COVERS, HAS_PARAM, RETURNS_TYPE, INCLUDES, CALLS, USES, MONITORS, and CONTAINS edges.

    Extracted as a helper to keep ``build_semantic_model`` readable.
    """
    from ivy_lsp.core.semantic.edges import SemanticEdgeType
    from ivy_lsp.core.semantic.nodes import (
        RfcAnnotation,
        RfcRequirement,
        SymbolNode,
        TypeNode,
    )
    from ivy_lsp.core.semantic.rfc_annotations import normalize_tag_to_manifest_ids

    # 1. COVERS: RfcAnnotation -> RfcRequirement
    # Use normalize_tag_to_manifest_ids for proper tag resolution: an RFC
    # tag matches its manifest id exactly, and a coarse one such as
    # "rfc9000:4" matches every "rfc9000:4.*" and "rfc9000:4:*" entry.
    req_by_id: dict[str, object] = {
        n.id: n for n in model.get_nodes_by_type(RfcRequirement)
    }
    req_id_set = set(req_by_id.keys())
    for ann in model.get_nodes_by_type(RfcAnnotation):
        for tag in ann.tags:
            matched_ids = normalize_tag_to_manifest_ids(tag, req_id_set)
            for req_id in matched_ids:
                model.add_edge(ann.id, SemanticEdgeType.COVERS, req_id)

    # 2. HAS_PARAM / RETURNS_TYPE: SymbolNode -> TypeNode
    type_by_name: dict[str, str] = {}
    for tn in model.get_nodes_by_type(TypeNode):
        if tn.name not in type_by_name:
            type_by_name[tn.name] = tn.id

    for sn in model.get_nodes_by_type(SymbolNode):
        # HAS_PARAM: parse "var : type" from params
        if sn.params:
            for param in sn.params:
                parts = param.split(":")
                if len(parts) < 2:
                    continue
                type_ref = parts[-1].strip()
                base = type_ref.split(".")[-1]
                target = type_by_name.get(base) or type_by_name.get(type_ref)
                if target:
                    model.add_edge(sn.id, SemanticEdgeType.HAS_PARAM, target)

        # RETURNS_TYPE
        ret = getattr(sn, "return_sort", None)
        if ret:
            # An action's return clause names its result (``pid:endpoint_id``);
            # the sort is what follows its last colon.
            sort = ret.rsplit(":", 1)[-1].strip()
            base = sort.split(".")[-1]
            target = type_by_name.get(base) or type_by_name.get(sort)
            if target:
                model.add_edge(sn.id, SemanticEdgeType.RETURNS_TYPE, target)

    # 3. INCLUDES: file -> file (via include directives extracted above)
    for abs_path, includes in file_includes.items():
        nodes_in_src = model.get_nodes_in_file(abs_path)
        if not nodes_in_src:
            continue
        src_id = nodes_in_src[0].id
        for inc_name in includes:
            target_path = basename_to_path.get(inc_name)
            if not target_path or target_path == abs_path:
                continue
            nodes_in_tgt = model.get_nodes_in_file(target_path)
            if nodes_in_tgt:
                model.add_edge(src_id, SemanticEdgeType.INCLUDES, nodes_in_tgt[0].id)

    # 4. CALLS / USES / MONITORS edges from extracted references
    if file_references:

        def _resolve_name(name: str) -> str | None:
            """Resolve a symbol name to a node ID using O(1) name index."""
            last = get_last_component(name)
            candidates = model.get_nodes_by_name(last)
            # Prefer qualified name match
            for c in candidates:
                if getattr(c, "qualified_name", None) == name:
                    return c.id
            # Fallback: first match by short name
            if candidates:
                return candidates[0].id
            return None

        for refs in file_references.values():
            for ref in refs:
                source_id = _resolve_name(ref.source_name)
                target_id = _resolve_name(ref.target_name)
                if not source_id or not target_id:
                    continue
                if source_id == target_id:
                    continue  # Skip self-edges

                if ref.kind == "call":
                    model.add_edge(source_id, SemanticEdgeType.CALLS, target_id)
                elif ref.kind == "instance":
                    model.add_edge(source_id, SemanticEdgeType.USES, target_id)
                elif ref.kind == "monitor":
                    model.add_edge(source_id, SemanticEdgeType.MONITORS, target_id)

    # 5. CONTAINS edges from qualified names
    all_node_ids: dict[str, str] = {}
    for sn in model.get_nodes_by_type(SymbolNode):
        all_node_ids[sn.qualified_name] = sn.id
    for tn in model.get_nodes_by_type(TypeNode):
        all_node_ids[tn.qualified_name] = tn.id

    for qname, node_id in all_node_ids.items():
        if "." in qname:
            parent_qname = qname.rsplit(".", 1)[0]
            parent_id = all_node_ids.get(parent_qname)
            if parent_id:
                model.add_edge(parent_id, SemanticEdgeType.CONTAINS, node_id)
