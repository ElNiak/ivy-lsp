"""Coverage gap visualization handler."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set

from ivy_lsp.core.analysis.orphan_basis import (
    NO_GRAPH,
    ORPHAN_REASON,
    OrphanBasis,
    orphan_basis_of,
)
from ivy_lsp.core.analysis.requirement_graph import EdgeType
from ivy_lsp.core.protocols import IvyServerProtocol
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.response_cap import cap_response
from ivy_lsp.lsp.visualization import _get_requirement_graph, _resolve_scope

if TYPE_CHECKING:
    from ivy_lsp.mcp.tools._helpers import ScopeRead

logger = get_logger(__name__)

_NO_STATE_VARS_WARNING = (
    "The requirement graph holds no state variables, so unguardedStateVars is "
    "empty for that reason, not because every state variable is guarded."
)


def handle_coverage_gaps(
    server: IvyServerProtocol,
    params: dict,
    *,
    read: Optional["ScopeRead"] = None,
    basis: Optional[OrphanBasis] = None,
) -> dict:
    """Handle ivy/coverageGaps request.

    Identifies coverage gaps in the formal model:
    - Unguarded state variables: read by no requirement or property that
      counts as evidence, whether written or not (``isWritten`` and
      ``severity`` say which). The model's own come first; an instance
      expansion (``expansion``), which its module may guard, comes after them,
      so a cut list loses the expansions first
    - Orphan requirements: requirements whose target no action declaration in
      the workspace names (:mod:`ivy_lsp.core.analysis.orphan_basis`)
    - Uncovered RFC requirements: RFC requirements with no matching RFC tag

    The state-variable and orphan lists, and the summary's action,
    requirement and state-variable totals, keep only the items whose own file
    is held: every item when nothing narrows the view, so an item with no file
    is kept only then. At a test scope a state variable is guarded, and
    written, only by the requirements, properties and write sites inside it;
    at any other reading the whole graph supplies that evidence. An orphan is
    judged against every action the semantic model declares, in any protocol,
    whatever the view holds; the graph's action nodes never decide it, and
    ``summary.totalActions`` counts the declarations whose file is held.

    Args:
        server: The server whose requirement graph is read.
        params: The request's params. Without ``read``, ``testFile`` (else the
            graph's active test) names the test scope that narrows the view,
            and ``protocolFilter`` keeps the items under one protocol.
        read: How an MCP caller read its path. When given, it alone holds the
            files: ``testFile`` and the active test are not read, and the
            result carries no ``scopeInfo``. A Language Server request never
            passes it.
        basis: What orphans are judged against. Without it, the server's own
            model and indexer give it (:func:`orphan_basis_of`).

    Returns:
        The gap lists and their summary, whose ``unguardedCount`` counts every
        entry of ``unguardedStateVars`` and ``unguardedExpansionCount`` the
        instance expansions among them. ``scopeInfo`` names the test scope
        read, without ``read`` only. ``warnings`` is present when a graph that
        holds requirements holds no state variable, which empties
        ``unguardedStateVars`` for that reason alone. When orphans are not
        judged (the model holds no action declaration, or a file the analysis
        passes reach is not analysed yet), ``orphanRequirements``, its total
        and ``summary.orphanReqCount`` are left out and ``warnings`` says why.
        ``error`` is present when the gaps could not be computed.
    """
    # With no graph nothing was judged: the orphan list and its count are left
    # out, as on any reply that judged no orphan, never given as zero.
    _not_ready: Dict[str, Any] = {
        "unguardedStateVars": [],
        "uncoveredRfcRequirements": [],
        "summary": {
            "totalActions": 0,
            "totalRequirements": 0,
            "totalStateVars": 0,
            "unguardedCount": 0,
            "unguardedExpansionCount": 0,
            "totalRfcReqs": 0,
            "uncoveredRfcCount": 0,
        },
        "warnings": [NO_GRAPH],
    }
    if read is None:
        _not_ready["scopeInfo"] = {"testFile": None, "scoped": False}
    graph = _get_requirement_graph(server)
    if graph is None:
        return _not_ready

    try:
        t0 = time.monotonic()
        snap = graph.snapshot()
        t_snap = time.monotonic()

        # -- Which files the view holds -------------------------------------
        holds: Optional[Callable[[str], bool]]
        scope_info: Optional[dict] = None
        if read is not None:
            holds = read.holds
            bounded = read.is_test_scope
        else:
            scope_info = _resolve_scope(graph, params)
            scope = scope_info["_scope"]
            holds = scope.include_closure.__contains__ if scope is not None else None
            bounded = scope is not None

        def held(file: str) -> bool:
            return holds is None or holds(file)

        # At a test scope only the evidence inside it counts; at any other
        # reading the whole graph's does.
        def counts(file: str) -> bool:
            return not bounded or held(file)

        # -- Unguarded state variables --------------------------------------
        guarded_vars: Set[str] = set()
        for req_id, req in snap.requirements.items():
            if not counts(req.file):
                continue
            for etype, target_id in snap.outgoing.get(req_id, []):
                if etype == EdgeType.READS:
                    guarded_vars.add(target_id)
        for prop_id, prop in snap.properties.items():
            if not counts(prop.file):
                continue
            for etype, target_id in snap.outgoing.get(prop_id, []):
                if etype == EdgeType.READS:
                    guarded_vars.add(target_id)

        written_vars: Set[str] = set()
        for (_writer, target_id), sites in snap.write_sites.items():
            if any(counts(site_file) for site_file, _line in sites):
                written_vars.add(target_id)

        unguarded: List[dict] = []
        held_state_vars = 0
        for var_id, var_node in snap.state_vars.items():
            if not held(var_node.file):
                continue
            held_state_vars += 1
            is_guarded = var_id in guarded_vars
            if not is_guarded:
                is_written = var_id in written_vars
                severity = "high" if is_written else "low"
                unguarded.append(
                    {
                        "name": var_node.name,
                        "qualifiedName": var_node.qualified_name,
                        "protocol": var_node.protocol,
                        "file": var_node.file,
                        "line": var_node.line,
                        "isWritten": is_written,
                        "guardedByRequirements": 0,
                        "severity": severity,
                        "expansion": var_node.expansion,
                    }
                )
        unguarded.sort(key=lambda entry: entry["expansion"])

        # -- Uncovered RFC requirements -------------------------------------
        uncovered_rfc = snap.get_uncovered_requirements()
        uncovered_rfc_list: List[dict] = []
        for rfc_req in uncovered_rfc:
            uncovered_rfc_list.append(
                {
                    "id": rfc_req.id,
                    "rfc": getattr(rfc_req, "rfc", ""),
                    "section": getattr(rfc_req, "section", ""),
                    "level": getattr(rfc_req, "level", ""),
                    "text": getattr(rfc_req, "text", ""),
                }
            )

        # -- Orphan requirements --------------------------------------------
        # Judged against every action the workspace's model declares, whatever
        # the view holds.
        if basis is None:
            basis = orphan_basis_of(
                getattr(server, "semantic_model", None),
                getattr(server, "indexer", None),
            )
        orphans: List[dict] = []
        held_requirements = 0
        for req in snap.requirements.values():
            if not held(req.file):
                continue
            held_requirements += 1
            if basis.is_orphan(req):
                orphans.append(
                    {
                        "id": req.id,
                        "kind": req.kind,
                        "formulaText": req.formula_text,
                        "file": req.file,
                        "line": req.line,
                        "reason": ORPHAN_REASON.format(target=req.monitor_action),
                    }
                )

        result: Dict[str, Any] = {
            "unguardedStateVars": unguarded,
            "uncoveredRfcRequirements": uncovered_rfc_list,
            "summary": {
                "totalActions": sum(1 for node in basis.actions if held(node.file)),
                "totalRequirements": held_requirements,
                "totalStateVars": held_state_vars,
                "unguardedCount": len(unguarded),
                "unguardedExpansionCount": sum(v["expansion"] for v in unguarded),
                "totalRfcReqs": len(snap.rfc_requirements),
                "uncoveredRfcCount": len(uncovered_rfc_list),
            },
        }
        if basis.judged:
            result["orphanRequirements"] = orphans
            result["summary"]["orphanReqCount"] = len(orphans)
        else:
            result.setdefault("warnings", []).append(basis.not_judged)
        if scope_info is not None:
            result["scopeInfo"] = {
                "testFile": scope_info.get("testFile"),
                "scoped": scope_info.get("scoped", False),
            }
        # An empty list here would otherwise read as every variable guarded.
        if snap.requirements and not snap.state_vars:
            result.setdefault("warnings", []).append(_NO_STATE_VARS_WARNING)
        # Apply protocol filter if specified
        protocol_filter = params.get("protocolFilter", "")
        if protocol_filter:
            result["uncoveredRfcRequirements"] = [
                r
                for r in result["uncoveredRfcRequirements"]
                if not r.get("file") or protocol_filter in r.get("file", "")
            ]
            result["unguardedStateVars"] = [
                v
                for v in result["unguardedStateVars"]
                if not v.get("file") or protocol_filter in v.get("file", "")
            ]
            # Update summary counts after filtering
            result["summary"]["uncoveredRfcCount"] = len(
                result["uncoveredRfcRequirements"]
            )
            result["summary"]["unguardedCount"] = len(result["unguardedStateVars"])
            result["summary"]["unguardedExpansionCount"] = sum(
                v["expansion"] for v in result["unguardedStateVars"]
            )
        logger.info(
            "handle_coverage_gaps: total %.1fms (snapshot %.1fms)",
            (time.monotonic() - t0) * 1000,
            (t_snap - t0) * 1000,
        )
        # Each list's total under the key the MCP side's max_items cut uses,
        # so one list has one total.
        # A list left out is never cut, so the cut never puts it back.
        for list_key, total_key in (
            ("unguardedStateVars", "unguarded_vars_total"),
            ("uncoveredRfcRequirements", "uncovered_requirements_total"),
            ("orphanRequirements", "orphan_requirements_total"),
        ):
            if list_key in result:
                result = cap_response(result, list_key, total_key=total_key)

        return result
    except Exception as exc:
        logger.exception("handle_coverage_gaps failed")
        _not_ready["error"] = f"{type(exc).__name__}: {exc}"
        return _not_ready
