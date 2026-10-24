"""Coverage gap visualization handler."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set

from ivy_lsp.core.analysis.requirement_graph import EdgeType, write_site_file
from ivy_lsp.core.protocols import IvyServerProtocol
from ivy_lsp.lsp.visualization import (
    _cap_response,
    _get_requirement_graph,
    _resolve_scope,
)

if TYPE_CHECKING:
    from ivy_lsp.mcp.tools._helpers import ScopeRead

logger = logging.getLogger(__name__)

_NO_STATE_VARS_WARNING = (
    "The requirement graph holds no state variables, so unguardedStateVars is "
    "empty for that reason, not because every state variable is guarded."
)


def handle_coverage_gaps(
    server: IvyServerProtocol, params: dict, *, read: Optional["ScopeRead"] = None
) -> dict:
    """Handle ivy/coverageGaps request.

    Identifies coverage gaps in the formal model:
    - Unguarded state variables: read by no requirement or property that
      counts as evidence, whether written or not (``isWritten`` and
      ``severity`` say which)
    - Orphan requirements: monitor_action references a non-existent action
    - Uncovered RFC requirements: RFC requirements with no matching bracket tag

    The state-variable and orphan lists, and the summary's action,
    requirement and state-variable totals, keep only the items whose own file
    is held: every item when nothing narrows the view, so an item with no file
    is kept only then. At a test scope a state variable is guarded, and
    written, only by the requirements, properties and write sites inside it;
    at any other reading the whole graph supplies that evidence. An orphan is
    still judged against every action in the graph.

    Args:
        server: The server whose requirement graph is read.
        params: The request's params. Without ``read``, ``testFile`` (else the
            graph's active test) names the test scope that narrows the view,
            and ``protocolFilter`` keeps the items under one protocol.
        read: How an MCP caller read its path. When given, it alone holds the
            files: ``testFile`` and the active test are not read, and the
            result carries no ``scopeInfo``. A Language Server request never
            passes it.

    Returns:
        The gap lists and their summary. ``scopeInfo`` names the test scope
        read, without ``read`` only. ``warnings`` is present when a graph that
        holds requirements holds no state variable, which empties
        ``unguardedStateVars`` for that reason alone. ``error`` is present when
        the gaps could not be computed.
    """
    _not_ready: Dict[str, Any] = {
        "unguardedStateVars": [],
        "uncoveredRfcRequirements": [],
        "orphanRequirements": [],
        "summary": {
            "totalActions": 0,
            "totalRequirements": 0,
            "totalStateVars": 0,
            "unguardedCount": 0,
            "totalRfcReqs": 0,
            "uncoveredRfcCount": 0,
            "orphanReqCount": 0,
        },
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
        for source_id, etype, target_id in snap.edges:
            if etype != EdgeType.WRITES:
                continue
            if bounded:
                site_file = write_site_file(source_id)
                if site_file is None or not held(site_file):
                    continue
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
                    }
                )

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
        # Judged against every action of the requirement's own protocol in the
        # graph, whatever the view holds.
        orphans: List[dict] = []
        held_requirements = 0
        for req in snap.requirements.values():
            if not held(req.file):
                continue
            held_requirements += 1
            if (
                req.monitor_action
                and graph.node_id_for(req.file, req.monitor_action) not in snap.actions
            ):
                orphans.append(
                    {
                        "id": req.id,
                        "kind": req.kind,
                        "formulaText": req.formula_text,
                        "file": req.file,
                        "line": req.line,
                        "reason": (f"Action '{req.monitor_action}' not found in graph"),
                    }
                )

        result: Dict[str, Any] = {
            "unguardedStateVars": unguarded,
            "uncoveredRfcRequirements": uncovered_rfc_list,
            "orphanRequirements": orphans,
            "summary": {
                "totalActions": sum(1 for a in snap.actions.values() if held(a.file)),
                "totalRequirements": held_requirements,
                "totalStateVars": held_state_vars,
                "unguardedCount": len(unguarded),
                "totalRfcReqs": len(snap.rfc_requirements),
                "uncoveredRfcCount": len(uncovered_rfc_list),
                "orphanReqCount": len(orphans),
            },
        }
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
        logger.info(
            "handle_coverage_gaps: total %.1fms (snapshot %.1fms)",
            (time.monotonic() - t0) * 1000,
            (t_snap - t0) * 1000,
        )
        result = _cap_response(result, "unguardedStateVars")
        result = _cap_response(result, "uncoveredRfcRequirements")
        result = _cap_response(result, "orphanRequirements")

        return result
    except Exception as exc:
        logger.exception("handle_coverage_gaps failed")
        _not_ready["error"] = f"{type(exc).__name__}: {exc}"
        return _not_ready
