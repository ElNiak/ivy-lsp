"""Visualization data endpoint handlers for the Ivy LSP server.

Provides handlers for model visualization features: action boundary
requirements, summary tables, coverage gaps, dependency graphs, etc.
All handlers follow the pure-function pattern from monitoring.py.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from ivy_lsp.core.analysis.requirement_graph import (
    GraphSnapshot,
    RequirementGraph,
    RequirementNode,
    StateVarNode,
    _covered_exact_ids,
)
from ivy_lsp.core.protocols import IvyServerProtocol
from ivy_lsp.core.semantic.rfc_annotations import ManifestLoadResult, load_manifests
from ivy_lsp.infra.observability import (
    LogCategory,
    LogEvent,
    StructuredLogAdapter,
    get_logger,
)
from ivy_lsp.infra.utils.response_cap import cap_response

logger = get_logger(__name__)
slog = StructuredLogAdapter(logger, {})


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _get_requirement_graph(server: IvyServerProtocol) -> Optional[RequirementGraph]:
    """Safely extract the requirement graph from the indexer."""
    try:
        indexer = server.indexer
        if indexer is None:
            if server.initializing:
                logger.debug("_get_requirement_graph: server still initializing")
            else:
                logger.warning(
                    "_get_requirement_graph: indexer is None (server not initialized?)"
                )
            return None
        graph = indexer.requirement_graph
        if graph is None:
            logger.warning("_get_requirement_graph: requirement_graph is None")
        return graph
    except AttributeError:
        logger.warning(
            "_get_requirement_graph: AttributeError accessing server.indexer"
        )
        return None


def _resolve_scope(graph: Any, params: dict) -> dict:
    """Return the test scope a view request takes.

    A request naming a test (``testFile``) takes that test's scope, when it
    has one. A request naming a file (``filePath``) and no test takes the
    file's own test scope, when the file is a test entry point or a
    verification harness, and is otherwise unscoped: the tests that hold the
    file and the active test are never consulted. Only a request naming
    neither takes the active test's scope.

    Args:
        graph: The requirement graph. Only a ``ScopedRequirementModel`` holds
            test scopes; any other graph answers unscoped.
        params: The request, read for ``testFile`` and ``filePath``.

    Returns:
        ``testFile`` (the test named, the file whose own scope was taken, the
        active test, or None), ``scoped`` (whether a scope was taken) and
        ``_scope`` (that scope, or None).
    """
    from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel

    test_file = params.get("testFile")
    file_path = params.get("filePath", "")
    scope = None
    if isinstance(graph, ScopedRequirementModel):
        if test_file is not None:
            scope = graph.get_test_scope(test_file)
        elif file_path:
            scope = graph.get_test_scope(file_path)
            test_file = file_path if scope is not None else None
        else:
            scope = graph.get_active_scope()
            if scope is not None:
                test_file = scope.test_file
    return {"testFile": test_file, "scoped": scope is not None, "_scope": scope}


def _filter_by_scope(items: dict, scope_info: dict) -> dict:
    """Filter a dict of ActionNode/StateVarNode by scope's include_closure.

    Returns unmodified dict if no scope is active.
    """
    scope = scope_info.get("_scope")
    if scope is None:
        return items
    closure = getattr(scope, "include_closure", None)
    if not closure:
        return items
    return {k: v for k, v in items.items() if v.file in closure}


def _belongs_to_file(file_path: str) -> Callable[[str], bool]:
    """Return the test that an item's own file is the file a caller named.

    Both paths are compared once resolved the same way, as the real path of an
    absolute path (the rule ``PathResolver.canonicalize`` applies), so a file
    reached through a symlinked directory is still that file. Each path is
    resolved once per call. A relative or empty path, on either side, matches
    nothing: graph items name absolute files, and a file of the same name in
    another directory is another file.

    Args:
        file_path: The file the caller named.

    Returns:
        A predicate on an item's file.
    """
    resolved: Dict[str, str] = {}

    def real(path: str) -> str:
        if path not in resolved:
            resolved[path] = os.path.realpath(path) if os.path.isabs(path) else ""
        return resolved[path]

    target = real(file_path)
    return lambda item_file: bool(target) and real(item_file) == target


def _filter_by_protocol(items: dict, protocol_filter: Optional[str]) -> dict:
    """Filter items by protocol directory path substring."""
    if not protocol_filter:
        return items
    return {k: v for k, v in items.items() if protocol_filter in v.file}


def _classify_direction(action_id: str, scope_info: dict) -> Optional[str]:
    """Classify an action's direction (send/receive) within a test scope."""
    scope = scope_info.get("_scope")
    if not scope:
        return None
    try:
        from ivy_lsp.core.analysis.test_scope import classify_action_direction

        return classify_action_direction(action_id, scope).value
    except Exception:
        logger.debug("Direction classification failed for %s", action_id, exc_info=True)
        return None


def _serialize_requirement(req: RequirementNode, snap: GraphSnapshot) -> dict:
    """Convert a RequirementNode to a JSON-serializable dict."""
    state_vars_read = [sv.name for sv in snap.get_state_vars_read_by(req.id)]

    nct = None
    try:
        from ivy_lsp.core.analysis.test_scope import classify_requirement

        nct = classify_requirement(req).value
    except Exception:
        logger.debug("NCT classification failed for %s", req.id, exc_info=True)

    formula = req.formula_text
    if len(formula) > 200:
        formula = formula[:200] + "..."

    return {
        "id": req.id,
        "kind": req.kind,
        "mixin_kind": req.mixin_kind,
        "formulaText": formula,
        "line": req.line,
        "file": req.file,
        "bracketTags": list(req.bracket_tags),
        "stateVarsRead": state_vars_read,
        "nctClassification": nct,
    }


def _serialize_state_var(sv: StateVarNode) -> dict:
    """Convert a StateVarNode to a JSON-serializable dict."""
    return {
        "name": sv.name,
        "qualifiedName": sv.qualified_name,
        "protocol": sv.protocol,
        "file": sv.file,
        "line": sv.line,
        "isRelation": sv.is_relation,
    }


# ---------------------------------------------------------------------------
# Handler: ivy/actionRequirements
# ---------------------------------------------------------------------------


def handle_action_requirements(server: IvyServerProtocol, params: dict) -> dict:
    """Handle ivy/actionRequirements request.

    Returns per-action requirement breakdown with before/after monitors,
    counts, RFC tags, and state variable information.
    """
    _not_ready = {
        "actions": [],
        "scopeInfo": {"testFile": None, "scoped": False},
        "modelReady": False,
    }
    graph = _get_requirement_graph(server)
    if graph is None:
        indexer = server.indexer
        logger.warning(
            "handle_action_requirements: graph is None, returning modelReady=False"
        )
        _not_ready["_debug"] = (
            "graph=None, "
            f"indexer={type(indexer).__name__ if indexer != 'MISSING' else 'MISSING'}"
        )
        return _not_ready

    try:
        t0 = time.monotonic()
        snap = graph.snapshot()
        t_snap = time.monotonic()
        logger.info(
            "handle_action_requirements: snapshot in %.1fms, %d actions, %d reqs",
            (t_snap - t0) * 1000,
            len(snap.actions),
            len(snap.requirements),
        )
        slog.info(
            "handle_action_requirements: snapshot has %d actions, %d requirements",
            len(snap.actions),
            len(snap.requirements),
            extra={
                "event": LogEvent(
                    LogCategory.PERFORMANCE,
                    "analysis",
                    {
                        "actions": len(snap.actions),
                        "requirements": len(snap.requirements),
                    },
                )
            },
        )
        scope_info = _resolve_scope(graph, params)
        action_filter = params.get("actionName")
        file_filter = params.get("filePath")

        actions_to_process = dict(snap.actions)
        # C2: Apply scope filtering from test_file
        actions_to_process = _filter_by_scope(actions_to_process, scope_info)
        # H1: Apply protocol filtering
        actions_to_process = _filter_by_protocol(
            actions_to_process, params.get("protocolFilter")
        )
        if action_filter:
            actions_to_process = {
                k: v
                for k, v in actions_to_process.items()
                if v.name == action_filter
                or v.qualified_name == action_filter
                or k == action_filter
            }
        if file_filter:
            # A compile-found action is not a file's own: it is listed, never
            # answered for one file.
            actions_to_process = {
                k: v
                for k, v in actions_to_process.items()
                if k not in snap.compile_found_ids
            }
            # C8: an action is the file's only when its own file is that file,
            # never by basename or path suffix.
            belongs = _belongs_to_file(file_filter)
            actions_to_process = {
                k: v for k, v in actions_to_process.items() if belongs(v.file)
            }

        # Pagination: limit/offset to cap response size.
        # Default to returning all actions when no limit is specified,
        # so clients that don't send pagination params get complete data.
        all_action_items = list(actions_to_process.items())
        total_actions = len(all_action_items)
        offset = params.get("offset", 0)
        limit = params.get("limit", total_actions)
        paginated_items = all_action_items[offset : offset + limit]

        result_actions = []
        for action_id, action_node in paginated_items:
            reqs = snap.get_requirements_for_action(action_id)
            before = [r for r in reqs if r.mixin_kind == "before"]
            after = [r for r in reqs if r.mixin_kind == "after"]
            around = [r for r in reqs if r.mixin_kind == "around"]
            implement = [r for r in reqs if r.mixin_kind == "implement"]
            direct = [r for r in reqs if r.mixin_kind == "direct"]

            all_tags: Set[str] = set()
            counts: Dict[str, int] = defaultdict(int)
            for r in reqs:
                counts[r.kind] += 1
                all_tags.update(r.bracket_tags)

            # A test scope names its actions bare.
            direction = _classify_direction(action_node.qualified_name, scope_info)

            seen_read_ids: Set[str] = set()
            state_vars_read: List[StateVarNode] = []
            for r in reqs:
                for sv in snap.get_state_vars_read_by(r.id):
                    if sv.id not in seen_read_ids:
                        seen_read_ids.add(sv.id)
                        state_vars_read.append(sv)
            state_vars_written = snap.get_state_vars_written_by_action(action_id)

            result_actions.append(
                {
                    "actionName": action_node.name,
                    "qualifiedName": action_node.qualified_name,
                    "protocol": action_node.protocol,
                    "file": action_node.file,
                    "line": action_node.line,
                    "direction": direction,
                    "monitors": {
                        "before": [_serialize_requirement(r, snap) for r in before],
                        "after": [_serialize_requirement(r, snap) for r in after],
                        "around": [_serialize_requirement(r, snap) for r in around],
                        "implement": [
                            _serialize_requirement(r, snap) for r in implement
                        ],
                        "direct": [_serialize_requirement(r, snap) for r in direct],
                    },
                    "stateVarsRead": [
                        _serialize_state_var(sv) for sv in state_vars_read
                    ],
                    "stateVarsWritten": [
                        _serialize_state_var(sv) for sv in state_vars_written
                    ],
                    "rfcTags": sorted(all_tags),
                    "counts": {
                        "require": counts.get("require", 0),
                        "ensure": counts.get("ensure", 0),
                        "assume": counts.get("assume", 0),
                        "assert": counts.get("assert", 0),
                        "total": len(reqs),
                    },
                }
            )

        result = {
            "actions": result_actions,
            "scopeInfo": {
                "testFile": scope_info.get("testFile"),
                "scoped": scope_info.get("scoped", False),
            },
            "modelReady": True,
            "pagination": {
                "total": total_actions,
                "offset": offset,
                "limit": limit,
                "hasMore": offset + limit < total_actions,
            },
        }
        logger.info(
            "handle_action_requirements: total %.1fms (snapshot %.1fms)",
            (time.monotonic() - t0) * 1000,
            (t_snap - t0) * 1000,
        )
        return cap_response(result, "actions")
    except Exception as exc:
        logger.exception("handle_action_requirements failed")
        _not_ready["error"] = f"{type(exc).__name__}: {exc}"
        return _not_ready


# ---------------------------------------------------------------------------
# Handler: ivy/modelSummaryTable
# ---------------------------------------------------------------------------


def _summary_protocol(params: dict) -> Optional[str]:
    """Return the protocol a summary call is scoped to, or None.

    ``protocol`` first, which the MCP layer sends when the protocol's folder is a
    link, then ``protocolFilter`` -- the MCP layer sends it as
    ``protocol-testing/<p>/`` -- else the ``protocol-testing/<p>/`` segment of
    ``testFile``. An APT-layout path infers ``apt`` (the helper's documented
    limitation).
    """
    # Lazy: lsp/ takes no module-level ivy_lsp.mcp import.
    from ivy_lsp.mcp.tools._helpers import infer_protocol_from_path

    named: Optional[str] = params.get("protocol")
    if named:
        return named
    for key in ("protocolFilter", "testFile"):
        value = params.get(key)
        if value:
            protocol = infer_protocol_from_path(value)
            if protocol:
                return protocol
    return None


def _listed_requirement_ids(
    server: IvyServerProtocol,
    snap: GraphSnapshot,
    protocol: Optional[str],
    unread: Optional[List[OSError]] = None,
    loaded: Optional[List[ManifestLoadResult]] = None,
) -> Set[str]:
    """Return the manifest requirement ids the summary's RFC pair counts against.

    They are read from the disk: the protocol's manifests, or every manifest of the
    workspace with no protocol. With no workspace root to find manifests under, they
    are the ids the graph has loaded.

    Args:
        server: The LSP server or MCP proxy; its workspace root locates the
            manifests.
        snap: The graph snapshot, whose loaded manifest ids are the fallback.
        protocol: The protocol the call is scoped to, or None.
        unread: Given to ``load_manifests``.
        loaded: When given, gains what the read of each manifest gave.

    Returns:
        The union of the manifests' ids, or the loaded ids.
    """
    root = server.workspace_root
    if not root:
        logger.warning(
            "handle_model_summary_table: no workspace root on the server, so the "
            "requirement manifests of %s cannot be read; rfcTagsTotal counts "
            "every loaded manifest requirement instead",
            f"protocol {protocol!r}" if protocol else "the workspace",
        )
        return set(snap.rfc_requirements)
    found = load_manifests(
        root, protocol, exclude_paths=server.exclude_paths, unread=unread
    )
    if loaded is not None:
        loaded.extend(found)
    return {req_id for manifest in found for req_id in manifest.requirements}


def _scoped_rfc_pair(
    protocol_ids: Set[str],
    scoped_reqs: List[RequirementNode],
) -> Tuple[int, int]:
    """Return ``(rfcTagsCovered, rfcTagsTotal)`` for the scoped set.

    Covered counts the protocol's manifest ids that the scoped actions'
    requirements tag exactly (``require true`` demoted); total is the number
    of those manifest ids.

    Args:
        protocol_ids: The manifest ids the counts are against; empty when no
            action is scoped.
        scoped_reqs: Every requirement constraining one of the scoped actions.

    Returns:
        The covered and total counts; both 0 when no action is scoped.
    """
    return len(_covered_exact_ids(scoped_reqs, protocol_ids)), len(protocol_ids)


def handle_model_summary_table(
    server: IvyServerProtocol,
    params: dict,
    *,
    unread: Optional[List[OSError]] = None,
    loaded: Optional[List[ManifestLoadResult]] = None,
) -> dict:
    """Handle ivy/modelSummaryTable request.

    Returns a flat summary table with one row per action and aggregated
    totals for requirements, state variables, and RFC coverage. Every total
    counts the scoped set: the actions left after the scope and protocol
    filters, before ``limit`` and the response-size cap.

    Each row credits its own action's requirements by the totals' rule: an id that
    the manifests on disk list, the protocol's or with no protocol all of them, and
    that one of those requirements tags exactly, ``require true`` demoted. Over the
    scoped set, before ``limit`` and the size cap, the union of the rows'
    ``rfcTagsCovered`` is the totals' covered set; rows never sum (an id two actions
    check counts once).

    Args:
        server: The server whose requirement graph is read.
        params: The request's scope, protocol filter and limit.
        unread: Given to ``load_manifests`` when manifests are read: it gains the
            error of each folder that could not be searched.
        loaded: When given, gains what the read of each manifest gave: the
            protocol's, or every one when the call is scoped to no protocol. None
            is read when no action is in scope.
    """
    _not_ready = {
        "rows": [],
        "totals": {
            "actions": 0,
            "requirements": 0,
            "stateVars": 0,
            "rfcTagsCovered": 0,
            "rfcTagsTotal": 0,
        },
        "scopeInfo": {"testFile": None, "scoped": False},
    }
    graph = _get_requirement_graph(server)
    if graph is None:
        return _not_ready

    try:
        t0 = time.monotonic()
        snap = graph.snapshot()
        t_snap = time.monotonic()
        scope_info = _resolve_scope(graph, params)
        rows: List[dict] = []
        total_reqs = 0
        scoped_reqs: List[RequirementNode] = []
        scoped_var_ids: Set[str] = set()

        # C2/H1: Apply scope and protocol filtering
        actions_to_iter = dict(snap.actions)
        actions_to_iter = _filter_by_scope(actions_to_iter, scope_info)
        actions_to_iter = _filter_by_protocol(
            actions_to_iter, params.get("protocolFilter")
        )

        # Checked before any manifest read: find_manifests falls back to every
        # manifest when protocol-testing/<p>/ does not exist.
        protocol_ids: Set[str] = (
            _listed_requirement_ids(
                server, snap, _summary_protocol(params), unread, loaded
            )
            if actions_to_iter
            else set()
        )

        for action_id, action_node in actions_to_iter.items():
            reqs = snap.get_requirements_for_action(action_id)
            scoped_reqs.extend(reqs)
            before_reqs = [r for r in reqs if r.mixin_kind == "before"]
            after_reqs = [r for r in reqs if r.mixin_kind == "after"]

            before_require = sum(1 for r in before_reqs if r.kind == "require")
            before_ensure = sum(1 for r in before_reqs if r.kind == "ensure")
            after_require = sum(1 for r in after_reqs if r.kind == "require")
            after_ensure = sum(1 for r in after_reqs if r.kind == "ensure")
            assume_count = sum(1 for r in reqs if r.kind == "assume")
            assert_count = sum(1 for r in reqs if r.kind == "assert")

            credited = _covered_exact_ids(reqs, protocol_ids)

            vars_read_ids: Set[str] = set()
            for r in reqs:
                for sv in snap.get_state_vars_read_by(r.id):
                    vars_read_ids.add(sv.id)
            vars_written = snap.get_state_vars_written_by_action(action_id)
            scoped_var_ids |= vars_read_ids
            scoped_var_ids.update(sv.id for sv in vars_written)

            # A test scope names its actions bare.
            direction = _classify_direction(action_node.qualified_name, scope_info)

            total_reqs += len(reqs)
            rows.append(
                {
                    "actionName": action_node.name,
                    "qualifiedName": action_node.qualified_name,
                    "protocol": action_node.protocol,
                    "file": action_node.file,
                    "line": action_node.line,
                    "direction": direction,
                    "beforeRequireCount": before_require,
                    "beforeEnsureCount": before_ensure,
                    "afterRequireCount": after_require,
                    "afterEnsureCount": after_ensure,
                    "assumeCount": assume_count,
                    "assertCount": assert_count,
                    "totalRequirements": len(reqs),
                    "stateVarsRead": len(vars_read_ids),
                    "stateVarsWritten": len(vars_written),
                    "rfcTagsCovered": sorted(credited),
                    "rfcCoverageCount": len(credited),
                }
            )

        rfc_covered, rfc_total = _scoped_rfc_pair(protocol_ids, scoped_reqs)
        result = {
            "rows": rows,
            "totals": {
                "actions": len(actions_to_iter),
                "requirements": total_reqs,
                "stateVars": len(scoped_var_ids),
                "rfcTagsCovered": rfc_covered,
                "rfcTagsTotal": rfc_total,
            },
            "scopeInfo": {
                "testFile": scope_info.get("testFile"),
                "scoped": scope_info.get("scoped", False),
            },
        }
        logger.info(
            "handle_model_summary_table: total %.1fms (snapshot %.1fms)",
            (time.monotonic() - t0) * 1000,
            (t_snap - t0) * 1000,
        )
        # Under the key the MCP layer's limit cut uses, so one list has one total.
        return cap_response(result, "rows", total_key="total")
    except Exception as exc:
        logger.exception("handle_model_summary_table failed")
        _not_ready["error"] = f"{type(exc).__name__}: {exc}"
        return _not_ready


# ---------------------------------------------------------------------------
# LSP wiring
# ---------------------------------------------------------------------------


def register(server: Any) -> None:
    """Register visualization request handlers on the server."""
    # Deferred imports: these modules import from this file, so importing
    # them at module level creates a circular dependency.
    from ivy_lsp.lsp.viz_coverage import handle_coverage_gaps
    from ivy_lsp.lsp.viz_graphs import (
        handle_action_dependency_graph,
        handle_layered_overview,
        handle_state_machine_view,
    )
    from ivy_lsp.lsp.viz_suggestions import handle_smart_suggestions

    @server.feature("ivy/actionRequirements")
    async def on_action_requirements(params: Any = None) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            handle_action_requirements,
            server,
            params if isinstance(params, dict) else {},
        )

    @server.feature("ivy/modelSummaryTable")
    async def on_model_summary_table(params: Any = None) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            handle_model_summary_table,
            server,
            params if isinstance(params, dict) else {},
        )

    @server.feature("ivy/coverageGaps")
    async def on_coverage_gaps(params: Any = None) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            handle_coverage_gaps,
            server,
            params if isinstance(params, dict) else {},
        )

    @server.feature("ivy/actionDependencyGraph")
    async def on_action_dependency_graph(params: Any = None) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            handle_action_dependency_graph,
            server,
            params if isinstance(params, dict) else {},
        )

    @server.feature("ivy/stateMachineView")
    async def on_state_machine_view(params: Any = None) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            handle_state_machine_view,
            server,
            params if isinstance(params, dict) else {},
        )

    @server.feature("ivy/layeredOverview")
    async def on_layered_overview(params: Any = None) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            handle_layered_overview,
            server,
            params if isinstance(params, dict) else {},
        )

    @server.feature("ivy/smartSuggestions")
    async def on_smart_suggestions(params: Any = None) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            handle_smart_suggestions,
            server,
            params if isinstance(params, dict) else {},
        )
