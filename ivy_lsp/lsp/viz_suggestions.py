"""Smart suggestions visualization handler."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Set

from ivy_lsp.core.analysis.requirement_graph import EdgeType
from ivy_lsp.core.protocols import IvyServerProtocol
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.lsp.visualization import (
    _belongs_to_file,
    _filter_by_protocol,
    _filter_by_scope,
    _get_requirement_graph,
    _resolve_scope,
)

logger = get_logger(__name__)


def handle_smart_suggestions(server: IvyServerProtocol, params: dict) -> dict:
    """Handle ivy/smartSuggestions request.

    Returns context-aware suggestions based on cursor position and
    the semantic model's requirement graph. A suggestion about an action or a
    state variable carries its node's 0-based ``line``; a pattern hint, which
    is about the file as a whole, carries none.
    """
    _not_ready: Dict[str, Any] = {"suggestions": [], "context": None}
    graph = _get_requirement_graph(server)
    if graph is None:
        return _not_ready

    try:
        snap = graph.snapshot()
        file_path = params.get("filePath", "")
        line = params.get("line", 0)
        action_name = params.get("actionName")

        suggestions: List[Dict[str, Any]] = []

        if action_name:
            # --- Action-specific suggestions ---
            # The name is looked up in the open document's protocol.
            action_id = graph.node_id_for(file_path, action_name)
            reqs = snap.get_requirements_for_action(action_id)
            seen_vars: Set[str] = set()
            for req in reqs:
                for etype, target_id in snap.outgoing.get(req.id, []):
                    if etype == EdgeType.READS:
                        seen_vars.add(target_id)

            all_vars_for_related: Set[str] = set()
            for var_id in seen_vars:
                sharing = snap.get_requirements_sharing_state_var(var_id)
                for s in sharing:
                    for etype, target_id in snap.outgoing.get(s.id, []):
                        if etype == EdgeType.READS:
                            all_vars_for_related.add(target_id)

            missing_vars = all_vars_for_related - seen_vars
            for var_id in missing_vars:
                var_node = snap.state_vars.get(var_id)
                if var_node:
                    suggestions.append(
                        {
                            "type": "state_var",
                            "name": var_node.name,
                            "qualifiedName": var_node.qualified_name,
                            "protocol": var_node.protocol,
                            "file": var_node.file,
                            "line": var_node.line,
                            "reason": (
                                f"Used by related requirements but not yet "
                                f"referenced in {action_name}"
                            ),
                            "priority": "medium",
                        }
                    )

            written_vars = snap.get_state_vars_written_by_action(action_id)
            for sv in written_vars:
                guarded = any(
                    etype == EdgeType.READS and target == sv.id
                    for req in reqs
                    for etype, target in snap.outgoing.get(req.id, [])
                )
                if not guarded:
                    suggestions.append(
                        {
                            "type": "missing_guard",
                            "name": sv.name,
                            "protocol": sv.protocol,
                            "file": sv.file,
                            "line": sv.line,
                            "reason": (
                                f"State var '{sv.name}' is written by "
                                f"{action_name} but not guarded"
                            ),
                            "priority": "high",
                            "template": f"require {sv.name}(...) ",
                        }
                    )
        else:
            # --- Workspace/file-level suggestions (no specific action) ---
            # C2/H1: Apply scope and protocol filtering
            scoped_actions = dict(snap.actions)
            scoped_actions = _filter_by_scope(
                scoped_actions, _resolve_scope(graph, params)
            )
            scoped_actions = _filter_by_protocol(
                scoped_actions, params.get("protocolFilter")
            )
            if file_path:
                # A compile-found action is not a file's own: a file's
                # suggestions never name one.
                scoped_actions = {
                    aid: a
                    for aid, a in scoped_actions.items()
                    if aid not in snap.compile_found_ids
                }
            # Uncovered actions: actions with no CONSTRAINS edges
            for action_id, action_node in scoped_actions.items():
                incoming = snap.incoming.get(action_id, [])
                has_reqs = any(etype == EdgeType.CONSTRAINS for etype, _ in incoming)
                if not has_reqs:
                    suggestions.append(
                        {
                            "type": "uncovered_action",
                            "name": action_node.name,
                            "protocol": action_node.protocol,
                            "file": action_node.file,
                            "line": action_node.line,
                            "reason": (
                                f"Action '{action_node.name}' has no monitor "
                                f"requirements — consider adding before/after clauses"
                            ),
                            "priority": "high",
                        }
                    )

            # State vars written but never read by any requirement
            all_read_vars: Set[str] = set()
            for req_id in snap.requirements:
                for etype, target_id in snap.outgoing.get(req_id, []):
                    if etype == EdgeType.READS:
                        all_read_vars.add(target_id)
            for sv_id, sv_node in snap.state_vars.items():
                if sv_id not in all_read_vars:
                    suggestions.append(
                        {
                            "type": "unguarded_state",
                            "name": sv_node.name,
                            "protocol": sv_node.protocol,
                            "file": sv_node.file,
                            "line": sv_node.line,
                            "reason": (
                                f"State var '{sv_node.name}' is never read "
                                f"by any requirement — may lack invariant checks"
                            ),
                            "priority": "medium",
                        }
                    )

            # C3: a suggestion is the file's only when its own file is that
            # file, never by basename, path suffix or a shared name; a
            # suggestion with no file is no file's.
            if file_path:
                belongs = _belongs_to_file(file_path)
                suggestions = [s for s in suggestions if belongs(s.get("file", ""))]

            # C3: Sort by line proximity when both file_path and line given.
            # Lines are 0-based here, so line 0 is the file's first line: only
            # an absent line, the cursor's or an item's, is no location.
            if file_path and params.get("line") is not None:

                def _proximity(s: dict) -> int:
                    s_line = s.get("line")
                    return abs(s_line - line) if s_line is not None else 9999

                suggestions.sort(key=_proximity)

        # --- Pattern-based suggestions ---
        try:
            if file_path:
                basename = os.path.basename(file_path)
                if "_frame" in basename or "_message" in basename:
                    suggestions.append(
                        {
                            "type": "pattern_hint",
                            "message": (
                                "This looks like a variant/message definition file. "
                                "Scaffold its monitors and serdes with "
                                'ivy_patterns(mode="scaffold", protocol="<protocol>", '
                                'pattern="monitors") and ivy_patterns(mode="scaffold", '
                                'protocol="<protocol>", pattern="serdes").'
                            ),
                            "priority": "low",
                        }
                    )
                elif "_ser" in basename or "_deser" in basename:
                    suggestions.append(
                        {
                            "type": "pattern_hint",
                            "message": (
                                "This is a serialization file. Ensure enum states "
                                "match variant tags 1:1 (use "
                                'ivy_patterns(mode="validate") '
                                "to validate)."
                            ),
                            "priority": "low",
                        }
                    )
                elif "_behavior" in basename:
                    suggestions.append(
                        {
                            "type": "pattern_hint",
                            "message": (
                                "This is a behavior specification. Verify all "
                                "exported actions have before/after monitors "
                                '(use ivy_patterns(mode="validate")).'
                            ),
                            "priority": "low",
                        }
                    )
                elif "_shim" in basename:
                    suggestions.append(
                        {
                            "type": "pattern_hint",
                            "message": (
                                "This is a shim file. Ensure all entity roles "
                                "have dispatch branches (use ivy_patterns"
                                '(mode="validate")).'
                            ),
                            "priority": "low",
                        }
                    )
        except Exception:
            pass  # Don't let pattern hints break suggestions

        return {
            "suggestions": suggestions,
            "context": {
                "file": file_path,
                "line": line,
                "action": action_name,
            },
        }
    except Exception as exc:
        logger.exception("handle_smart_suggestions failed")
        _not_ready["error"] = f"{type(exc).__name__}: {exc}"
        return _not_ready
