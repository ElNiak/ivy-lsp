"""Coverage hint diagnostics for Ivy files.

Generates Hint-severity diagnostics for missing coverage:
- Actions that no requirement constrains
- State vars written but never guarded by a requirement
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Tuple

from lsprotocol import types as lsp

from ivy_lsp.core.analysis.orphan_basis import ORPHANED_HOOK_MESSAGE
from ivy_lsp.core.diagnostics.rich_diagnostic import IvyDiagnostic
from ivy_lsp.infra.observability import get_logger

if TYPE_CHECKING:
    from ivy_lsp.core.analysis.orphan_basis import OrphanBasis

logger = get_logger(__name__)


def _node_span(
    node: Any,
    name: str = "",
) -> Tuple[int, Optional[int], Optional[int]]:
    """Compute (character, end_line, end_character) for a graph node.

    Reads ``start_col`` and ``end_col`` from the node. Returns
    ``(0, None, None)`` when no column info is available, letting the
    diagnostic fall through to ``_DEFAULT_END_COLUMN`` at ``to_lsp()``
    conversion. The ``name`` fallback spans the named token when only
    ``start_col`` is populated.
    """
    start = node.start_col
    end = getattr(node, "end_col", 0)
    if end > start:
        return start, node.line, end
    if start > 0 and name:
        return start, node.line, start + len(name)
    return 0, None, None


def compute_coverage_hints(
    graph: Any,
    filepath: str,
    *,
    basis: Optional["OrphanBasis"] = None,
) -> List[IvyDiagnostic]:
    """Compute coverage hint diagnostics for a file.

    A compile-found action is not the file's own: it is listed in the graph
    but never put on a line, so no hint names it. Nor does one name an
    instance expansion, an action or a state variable: a module's requirement
    is the module's own, on the module's names, so the graph cannot say that
    nothing constrains or guards what an ``instance`` copies. A ``noMonitor``
    hint carries the action's qualified name as ``data["action"]``, which its
    quick fix inserts, and its ``suggested_fix`` names the action the same way.

    Args:
        graph: A RequirementGraph instance (or ``None``). The hints read one
            copy of it (``snapshot()``), so every table and edge they use comes
            from one moment.
        filepath: Absolute path of the file to produce hints for.
        basis: What a monitor's target is judged against
            (:mod:`ivy_lsp.core.analysis.orphan_basis`). An
            ``ivy.monitor.orphanedHook`` hint names a target no action
            declaration in the workspace names; without a basis, or one that
            judges nothing, no such hint is given.

    Returns:
        List of IvyDiagnostic instances with registry-validated codes.
    """
    if graph is None:
        return []

    from ivy_lsp.core.analysis.requirement_graph import EdgeType

    hints: List[IvyDiagnostic] = []
    snap = graph.snapshot()
    compile_found = snap.compile_found_ids

    # -----------------------------------------------------------------
    # 1. Actions that no requirement constrains
    # -----------------------------------------------------------------
    for action_id, action_node in snap.actions.items():
        if action_node.file != filepath or action_id in compile_found:
            continue
        # The module's own action carries the hint, once for all its expansions.
        if action_node.expansion:
            continue
        reqs = snap.get_requirements_for_action(action_id)
        if not reqs:
            char, end_line, end_char = _node_span(action_node, action_node.name)
            hints.append(
                IvyDiagnostic(
                    code="ivy.action.noMonitor",
                    message=(
                        f"Action '{action_node.name}' has no requirement "
                        "constraining it"
                    ),
                    line=action_node.line,
                    character=char,
                    end_line=end_line,
                    end_character=end_char,
                    severity=lsp.DiagnosticSeverity.Hint,
                    source="ivy-semantic",
                    suggested_fix=(
                        f"after {action_node.qualified_name} {{\n"
                        f"    ensure ...\n"
                        f"}}"
                    ),
                    data={"action": action_node.qualified_name},
                    tags=[lsp.DiagnosticTag.Unnecessary],
                )
            )

    # -----------------------------------------------------------------
    # 2. State vars written but never guarded by a requirement
    # -----------------------------------------------------------------

    # Collect vars that are READS-targets of any requirement or property.
    guarded_vars: set[str] = set()
    for req_id in snap.requirements:
        for etype, target_id in snap.get_outgoing_edges(req_id):
            if etype == EdgeType.READS:
                guarded_vars.add(target_id)
    for prop_id in snap.properties:
        for etype, target_id in snap.get_outgoing_edges(prop_id):
            if etype == EdgeType.READS:
                guarded_vars.add(target_id)

    # The module may guard an instance expansion's state: count it as guarded.
    guarded_vars.update(vid for vid, var in snap.state_vars.items() if var.expansion)

    # Collect vars that are WRITES-targets (from any source).
    written_vars: set[str] = set()
    for _, etype, target_id in snap.edges:
        if etype == EdgeType.WRITES:
            written_vars.add(target_id)

    # -----------------------------------------------------------------
    # 2a. Action-centric unguarded writes (names specific vars per action)
    # Runs FIRST so it can record which vars it covers; the var-centric
    # path below then skips those to avoid double-warning the same
    # (action, var) pair.
    # -----------------------------------------------------------------
    file_actions = sorted(
        (
            a
            for aid, a in snap.actions.items()
            if a.file == filepath and aid not in compile_found and not a.expansion
        ),
        key=lambda a: a.line,
    )

    # Each action's assignments that stand in this file, in its body or in a monitor of
    # it: their lines and the state variables.
    writes_here: dict[str, list[tuple[int, str]]] = {}
    for (writer, var_id), sites in snap.write_sites.items():
        for site_file, write_line in sites:
            if site_file == filepath:
                writes_here.setdefault(writer, []).append((write_line, var_id))

    vars_covered_by_action_emit: set[str] = set()

    if file_actions:

        for action_node in file_actions:
            written_here = sorted(writes_here.get(action_node.id, ()))
            unguarded_vars = list(
                dict.fromkeys(v for _line, v in written_here if v not in guarded_vars)
            )

            if unguarded_vars:
                var_names = [
                    snap.state_vars[v].name
                    for v in unguarded_vars
                    if v in snap.state_vars
                ]
                if var_names:
                    var_list = ", ".join(f"'{v}'" for v in var_names)
                    char, end_line, end_char = _node_span(action_node, action_node.name)
                    hints.append(
                        IvyDiagnostic(
                            code="ivy.action.unguardedWrite",
                            message=(
                                f"Action '{action_node.name}' writes {var_list} "
                                f"without a 'require' precondition"
                            ),
                            line=action_node.line,
                            character=char,
                            end_line=end_line,
                            end_character=end_char,
                            severity=lsp.DiagnosticSeverity.Hint,
                            source="ivy-semantic",
                            suggested_fix=f"require {var_names[0]}(...) ",
                            tags=[lsp.DiagnosticTag.Unnecessary],
                        )
                    )
                    vars_covered_by_action_emit.update(
                        v for v in unguarded_vars if v in snap.state_vars
                    )

    # -----------------------------------------------------------------
    # 2b. State vars that no action of this file writes here: covered
    # by neither the action-centric emit above nor a `require`. Catches
    # writes from cross-file actions, or in no action, that the
    # action-centric path cannot reach. Skip vars already covered by 2a
    # via vars_covered_by_action_emit.
    # -----------------------------------------------------------------
    for var_id, var_node in snap.state_vars.items():
        if var_node.file != filepath:
            continue
        is_written = var_id in written_vars
        if is_written and var_id not in guarded_vars:
            if var_id in vars_covered_by_action_emit:
                continue
            char, end_line, end_char = _node_span(var_node, var_node.name)
            hints.append(
                IvyDiagnostic(
                    code="ivy.action.unguardedWrite",
                    message=(
                        f"State var '{var_node.name}' is written but "
                        f"not guarded by any requirement"
                    ),
                    line=var_node.line,
                    character=char,
                    end_line=end_line,
                    end_character=end_char,
                    severity=lsp.DiagnosticSeverity.Hint,
                    source="ivy-semantic",
                    suggested_fix=f"require {var_node.name}(...) ",
                    tags=[lsp.DiagnosticTag.Unnecessary],
                )
            )

    # -----------------------------------------------------------------
    # 3. Per-requirement checks: dead guards + orphaned monitor hooks
    # -----------------------------------------------------------------
    for req in snap.requirements.values():
        if req.file != filepath:
            continue

        # Dead guard: require false as unreachability sentinel
        if req.formula_text.strip() == "false":
            char, end_line, end_char = _node_span(req)
            hints.append(
                IvyDiagnostic(
                    code="ivy.require.deadGuard",
                    message=(
                        "Dead guard: 'require false' marks this action as "
                        "unreachable. Called only through variant specializations."
                    ),
                    line=req.line,
                    character=char,
                    end_line=end_line,
                    end_character=end_char,
                    severity=lsp.DiagnosticSeverity.Information,
                    source="ivy-lsp-coverage",
                    tags=[lsp.DiagnosticTag.Unnecessary],
                )
            )

        # Orphaned hook: no action declaration in the workspace names the
        # target. The graph's node for it never decides: the graph makes one for
        # a target no row declares.
        if req.mixin_kind != "direct" and basis is not None:
            if basis.is_orphan(req):
                char, end_line, end_char = _node_span(req)
                hints.append(
                    IvyDiagnostic(
                        code="ivy.monitor.orphanedHook",
                        message=ORPHANED_HOOK_MESSAGE.format(target=req.monitor_action),
                        line=req.line,
                        character=char,
                        end_line=end_line,
                        end_character=end_char,
                        severity=lsp.DiagnosticSeverity.Warning,
                        source="ivy-lsp-coverage",
                        tags=[lsp.DiagnosticTag.Unnecessary],
                    )
                )

    # -----------------------------------------------------------------
    # 5. Unused state variables: no reads or writes in the graph
    # -----------------------------------------------------------------
    for var_id, var_node in snap.state_vars.items():
        if var_node.file != filepath or var_node.expansion:
            continue
        has_outgoing = len(snap.get_outgoing_edges(var_id)) > 0
        has_incoming = len(snap.get_incoming_edges(var_id)) > 0
        if not has_outgoing and not has_incoming:
            char, end_line, end_char = _node_span(var_node, var_node.name)
            hints.append(
                IvyDiagnostic(
                    code="ivy.state.unusedStateVar",
                    message=(
                        f"State variable '{var_node.name}' has no reads or "
                        "writes in the requirement graph."
                    ),
                    line=var_node.line,
                    character=char,
                    end_line=end_line,
                    end_character=end_char,
                    severity=lsp.DiagnosticSeverity.Hint,
                    source="ivy-lsp-coverage",
                    tags=[lsp.DiagnosticTag.Unnecessary],
                )
            )

    return hints
