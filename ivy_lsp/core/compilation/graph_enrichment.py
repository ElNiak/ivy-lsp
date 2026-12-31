"""Give the RequirementGraph the actions only a compile finds.

Called after a subprocess compilation completes. A compile writes nothing
into the SemanticModel: its record describes the whole compiled module, not
the file the compile started from, so rows made from it could not follow that
file's content. The record itself stays in the compiler manager.
"""

from __future__ import annotations

from typing import Any

from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.name_utils import get_last_component

logger = get_logger(__name__)


def enrich_requirement_graph(
    graph: Any,
    ir: CompiledModuleIR,
) -> None:
    """Make the compile's actions the compiled test's compile-found actions.

    Each action becomes an ``ActionNode`` filed under the test at line 0, named
    within the test's protocol, and the set replaces the test's earlier one
    unless that came from a later compile. ``record_compile_found`` handles
    locking, and a parsed action of the same id -- the same protocol's --
    wins over a compile-found one.

    Gracefully returns without mutation when ``ir.success`` is False: a
    failed compile keeps the test's last set.
    """
    if not ir.success:
        logger.info(
            "Skipping requirement graph enrichment for %s: compilation failed",
            ir.source_file,
        )
        return

    from ivy_lsp.core.analysis.requirement_graph import ActionNode

    protocol = graph.protocol_of(ir.source_file)
    nodes = {
        graph.node_id_for(ir.source_file, action_name): ActionNode(
            id=graph.node_id_for(ir.source_file, action_name),
            name=get_last_component(action_name),
            qualified_name=action_name,
            file=ir.source_file,
            line=0,
            protocol=protocol,
        )
        for action_name in ir.actions
    }
    recorded = graph.record_compile_found(ir.source_file, ir.submission_order, nodes)

    logger.debug(
        "Enriched requirement graph from %s: %d actions%s",
        ir.source_file,
        len(nodes),
        "" if recorded else " (not kept: a later compile's set is recorded)",
    )
