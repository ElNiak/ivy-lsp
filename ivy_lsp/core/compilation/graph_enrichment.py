"""Give the RequirementGraph the actions only a compile finds.

Called after a subprocess compilation completes. A compile writes nothing
into the SemanticModel: its record describes the whole compiled module, not
the file the compile started from, so rows made from it could not follow that
file's content. The record itself stays in the compiler manager.
"""

from __future__ import annotations

import logging
from typing import Any

from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.infra.utils.name_utils import get_last_component

logger = logging.getLogger(__name__)


def enrich_requirement_graph(
    graph: Any,
    ir: CompiledModuleIR,
) -> None:
    """Apply compiled module data to the RequirementGraph.

    Creates ActionNode entries for each action in the IR that is not
    already present in the graph.  Uses the public ``add_action()``
    API which handles locking internally.

    Gracefully returns without mutation when ``ir.success`` is False.
    """
    if not ir.success:
        logger.info(
            "Skipping requirement graph enrichment for %s: compilation failed",
            ir.source_file,
        )
        return

    from ivy_lsp.core.analysis.requirement_graph import ActionNode

    for action_name in ir.actions:
        graph.add_action_if_absent(
            ActionNode(
                id=action_name,
                name=get_last_component(action_name),
                qualified_name=action_name,
                file=ir.source_file,
                line=0,
            )
        )

    logger.debug(
        "Enriched requirement graph from %s: %d actions",
        ir.source_file,
        len(ir.actions),
    )
