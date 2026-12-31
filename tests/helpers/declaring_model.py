"""A semantic model that declares the actions a hand-built requirement graph holds.

Orphan requirements are judged against the semantic model's action declarations,
never against the graph's action nodes. A test that builds its graph by hand keys
each action's node by the name its requirements target (``/send`` for ``send``),
so the model declares each action under that name, in the node's file and line.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import SymbolNode


def declaring_model(graph: Any) -> SemanticModel:
    """Return a model declaring every action *graph* holds, by its ``name``.

    Args:
        graph: A requirement graph built by hand.

    Returns:
        The model, one action node per graph action.
    """
    model = SemanticModel()
    by_file: Dict[str, List[SymbolNode]] = {}
    for node in graph.actions.values():
        by_file.setdefault(node.file, []).append(
            SymbolNode(
                id=f"{node.file}:{node.line}:{node.name}",
                name=node.name,
                qualified_name=node.name,
                kind="action",
                file=node.file,
                line=node.line,
            )
        )
    for file, nodes in by_file.items():
        model.update_file(file, nodes, [], "tier1")
    return model
