"""An assignment put straight into a requirement graph built by hand."""

from __future__ import annotations

from ivy_lsp.core.analysis.requirement_graph import EdgeType, RequirementGraph


def add_write(
    graph: RequirementGraph, action: str, state_var: str, file: str, line: int
) -> None:
    """Make *action* assign *state_var* at one place, as the wiring records it.

    Args:
        graph: The graph.
        action: The action's node id.
        state_var: The state variable's node id.
        file: The file the assignment stands in.
        line: Its 0-based line.
    """
    graph.write_sites.setdefault((action, state_var), []).append((file, line))
    graph.add_edge(action, EdgeType.WRITES, state_var)
