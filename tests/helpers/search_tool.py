"""``ivy_search``'s handler, and the graphs it searches."""

from __future__ import annotations

from unittest.mock import MagicMock

from ivy_lsp.core.analysis.requirement_graph import RequirementGraph, RequirementNode
from ivy_lsp.core.semantic.nodes import RfcRequirement
from ivy_lsp.mcp.tools.search import register_search_tools

ROOT = "/w"
BGP_FILE = "/w/protocol-testing/bgp/bgp_stack/bgp_connection.ivy"
QUIC_FILE = "/w/protocol-testing/quic/quic_stack/quic_frame.ivy"


def predicate(file, line, formula, tags, kind="require"):
    """A predicate of a graph.

    Args:
        file: The file it is written in.
        line: Its 0-based line.
        formula: Its formula.
        tags: Its bracket tags.
        kind: Its kind.

    Returns:
        The graph's node.
    """
    return RequirementNode(
        id=f"{file}:{line}",
        kind=kind,
        formula_text=formula,
        line=line,
        start_col=0,
        file=file,
        monitor_action="open_msg",
        mixin_kind="before",
        bracket_tags=list(tags),
        extraction_tier="ast",
    )


def two_protocol_graph():
    """A two-protocol graph with one tagged and one untagged predicate."""
    graph = RequirementGraph()
    graph.add_rfc_requirement(
        RfcRequirement(
            id="rfc4271:4.2.2",
            rfc="RFC4271",
            section="4.2.2",
            text="Hold Time MUST be zero or at least three seconds.",
            level="MUST",
        )
    )
    graph.add_requirement(predicate(BGP_FILE, 12, "h = 0 | h >= 3", ["rfc4271:4.2.2"]))
    graph.add_requirement(predicate(BGP_FILE, 20, "marker = all_ones", []))
    graph.add_requirement(predicate(QUIC_FILE, 5, "pkt.len > 0", []))
    graph.wire_coverage_edges()
    return graph


def graph_without_manifests():
    """Tagged predicates, but no RFC requirements ever loaded.

    ``model_builder.py:561-575`` loads manifests in a separate best-effort
    step and wires COVERS only ``if graph.rfc_requirements``. So this is a
    real, anticipated state -- not a contrived one.
    """
    graph = RequirementGraph()
    graph.add_requirement(predicate(BGP_FILE, 12, "h = 0 | h >= 3", ["rfc4271:4.2.2"]))
    graph.add_requirement(predicate(BGP_FILE, 20, "marker = all_ones", []))
    graph.wire_coverage_edges()
    return graph


class SearchContext:
    """Minimal ToolContext stand-in exposing only what ivy_search reads."""

    def __init__(self, graph, root=ROOT, status=None):
        self._graph = graph
        self.root = root
        self._status = status if status is not None else {"state": "ready"}

    async def get_req_graph_or_none(self, timeout: float = 0.0):
        return self._graph

    def get_req_graph_status(self):
        return dict(self._status)

    def get_deep_index_window(self):
        # The stdio MCP process's answer: it runs no deep index.
        return None

    def build_context_metadata(self):
        return {}


def registered_search(ctx):
    """Register the search tool, and capture its handler.

    Args:
        ctx: The tool context.

    Returns:
        The handler.
    """
    mcp = MagicMock()
    tool_fn = None

    def capture_tool():
        def decorator(fn):
            nonlocal tool_fn
            tool_fn = fn
            return fn

        return decorator

    mcp.tool = capture_tool
    register_search_tools(mcp, ctx)
    assert tool_fn is not None, "ivy_search tool was not registered"
    return tool_fn
