"""Tests for the graph handlers' list caps and the state machine's scope.

Pins engine-landing 57 Q4, Q5 and Q9:

- Q4/Q9: each of the three graph handlers reads one ``maxItems`` and caps every
  list it returns with it, independently, recording ``total_<list>`` (the full
  length) before cutting and only when that list was cut. ``0`` is uncapped.
  With no ``maxItems`` the LSP defaults stand: edges and transitions cut at
  500, nodes and layers uncapped. The MCP tool passes its ``max_items`` in.
- Q5: the state machine's transitions come from the scoped actions only.
"""

from __future__ import annotations

import json

import pytest

from ivy_lsp.core.analysis.requirement_graph import (
    ActionNode,
    EdgeType,
    RequirementNode,
    StateVarNode,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.lsp.viz_graphs import (
    handle_action_dependency_graph,
    handle_layered_overview,
    handle_state_machine_view,
)
from tests.helpers.mcp_helpers import extract_text
from tests.test_visualization import (
    _build_graph,
    _build_graph_for_state_machine,
    _build_graph_with_shared_state,
    _FakeServer,
)

# ---------------------------------------------------------------------------
# Graph builders
# ---------------------------------------------------------------------------


def _build_graph_with_many_transitions(n_read: int = 23, n_write: int = 23):
    """One action reading ``n_read`` variables and writing ``n_write``.

    The state machine emits one transition per (read, written) pair, so the
    defaults give 529 transitions -- past the 500 default cap -- and 46 state
    nodes.
    """
    graph = ScopedRequirementModel()
    req = RequirementNode(
        id="/test/big.ivy:1",
        kind="require",
        formula_text="big_ok",
        line=1,
        col=0,
        file="/test/big.ivy",
        monitor_action="big_act",
        mixin_kind="before",
    )
    graph.add_file_requirements("/test/big.ivy", [req])
    graph.add_action(
        ActionNode(
            id="big_act",
            name="big_act",
            qualified_name="big.big_act",
            file="/test/big.ivy",
            line=1,
        )
    )
    for prefix, count, etype in (
        ("r", n_read, EdgeType.READS),
        ("w", n_write, EdgeType.WRITES),
    ):
        for i in range(count):
            var = f"{prefix}{i}"
            graph.add_state_var(
                StateVarNode(
                    id=var,
                    name=var,
                    qualified_name=f"big.{var}",
                    file="/test/big.ivy",
                    line=10 + i,
                    is_relation=False,
                )
            )
            graph.add_edge(req.id, etype, var)
    return graph


def _build_graph_with_many_edges(n_writers: int = 23, n_readers: int = 23):
    """``n_writers`` actions write one variable that ``n_readers`` actions read.

    The dependency graph emits one edge per (writer, reader) pair, so the
    defaults give 529 edges -- past the 500 default cap -- and 46 action nodes.
    """
    graph = ScopedRequirementModel()
    reqs = []
    for role, count, kind in (
        ("w", n_writers, "ensure"),
        ("r", n_readers, "require"),
    ):
        for i in range(count):
            reqs.append(
                RequirementNode(
                    id=f"/test/many.ivy:{role}{i}",
                    kind=kind,
                    formula_text=f"{role}{i}_ok",
                    line=i,
                    col=0,
                    file="/test/many.ivy",
                    monitor_action=f"{role}_act{i}",
                    mixin_kind="after" if role == "w" else "before",
                )
            )
    graph.add_file_requirements("/test/many.ivy", reqs)
    for req in reqs:
        graph.add_action(
            ActionNode(
                id=req.monitor_action,
                name=req.monitor_action,
                qualified_name=f"many.{req.monitor_action}",
                file="/test/many.ivy",
                line=req.line,
            )
        )
    graph.add_state_var(
        StateVarNode(
            id="shared",
            name="shared",
            qualified_name="many.shared",
            file="/test/many.ivy",
            line=1,
            is_relation=False,
        )
    )
    for req in reqs:
        etype = EdgeType.WRITES if req.kind == "ensure" else EdgeType.READS
        graph.add_edge(req.id, etype, "shared")
    return graph


def _build_graph_with_three_read_vars():
    """One action reading three variables: three state nodes, nine transitions."""
    graph = ScopedRequirementModel()
    req = RequirementNode(
        id="/test/three.ivy:1",
        kind="require",
        formula_text="a = b & b = c",
        line=1,
        col=0,
        file="/test/three.ivy",
        monitor_action="check_abc",
        mixin_kind="before",
    )
    graph.add_file_requirements("/test/three.ivy", [req])
    graph.add_action(
        ActionNode(
            id="check_abc",
            name="check_abc",
            qualified_name="three.check_abc",
            file="/test/three.ivy",
            line=1,
        )
    )
    for i, var in enumerate(("a", "b", "c")):
        graph.add_state_var(
            StateVarNode(
                id=var,
                name=var,
                qualified_name=f"three.{var}",
                file="/test/three.ivy",
                line=10 + i,
                is_relation=False,
            )
        )
        graph.add_edge(req.id, EdgeType.READS, var)
    return graph


def _build_graph_with_out_of_scope_writer():
    """An in-scope action reads ``shared``; an out-of-scope action writes it.

    ``in_act`` lives under ``protocol-testing/p/``, ``out_act`` under
    ``protocol-testing/q/``, so ``protocolFilter="protocol-testing/p/"``
    scopes to ``in_act`` alone while ``shared`` stays an active variable.
    """
    in_file = "/ws/protocol-testing/p/p_stack/in.ivy"
    out_file = "/ws/protocol-testing/q/q_stack/out.ivy"
    graph = ScopedRequirementModel()
    r_in = RequirementNode(
        id=f"{in_file}:5",
        kind="require",
        formula_text="shared = ready",
        line=5,
        col=0,
        file=in_file,
        monitor_action="in_act",
        mixin_kind="before",
    )
    r_out = RequirementNode(
        id=f"{out_file}:9",
        kind="ensure",
        formula_text="shared := done",
        line=9,
        col=0,
        file=out_file,
        monitor_action="out_act",
        mixin_kind="after",
    )
    graph.add_file_requirements(in_file, [r_in])
    graph.add_file_requirements(out_file, [r_out])
    graph.add_action(
        ActionNode(
            id="in_act", name="in_act", qualified_name="p.in_act", file=in_file, line=4
        )
    )
    graph.add_action(
        ActionNode(
            id="out_act",
            name="out_act",
            qualified_name="q.out_act",
            file=out_file,
            line=8,
        )
    )
    graph.add_state_var(
        StateVarNode(
            id="shared",
            name="shared",
            qualified_name="p.shared",
            file=in_file,
            line=1,
            is_relation=False,
        )
    )
    graph.add_edge(r_in.id, EdgeType.READS, "shared")
    graph.add_edge(r_out.id, EdgeType.WRITES, "shared")
    return graph


def _mcp_app_with_graph(tmp_path, graph):
    from ivy_lsp.mcp.startup import start_mcp

    return start_mcp(
        workspace_root=str(tmp_path), requirement_graph=graph, _return_app=True
    )


# ---------------------------------------------------------------------------
# Q4/Q9: one maxItems caps every list, each with its own total
# ---------------------------------------------------------------------------


class TestDependencyGraphCaps:
    def test_max_items_caps_nodes_and_edges_with_both_totals(self):
        """3 nodes and 3 edges, maxItems=2: both cut to 2, both totals 3."""
        server = _FakeServer(_build_graph_with_shared_state())
        result = handle_action_dependency_graph(
            server, {"includeStateVars": True, "maxItems": 2}
        )
        assert len(result["nodes"]) == 2
        assert len(result["edges"]) == 2
        assert result["total_nodes"] == 3
        assert result["total_edges"] == 3
        assert result["truncated"] is True

    def test_default_cuts_edges_at_500_and_leaves_nodes_whole(self):
        """No maxItems: 529 edges cut to 500 with total_edges; 46 nodes uncut."""
        server = _FakeServer(_build_graph_with_many_edges())
        result = handle_action_dependency_graph(server, {})
        assert len(result["edges"]) == 500
        assert result["total_edges"] == 529
        assert len(result["nodes"]) == 46
        assert "total_nodes" not in result
        assert result["truncated"] is True

    def test_max_items_zero_is_uncapped(self):
        """maxItems=0: all 529 edges, no totals, not truncated."""
        server = _FakeServer(_build_graph_with_many_edges())
        result = handle_action_dependency_graph(server, {"maxItems": 0})
        assert len(result["edges"]) == 529
        assert "total_edges" not in result
        assert result["truncated"] is False


class TestStateMachineCaps:
    def test_max_items_caps_nodes_and_transitions_with_both_totals(self):
        """2 nodes and 2 transitions, maxItems=1: both cut to 1, both totals 2."""
        server = _FakeServer(_build_graph_for_state_machine())
        result = handle_state_machine_view(server, {"maxItems": 1})
        assert len(result["nodes"]) == 1
        assert len(result["transitions"]) == 1
        assert result["total_nodes"] == 2
        assert result["total_transitions"] == 2
        assert result["truncated"] is True

    def test_uncut_lists_record_no_total(self):
        """A maxItems above every list's length cuts nothing and records nothing."""
        server = _FakeServer(_build_graph_for_state_machine())
        result = handle_state_machine_view(server, {"maxItems": 10})
        assert "total_nodes" not in result
        assert "total_transitions" not in result
        assert result["truncated"] is False

    def test_default_cuts_transitions_at_500_and_leaves_nodes_whole(self):
        """No maxItems: 529 transitions cut to 500 with total_transitions."""
        server = _FakeServer(_build_graph_with_many_transitions())
        result = handle_state_machine_view(server, {})
        assert len(result["transitions"]) == 500
        assert result["total_transitions"] == 529
        assert len(result["nodes"]) == 46
        assert "total_nodes" not in result
        assert result["truncated"] is True

    def test_non_numeric_max_items_falls_back_to_the_default(self):
        """A non-numeric maxItems behaves as no maxItems: the 500 cut."""
        server = _FakeServer(_build_graph_with_many_transitions())
        result = handle_state_machine_view(server, {"maxItems": "not-a-number"})
        assert len(result["transitions"]) == 500
        assert result["total_transitions"] == 529
        assert "total_nodes" not in result

    def test_max_items_zero_is_uncapped(self):
        """maxItems=0: all 529 transitions, no totals, not truncated."""
        server = _FakeServer(_build_graph_with_many_transitions())
        result = handle_state_machine_view(server, {"maxItems": 0})
        assert len(result["transitions"]) == 529
        assert "total_transitions" not in result
        assert result["truncated"] is False


class TestLayeredOverviewCaps:
    def test_max_items_caps_layers_with_total(self):
        """2 layers, maxItems=1: cut to 1 with total_layers 2."""
        graph = _build_graph()
        graph.add_action(
            ActionNode(
                id="close_conn",
                name="close_conn",
                qualified_name="other.close_conn",
                file="/test/other.ivy",
                line=3,
            )
        )
        server = _FakeServer(graph)
        assert len(handle_layered_overview(server, {})["layers"]) == 2
        result = handle_layered_overview(server, {"maxItems": 1})
        assert len(result["layers"]) == 1
        assert result["total_layers"] == 2
        assert result["truncated"] is True

    def test_default_leaves_layers_whole(self):
        """No maxItems: layers are uncapped and carry no total."""
        server = _FakeServer(_build_graph())
        result = handle_layered_overview(server, {})
        assert "total_layers" not in result


# ---------------------------------------------------------------------------
# Q4: the MCP tool passes max_items into the handler
# ---------------------------------------------------------------------------


class TestMcpPassesMaxItems:
    @pytest.mark.asyncio
    async def test_max_items_caps_state_machine_nodes(self, tmp_path):
        """42 defect 2: max_items=2 caps the three state nodes, total_nodes 3."""
        mcp = _mcp_app_with_graph(tmp_path, _build_graph_with_three_read_vars())
        result = await mcp.call_tool(
            "ivy_visualize", {"mode": "state_machine", "max_items": 2}
        )
        parsed = json.loads(extract_text(result))
        assert len(parsed["nodes"]) == 2
        assert parsed["total_nodes"] == 3
        assert len(parsed["transitions"]) == 2
        assert parsed["total_transitions"] == 9

    @pytest.mark.asyncio
    async def test_max_items_caps_dependency_edges(self, tmp_path):
        """Q4: the dependency graph's edges are capped by max_items too."""
        mcp = _mcp_app_with_graph(tmp_path, _build_graph_with_shared_state())
        result = await mcp.call_tool(
            "ivy_visualize",
            {"mode": "dependencies", "include_state_vars": True, "max_items": 2},
        )
        parsed = json.loads(extract_text(result))
        assert len(parsed["edges"]) == 2
        assert parsed["total_edges"] == 3
        assert parsed["total_nodes"] == 3


# ---------------------------------------------------------------------------
# Q5: transitions come from the scoped actions only
# ---------------------------------------------------------------------------


class TestStateMachineScope:
    def test_out_of_scope_writer_adds_no_transition(self):
        """out_act writes the in-scope variable but is out of scope: no transition."""
        server = _FakeServer(_build_graph_with_out_of_scope_writer())
        result = handle_state_machine_view(
            server, {"protocolFilter": "protocol-testing/p/"}
        )
        assert {n["id"] for n in result["nodes"]} == {"shared"}
        assert {t["action"] for t in result["transitions"]} == {"in_act"}
