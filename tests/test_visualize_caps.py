"""Tests for the graph handlers' ranked view, caps, order and state-machine scope.

Pins engine-landing 60 (Q1, Q4-Q8, Q11, Q12) as 75 reads it (R1-R3, D1-D5).
60 supersedes 57 Q4's "each list capped independently":

- Q1/Q5/Q6: ``dependencies`` and ``state_machine`` return a ranked view. Nodes
  are ordered by degree in the full pair list (ties by id, then type), and the
  zero-degree nodes follow by type, then id. ``maxItems=N`` keeps the first N
  nodes and the pairs among them, capped at N, so no pair names a cut node.
- Q7: ``total_<list>`` is the full length of any list returned shorter, whether
  the cap or the closure shortened it; ``truncated`` says whether any list is.
- Q8/Q12/R2/R3: over ``MAX_RESPONSE_BYTES`` the two graph handlers return the
  largest ranked view that fits, with ``total_<list>`` and never ``totalCount``.
  A view's size is not monotone in N, so the search descends from the start N
  rather than bisecting (engine-landing 65).
- Q4/Q11/R1/D1: every list has a fixed order under any hash seed: layers by key
  and names, guards by source position, a shared-state label by lowest var id.
- 57 Q4/Q9 where 60 keeps them: ``maxItems <= 0`` is uncapped. With no
  ``maxItems`` the graph handlers keep every node and cut pairs at 500, unless
  the backstop applies. Layers have no default cap: a numeric ``maxItems > 0``
  cuts them, and over ``MAX_RESPONSE_BYTES`` ``_cap_response`` cuts them and
  writes ``totalCount``. The MCP tool passes its ``max_items`` in.
- 57 Q5: the state machine's transitions come from the scoped actions only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import ivy_lsp.lsp.visualization as visualization_module
from ivy_lsp.core.analysis.requirement_graph import (
    ActionNode,
    EdgeType,
    PropertyNode,
    RequirementNode,
    StateVarNode,
    node_id,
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
            id="/big_act",
            name="big_act",
            qualified_name="big.big_act",
            file="/test/big.ivy",
            line=1,
            protocol="",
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
                    id=node_id("", var),
                    name=var,
                    qualified_name=f"big.{var}",
                    file="/test/big.ivy",
                    line=10 + i,
                    is_relation=False,
                    protocol="",
                )
            )
            graph.add_edge(req.id, etype, node_id("", var))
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
                id=node_id("", req.monitor_action),
                name=req.monitor_action,
                qualified_name=f"many.{req.monitor_action}",
                file="/test/many.ivy",
                line=req.line,
                protocol="",
            )
        )
    graph.add_state_var(
        StateVarNode(
            id="/shared",
            name="shared",
            qualified_name="many.shared",
            file="/test/many.ivy",
            line=1,
            is_relation=False,
            protocol="",
        )
    )
    for req in reqs:
        etype = EdgeType.WRITES if req.kind == "ensure" else EdgeType.READS
        graph.add_edge(req.id, etype, "/shared")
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
            id="/check_abc",
            name="check_abc",
            qualified_name="three.check_abc",
            file="/test/three.ivy",
            line=1,
            protocol="",
        )
    )
    for i, var in enumerate(("a", "b", "c")):
        graph.add_state_var(
            StateVarNode(
                id=node_id("", var),
                name=var,
                qualified_name=f"three.{var}",
                file="/test/three.ivy",
                line=10 + i,
                is_relation=False,
                protocol="",
            )
        )
        graph.add_edge(req.id, EdgeType.READS, node_id("", var))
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
            id="/in_act",
            name="in_act",
            qualified_name="p.in_act",
            file=in_file,
            line=4,
            protocol="",
        )
    )
    graph.add_action(
        ActionNode(
            id="/out_act",
            name="out_act",
            qualified_name="q.out_act",
            file=out_file,
            line=8,
            protocol="",
        )
    )
    graph.add_state_var(
        StateVarNode(
            id="/shared",
            name="shared",
            qualified_name="p.shared",
            file=in_file,
            line=1,
            is_relation=False,
            protocol="",
        )
    )
    graph.add_edge(r_in.id, EdgeType.READS, "/shared")
    graph.add_edge(r_out.id, EdgeType.WRITES, "/shared")
    return graph


def _mcp_app_with_graph(tmp_path, graph):
    from ivy_lsp.mcp.startup import start_mcp

    return start_mcp(
        workspace_root=str(tmp_path), requirement_graph=graph, _return_app=True
    )


def _build_rw_graph(filepath, actions, state_vars, invariants=()):
    """Build a one-file graph: one ``require`` per action reads and writes vars.

    Requirements go in first, because ``add_file_requirements`` clears the
    file's nodes. Every node is named as its id.

    Args:
        filepath: The file every node lives in.
        actions: ``(action_id, read_var_ids, written_var_ids)`` in insertion
            order.
        state_vars: Variable ids in insertion order.
        invariants: ``(property_id, name, read_var_ids)`` in insertion order.

    Returns:
        The populated graph.
    """
    graph = ScopedRequirementModel()
    reqs = [
        RequirementNode(
            id=f"{filepath}:{line}",
            kind="require",
            formula_text=f"{action_id}_ok",
            line=line,
            col=0,
            file=filepath,
            monitor_action=action_id,
            mixin_kind="before",
        )
        for line, (action_id, _, _) in enumerate(actions, start=1)
    ]
    graph.add_file_requirements(filepath, reqs)
    for i, (action_id, _, _) in enumerate(actions):
        graph.add_action(
            ActionNode(
                id=node_id("", action_id),
                name=action_id,
                qualified_name=f"m.{action_id}",
                file=filepath,
                line=100 + i,
                protocol="",
            )
        )
    for i, var in enumerate(state_vars):
        graph.add_state_var(
            StateVarNode(
                id=node_id("", var),
                name=var,
                qualified_name=f"m.{var}",
                file=filepath,
                line=200 + i,
                is_relation=False,
                protocol="",
            )
        )
    for req, (_, reads, writes) in zip(reqs, actions):
        for var in reads:
            graph.add_edge(req.id, EdgeType.READS, node_id("", var))
        for var in writes:
            graph.add_edge(req.id, EdgeType.WRITES, node_id("", var))
    for i, (prop_id, name, reads) in enumerate(invariants):
        graph.add_property(
            PropertyNode(
                id=prop_id,
                kind="invariant",
                name=name,
                formula_text=f"{name}_holds",
                file=filepath,
                line=300 + i,
            )
        )
        for var in reads:
            graph.add_edge(prop_id, EdgeType.READS, node_id("", var))
    return graph


def _build_closure_graph():
    """Today's independent cut dangles here at maxItems=1 in both graph handlers.

    Dependencies: ``a_hub`` (degree 3), ``b_mid`` (2), ``c_leaf`` (1),
    ``d_idle`` (0, inserted first). State machine: ``v_x`` (3), ``v_y`` (2),
    ``v_z`` (2), while the first action's transition is ``v_z -> v_z``.
    """
    return _build_rw_graph(
        "/test/closure.ivy",
        [
            ("d_idle", [], []),
            ("c_leaf", ["v_z"], []),
            ("b_mid", ["v_y"], ["v_x"]),
            ("a_hub", ["v_x"], ["v_y", "v_z"]),
        ],
        ["v_x", "v_y", "v_z"],
    )


def _build_ranked_dependency_graph():
    """Degrees that reorder once ``writes``/``reads`` edges count.

    ``b_writer`` writes ``x``, which ``a_reader`` and ``c_reader`` read;
    ``a_reader`` also writes ``y`` and ``z``, which nobody reads. Shared-state
    degrees: ``b_writer`` 2, ``a_reader`` 1, ``c_reader`` 1. With
    ``includeStateVars``: ``a_reader`` 4, ``b_writer`` 3, ``x`` 3,
    ``c_reader`` 2, ``y`` 1, ``z`` 1. Inserted in neither order.
    """
    return _build_rw_graph(
        "/test/ranked.ivy",
        [
            ("c_reader", ["x"], []),
            ("a_reader", ["x"], ["y", "z"]),
            ("b_writer", [], ["x"]),
        ],
        ["z", "y", "x"],
    )


def _build_shared_id_dependency_graph():
    """An action and a state variable share the id ``m`` (60 F6, 75 D2).

    ``m`` writes ``v``, which ``w`` reads; ``w`` writes the variable ``m``.
    Under ``includeStateVars`` the ids ``m`` and ``w`` have degree 3, ``v`` 2.
    """
    return _build_rw_graph(
        "/test/shared_id.ivy",
        [("m", [], ["v"]), ("w", ["v"], ["m"])],
        ["v", "m"],
    )


def _build_self_loop_state_graph():
    """``loop_act`` reads only ``a``; ``fan_act`` reads ``b``, writes ``c`` and ``d``.

    Degrees: ``b`` 2, ``a`` 1 (its self-loop counts once), ``c`` 1, ``d`` 1.
    Variables are inserted in reverse id order.
    """
    return _build_rw_graph(
        "/test/self_loop.ivy",
        [("loop_act", ["a"], []), ("fan_act", ["b"], ["c", "d"])],
        ["d", "c", "b", "a"],
    )


def _build_isolated_actions_graph():
    """Two isolated actions, inserted first and in reverse id order.

    ``w1`` writes ``v``, which ``r1`` and ``r2`` read: ``w1`` 2, ``r1`` 1,
    ``r2`` 1, ``m_idle`` and ``z_idle`` 0.
    """
    return _build_rw_graph(
        "/test/isolated.ivy",
        [
            ("z_idle", [], []),
            ("m_idle", [], []),
            ("w1", [], ["v"]),
            ("r2", ["v"], []),
            ("r1", ["v"], []),
        ],
        ["v"],
    )


def _build_invariants_graph():
    """``move`` reads ``p``, writes ``q``; two invariants go in out of id order."""
    return _build_rw_graph(
        "/test/inv.ivy",
        [("move", ["p"], ["q"])],
        ["p", "q"],
        invariants=[
            ("/test/inv.ivy:309", "inv_late", ["p"]),
            ("/test/inv.ivy:301", "inv_early", ["q"]),
        ],
    )


def _build_seed_dependency_graph():
    """Enough string ids that set iteration differs between hash seeds.

    ``w_a`` writes ``zeta``, ``s1`` and ``alpha``; ``w_b`` writes ``s1``;
    ``r_a`` reads ``zeta`` and ``alpha`` (two variables on one pair, 75 D1);
    ``r_b`` and ``r_c`` read ``s1``.
    """
    return _build_rw_graph(
        "/test/seed_dep.ivy",
        [
            ("r_c", ["s1"], []),
            ("w_b", [], ["s1"]),
            ("r_a", ["zeta", "alpha"], []),
            ("w_a", [], ["zeta", "s1", "alpha"]),
            ("r_b", ["s1"], []),
        ],
        ["zeta", "s1", "alpha"],
    )


def _build_seed_state_graph():
    """Two actions over five variables, so transitions come from sets.

    ``act_x`` reads ``p``, ``q``, ``r`` and writes ``s``, ``t``; ``act_y``
    reads ``s`` and writes ``p``. Degrees: ``s`` 4, ``p`` 3, ``t`` 3, ``q`` 2,
    ``r`` 2; one invariant on ``s``.
    """
    return _build_rw_graph(
        "/test/seed_sm.ivy",
        [("act_y", ["s"], ["p"]), ("act_x", ["p", "q", "r"], ["s", "t"])],
        ["t", "r", "q", "p", "s"],
        invariants=[("/test/seed_sm.ivy:300", "inv_s", ["s"])],
    )


def _build_unsorted_layers_graph():
    """Three files whose module prefixes sort differently, inserted out of order.

    Files z_proto/a_proto/m_proto hold modules beta/gamma/alpha; actions and
    state vars go in out of name order.
    """
    z_file = "/test/layers/z_proto.ivy"
    a_file = "/test/layers/a_proto.ivy"
    m_file = "/test/layers/m_proto.ivy"
    graph = ScopedRequirementModel()
    for qualified, filepath in (
        ("beta.send", z_file),
        ("beta.ack", z_file),
        ("gamma.recv", a_file),
        ("gamma.close", a_file),
    ):
        graph.add_action(
            ActionNode(
                id=node_id("", qualified),
                name=qualified.split(".")[1],
                qualified_name=qualified,
                file=filepath,
                line=1,
                protocol="",
            )
        )
    for qualified, filepath in (
        ("alpha.window", m_file),
        ("alpha.credit", m_file),
        ("beta.seq", z_file),
        ("beta.base", z_file),
    ):
        graph.add_state_var(
            StateVarNode(
                id=node_id("", qualified),
                name=qualified.split(".")[1],
                qualified_name=qualified,
                file=filepath,
                line=1,
                is_relation=False,
                protocol="",
            )
        )
    return graph


def _build_guards_graph():
    """``recv``'s guards come from two files, added later-file first.

    The later file's requirements go in line-descending, with an ``ensure``
    (not a guard) among them and two guards on line 5 (cols 8 and 0). The
    earlier file's two guards share file, line and col, and go in
    formula-descending. Only line 9 reads ``g``, which gives ``recv`` its
    one transition.
    """
    later = "/test/guard_b.ivy"
    earlier = "/test/guard_a.ivy"

    def req(rid, kind, text, filepath, line, col=0):
        return RequirementNode(
            id=rid,
            kind=kind,
            formula_text=text,
            line=line,
            col=col,
            file=filepath,
            monitor_action="recv",
            mixin_kind="after" if kind == "ensure" else "before",
        )

    graph = ScopedRequirementModel()
    graph.add_file_requirements(
        later,
        [
            req(f"{later}:9", "require", "b9_guard", later, 9),
            req(f"{later}:7", "ensure", "b7_effect", later, 7),
            req(f"{later}:5:8", "assume", "b5_col8", later, 5, 8),
            req(f"{later}:5", "require", "b5_col0", later, 5),
        ],
    )
    graph.add_file_requirements(
        earlier,
        [
            req(f"{earlier}:20:z", "require", "a20_zz", earlier, 20),
            req(f"{earlier}:20", "require", "a20_aa", earlier, 20),
        ],
    )
    graph.add_action(
        ActionNode(
            id="/recv",
            name="recv",
            qualified_name="g.recv",
            file="/test/guard_actions.ivy",
            line=1,
            protocol="",
        )
    )
    graph.add_state_var(
        StateVarNode(
            id="/g",
            name="g",
            qualified_name="g.g",
            file="/test/guard_actions.ivy",
            line=2,
            is_relation=False,
            protocol="",
        )
    )
    graph.add_edge(f"{later}:9", EdgeType.READS, "/g")
    return graph


def _build_star_with_heavy_isolated_tail(n_readers=600, n_heavy=20):
    """Many light pairs, then heavy isolated nodes (75 R3).

    ``hub`` writes ``v``, which ``n_readers`` actions ``r000``... read: one
    ``hub -> rNNN`` pair each. The ranked order is ``hub``, the readers by id,
    then ``n_heavy`` isolated actions whose file paths run past 1,000
    characters, so the nodes past the readers are heavy and the pairs light.

    Args:
        n_readers: How many actions read ``v``.
        n_heavy: How many isolated actions follow them.

    Returns:
        The populated graph.
    """
    graph = _build_rw_graph(
        "/test/star.ivy",
        [("hub", [], ["v"])] + [(f"r{i:03d}", ["v"], []) for i in range(n_readers)],
        ["v"],
    )
    for i in range(n_heavy):
        action_id = f"z_heavy_{i:02d}"
        graph.add_action(
            ActionNode(
                id=node_id("", action_id),
                name=action_id,
                qualified_name=f"heavy.{action_id}",
                file=f"/test/heavy/{'x' * 1000}_{i:02d}.ivy",
                line=1,
                protocol="",
            )
        )
    return graph


_HEAVY_ACTION = "heavy_" + "h" * 3000


def _build_non_monotone_state_graph():
    """A view's size is not monotone in N here, so 75 F3 does not hold.

    Capping pairs at N in rank order lets N + 1 push a heavy pair out
    (engine-landing 65).

    States rank ``A`` (4), ``B`` (2), ``C`` (2), and the transitions order as
    ``A -> B`` (``act_p``), ``A -> C`` (``act_l1``), ``A -> C`` (``act_l2``),
    ``B -> A`` (the heavy action, whose name and guard run past 3,000
    characters). The view at 2 keeps the heavy transition; the view at 3 caps
    it out again, so it is smaller than the view at 2.
    """
    return _build_rw_graph(
        "/test/non_monotone.ivy",
        [
            ("act_p", ["A"], ["B"]),
            (_HEAVY_ACTION, ["B"], ["A"]),
            ("act_l1", ["A"], ["C"]),
            ("act_l2", ["A"], ["C"]),
        ],
        ["A", "B", "C"],
    )


def _ids(result):
    return [node["id"] for node in result["nodes"]]


def _edges(result):
    return [
        (edge["source"], edge["target"], edge["type"], edge.get("label"))
        for edge in result["edges"]
    ]


def _transitions(result):
    return [(t["source"], t["target"], t["action"]) for t in result["transitions"]]


def _assert_closed(result, pair_key):
    """Every returned pair's endpoints are returned node ids (60's invariant)."""
    kept = set(_ids(result))
    for pair in result[pair_key]:
        assert pair["source"] in kept and pair["target"] in kept, pair


# ---------------------------------------------------------------------------
# 57 Q4/Q9 as 60 Q1/Q7 amend them: one maxItems, a ranked view, its totals
# ---------------------------------------------------------------------------


class TestDependencyGraphCaps:
    def test_max_items_caps_nodes_and_edges_with_both_totals(self):
        """3 nodes and 3 edges, maxItems=2: two nodes and the one edge between them.

        Every node has degree 2, so the order is by id: conn_state, recv_pkt,
        send_pkt. Only the ``reads`` edge conn_state -> recv_pkt joins the
        two kept nodes. Both totals are 3.
        """
        server = _FakeServer(_build_graph_with_shared_state())
        result = handle_action_dependency_graph(
            server, {"includeStateVars": True, "maxItems": 2}
        )
        assert len(result["nodes"]) == 2
        assert _ids(result) == ["/conn_state", "/recv_pkt"]
        assert len(result["edges"]) == 1
        assert _edges(result) == [("/conn_state", "/recv_pkt", "reads", None)]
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
                id="/close_conn",
                name="close_conn",
                qualified_name="other.close_conn",
                file="/test/other.ivy",
                line=3,
                protocol="",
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
        """Q4/60 Q1: max_items=2 keeps two nodes and the one edge between them."""
        mcp = _mcp_app_with_graph(tmp_path, _build_graph_with_shared_state())
        result = await mcp.call_tool(
            "ivy_visualize",
            {"mode": "dependencies", "include_state_vars": True, "max_items": 2},
        )
        parsed = json.loads(extract_text(result))
        assert len(parsed["edges"]) == 1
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
        assert {n["id"] for n in result["nodes"]} == {"/shared"}
        assert {t["action"] for t in result["transitions"]} == {"in_act"}


# ---------------------------------------------------------------------------
# 60 Q1: the ranked view is endpoint-closed at every N
# ---------------------------------------------------------------------------


class TestRankedViewClosure:
    @pytest.mark.parametrize(
        "handler,params,pair_key",
        [
            (handle_action_dependency_graph, {}, "edges"),
            (handle_action_dependency_graph, {"includeStateVars": True}, "edges"),
            (handle_state_machine_view, {}, "transitions"),
        ],
        ids=["dependencies", "dependencies+stateVars", "state_machine"],
    )
    def test_every_kept_pair_names_kept_nodes_at_every_n(
        self, handler, params, pair_key
    ):
        """At maxItems = 1..N+1, pairs close over the kept nodes.

        The kept nodes are a prefix of the full order.
        """
        server = _FakeServer(_build_closure_graph())
        full_ids = _ids(handler(server, {**params, "maxItems": 0}))
        for n in range(1, len(full_ids) + 2):
            result = handler(server, {**params, "maxItems": n})
            assert _ids(result) == full_ids[:n], n
            assert len(result[pair_key]) <= n
            _assert_closed(result, pair_key)


# ---------------------------------------------------------------------------
# 60 Q5, 75 D2: degree in the full pair list, then id, then type
# ---------------------------------------------------------------------------


class TestDegreeRanking:
    def test_dependency_nodes_rank_by_shared_state_degree(self):
        """Without includeStateVars, writes and reads do not count toward degree.

        a_reader and c_reader tie at degree 1 and sort by id.
        """
        server = _FakeServer(_build_ranked_dependency_graph())
        result = handle_action_dependency_graph(server, {})
        assert _ids(result) == ["/b_writer", "/a_reader", "/c_reader"]
        assert _edges(result) == [
            ("/b_writer", "/a_reader", "shared_state", "x"),
            ("/b_writer", "/c_reader", "shared_state", "x"),
        ]

    def test_dependency_writes_and_reads_count_under_include_state_vars(self):
        """With includeStateVars, writes and reads count toward degree.

        a_reader 4, b_writer 3 = x 3 (by id), c_reader 2, y 1 = z 1.
        """
        server = _FakeServer(_build_ranked_dependency_graph())
        result = handle_action_dependency_graph(server, {"includeStateVars": True})
        assert [(n["id"], n["type"]) for n in result["nodes"]] == [
            ("/a_reader", "action"),
            ("/b_writer", "action"),
            ("/x", "stateVar"),
            ("/c_reader", "action"),
            ("/y", "stateVar"),
            ("/z", "stateVar"),
        ]
        assert _edges(result) == [
            ("/a_reader", "/y", "writes", None),
            ("/a_reader", "/z", "writes", None),
            ("/b_writer", "/a_reader", "shared_state", "x"),
            ("/b_writer", "/x", "writes", None),
            ("/b_writer", "/c_reader", "shared_state", "x"),
            ("/x", "/a_reader", "reads", None),
            ("/x", "/c_reader", "reads", None),
        ]

    def test_an_action_and_a_state_var_sharing_an_id_rank_together(self):
        """75 D2: degree is keyed by id, so both nodes with id m rank together.

        The action m lands before the stateVar m because actions are appended
        first and the sort is stable; this test does not pin the type key.
        """
        server = _FakeServer(_build_shared_id_dependency_graph())
        result = handle_action_dependency_graph(server, {"includeStateVars": True})
        assert [(n["id"], n["type"]) for n in result["nodes"]] == [
            ("/m", "action"),
            ("/m", "stateVar"),
            ("/w", "action"),
            ("/v", "stateVar"),
        ]
        assert _edges(result) == [
            ("/m", "/w", "shared_state", "v"),
            ("/m", "/v", "writes", None),
            ("/w", "/m", "writes", None),
            ("/v", "/w", "reads", None),
        ]

    def test_state_machine_self_loop_counts_once(self):
        """A self-loop counts once: b (degree 2) ranks before a (degree 1).

        Counted twice, a would tie b at 2 and win by id.
        """
        server = _FakeServer(_build_self_loop_state_graph())
        result = handle_state_machine_view(server, {})
        assert _ids(result) == ["/b", "/a", "/c", "/d"]
        assert _transitions(result) == [
            ("/b", "/c", "fan_act"),
            ("/b", "/d", "fan_act"),
            ("/a", "/a", "loop_act"),
        ]


# ---------------------------------------------------------------------------
# 60 Q6, 75 D4: zero-degree nodes fill after every connected node
# ---------------------------------------------------------------------------


class TestZeroDegreeFill:
    def test_isolated_actions_appear_only_after_connected_ones(self):
        """Isolated actions inserted first come last, by (type, id), once N > 3."""
        server = _FakeServer(_build_isolated_actions_graph())
        expected = ["/w1", "/r1", "/r2", "/m_idle", "/z_idle"]
        assert _ids(handle_action_dependency_graph(server, {})) == expected
        for n in range(1, len(expected) + 1):
            result = handle_action_dependency_graph(server, {"maxItems": n})
            assert _ids(result) == expected[:n], n

    def test_invariants_appear_only_after_states_and_by_id(self):
        """Invariants are degree 0: after both states, by id, once N > 2."""
        server = _FakeServer(_build_invariants_graph())
        expected = ["/p", "/q", "/test/inv.ivy:301", "/test/inv.ivy:309"]
        assert _ids(handle_state_machine_view(server, {})) == expected
        for n in range(1, len(expected) + 1):
            result = handle_state_machine_view(server, {"maxItems": n})
            assert _ids(result) == expected[:n], n


# ---------------------------------------------------------------------------
# 60 Q7: total_<list> whenever a list is shorter, by the cap or by closure
# ---------------------------------------------------------------------------


class TestTotalsOnClosure:
    def test_state_machine_total_when_closure_alone_shortens_transitions(self):
        """maxItems=3: 3 transitions fit the cap, but b -> d names the cut node d."""
        server = _FakeServer(_build_self_loop_state_graph())
        result = handle_state_machine_view(server, {"maxItems": 3})
        assert result.get("total_transitions") == 3
        assert _ids(result) == ["/b", "/a", "/c"]
        assert _transitions(result) == [
            ("/b", "/c", "fan_act"),
            ("/a", "/a", "loop_act"),
        ]
        assert result["total_nodes"] == 4
        assert result["truncated"] is True

    def test_dependency_total_when_closure_alone_shortens_edges(self):
        """maxItems=2: 2 edges fit the cap, but w1 -> r2 names the cut node r2."""
        server = _FakeServer(_build_isolated_actions_graph())
        result = handle_action_dependency_graph(server, {"maxItems": 2})
        assert result.get("total_edges") == 2
        assert _ids(result) == ["/w1", "/r1"]
        assert _edges(result) == [("/w1", "/r1", "shared_state", "v")]
        assert result["total_nodes"] == 5
        assert result["truncated"] is True


# ---------------------------------------------------------------------------
# 60 Q8/Q12, 75 R2/R3/D5: the graph backstop is the largest ranked view that fits
# ---------------------------------------------------------------------------


class TestGraphBackstop:
    """Each limit is the expected view's size: the largest view that fits."""

    def test_max_items_path_returns_the_largest_fitting_view(self, monkeypatch):
        """maxItems=5 over the limit: the view at 3, as maxItems=3 returns it."""
        server = _FakeServer(_build_ranked_dependency_graph())
        params = {"includeStateVars": True}
        view_3 = handle_action_dependency_graph(server, {**params, "maxItems": 3})
        monkeypatch.setattr(
            visualization_module, "MAX_RESPONSE_BYTES", len(json.dumps(view_3))
        )
        result = handle_action_dependency_graph(server, {**params, "maxItems": 5})
        assert "totalCount" not in result
        assert _ids(result) == ["/a_reader", "/b_writer", "/x"]
        assert _edges(result) == [
            ("/b_writer", "/a_reader", "shared_state", "x"),
            ("/b_writer", "/x", "writes", None),
            ("/x", "/a_reader", "reads", None),
        ]
        assert result["total_nodes"] == 6
        assert result["total_edges"] == 7
        assert result["truncated"] is True
        assert "totalCount" not in result
        _assert_closed(result, "edges")

    def test_no_max_items_path_is_the_max_items_n_view(self, monkeypatch):
        """Q12/R3: no maxItems over the limit is exactly the maxItems=N view (N=4)."""
        server = _FakeServer(_build_ranked_dependency_graph())
        params = {"includeStateVars": True}
        view_4 = handle_action_dependency_graph(server, {**params, "maxItems": 4})
        monkeypatch.setattr(
            visualization_module, "MAX_RESPONSE_BYTES", len(json.dumps(view_4))
        )
        result = handle_action_dependency_graph(server, params)
        assert "totalCount" not in result
        assert _ids(result) == ["/a_reader", "/b_writer", "/x", "/c_reader"]
        assert _edges(result) == [
            ("/b_writer", "/a_reader", "shared_state", "x"),
            ("/b_writer", "/x", "writes", None),
            ("/b_writer", "/c_reader", "shared_state", "x"),
            ("/x", "/a_reader", "reads", None),
        ]
        assert result["total_nodes"] == 6
        assert result["total_edges"] == 7
        assert result["truncated"] is True
        assert "totalCount" not in result
        assert result == view_4
        _assert_closed(result, "edges")

    def test_no_max_items_path_starts_at_the_node_count(self, monkeypatch):
        """Q12: 3 nodes and 9 transitions; the search starts at N=3, not at 9.

        The view at 5 fits, but N stops at the node count: 3 transitions.
        """
        server = _FakeServer(_build_graph_with_three_read_vars())
        view_3 = handle_state_machine_view(server, {"maxItems": 3})
        view_5 = handle_state_machine_view(server, {"maxItems": 5})
        monkeypatch.setattr(
            visualization_module, "MAX_RESPONSE_BYTES", len(json.dumps(view_5))
        )
        result = handle_state_machine_view(server, {})
        assert "totalCount" not in result
        assert _ids(result) == ["/a", "/b", "/c"]
        assert _transitions(result) == [
            ("/a", "/a", "check_abc"),
            ("/a", "/b", "check_abc"),
            ("/a", "/c", "check_abc"),
        ]
        assert "total_nodes" not in result
        assert result["total_transitions"] == 9
        assert result["truncated"] is True
        assert result == view_3
        _assert_closed(result, "transitions")

    def test_no_max_items_backstop_can_return_more_than_500_pairs(self, monkeypatch):
        """R3: the backstop returns the maxItems=N view, even past 500 pairs.

        The default view (621 nodes, 500 pairs) is over the limit because of
        the 20 heavy isolated nodes. The largest view that fits is at N=560:
        ``hub`` and 559 readers, with 559 pairs.
        """
        server = _FakeServer(_build_star_with_heavy_isolated_tail())
        default_view = handle_action_dependency_graph(server, {})
        view_560 = handle_action_dependency_graph(server, {"maxItems": 560})
        limit = len(json.dumps(view_560))
        assert len(default_view["edges"]) == 500
        assert len(json.dumps(default_view)) > limit
        monkeypatch.setattr(visualization_module, "MAX_RESPONSE_BYTES", limit)
        result = handle_action_dependency_graph(server, {})
        assert "totalCount" not in result
        readers = [f"/r{i:03d}" for i in range(559)]
        assert _ids(result) == ["/hub", *readers]
        assert _edges(result) == [("/hub", r, "shared_state", "v") for r in readers]
        assert len(result["edges"]) > 500
        assert result["total_nodes"] == 621
        assert result["total_edges"] == 600
        assert result["truncated"] is True
        assert result == view_560
        _assert_closed(result, "edges")

    def test_unlimited_path_starts_above_the_node_count(self, monkeypatch):
        """R2: maxItems=0, 3 nodes, 9 transitions; the largest fitting view is N=8."""
        server = _FakeServer(_build_graph_with_three_read_vars())
        view_8 = handle_state_machine_view(server, {"maxItems": 8})
        monkeypatch.setattr(
            visualization_module, "MAX_RESPONSE_BYTES", len(json.dumps(view_8))
        )
        result = handle_state_machine_view(server, {"maxItems": 0})
        assert "totalCount" not in result
        assert _ids(result) == ["/a", "/b", "/c"]
        assert _transitions(result) == [
            (f"/{source}", f"/{target}", "check_abc")
            for source in "abc"
            for target in "abc"
            if (source, target) != ("c", "c")
        ]
        assert "total_nodes" not in result
        assert result["total_transitions"] == 9
        assert result["truncated"] is True
        assert "totalCount" not in result
        _assert_closed(result, "transitions")


class TestBackstopOnNonMonotoneSizes:
    """The backstop finds the largest fitting N though size is not monotone in N.

    Capping pairs at N in rank order lets N + 1 push a heavy pair out, so the
    backstop descends from the start N rather than bisecting (60 Q8,
    engine-landing 65).
    """

    @pytest.mark.parametrize(
        "params",
        [{}, {"maxItems": 0}, {"maxItems": 4}],
        ids=["no-maxItems", "maxItems=0", "maxItems=4"],
    )
    def test_returns_the_view_at_3_though_the_view_at_2_is_larger(
        self, monkeypatch, params
    ):
        """The views at 2 and 4 are over the limit, the view at 3 fits: N=3."""
        server = _FakeServer(_build_non_monotone_state_graph())
        sizes = {
            n: len(json.dumps(handle_state_machine_view(server, {"maxItems": n})))
            for n in range(1, 5)
        }
        assert sizes[1] < sizes[3] < sizes[2]
        assert sizes[3] < sizes[4]
        view_3 = handle_state_machine_view(server, {"maxItems": 3})
        monkeypatch.setattr(visualization_module, "MAX_RESPONSE_BYTES", sizes[3])
        result = handle_state_machine_view(server, params)
        assert "totalCount" not in result
        assert _ids(result) == ["/A", "/B", "/C"]
        assert _transitions(result) == [
            ("/A", "/B", "act_p"),
            ("/A", "/C", "act_l1"),
            ("/A", "/C", "act_l2"),
        ]
        assert "total_nodes" not in result
        assert result["total_transitions"] == 4
        assert result["truncated"] is True
        assert result == view_3
        _assert_closed(result, "transitions")


class TestViewSizeModel:
    """The backstop's size model equals ``len(json.dumps(...))`` at every N.

    The descent sizes each candidate N arithmetically and serializes only the
    view it picks (engine-landing 65), so a drift in the model must fail here.
    """

    @pytest.mark.parametrize(
        "builder,handler,params,pair_key",
        [
            (
                _build_non_monotone_state_graph,
                handle_state_machine_view,
                {},
                "transitions",
            ),
            (_build_seed_state_graph, handle_state_machine_view, {}, "transitions"),
            (
                _build_seed_dependency_graph,
                handle_action_dependency_graph,
                {"includeStateVars": True},
                "edges",
            ),
            (
                lambda: _build_star_with_heavy_isolated_tail(6, 3),
                handle_action_dependency_graph,
                {},
                "edges",
            ),
        ],
        ids=["heavy-pair", "invariant", "labels-and-state-vars", "heavy-nodes"],
    )
    def test_model_size_equals_json_dumps_at_every_n(
        self, monkeypatch, builder, handler, params, pair_key
    ):
        """At N = 1..max(nodes, pairs) against maxItems=N, and at the N=0 floor."""
        from ivy_lsp.lsp.viz_graphs import _view_sizes

        server = _FakeServer(builder())
        full = handler(server, {**params, "maxItems": 0})
        nodes, pairs = full["nodes"], full[pair_key]
        top = max(len(nodes), len(pairs))
        model = dict(_view_sizes(nodes, pairs, pair_key, full["scopeInfo"], top))
        assert sorted(model) == list(range(top + 1))
        for n in range(1, top + 1):
            view = handler(server, {**params, "maxItems": n})
            assert model[n] == len(json.dumps(view)), n
        monkeypatch.setattr(visualization_module, "MAX_RESPONSE_BYTES", 1)
        floor = handler(server, {**params, "maxItems": 0})
        assert floor["nodes"] == [] and floor[pair_key] == []
        assert model[0] == len(json.dumps(floor))


# ---------------------------------------------------------------------------
# 60 Q4/Q11, 75 D1: the same result under two hash seeds, in the expected order
# ---------------------------------------------------------------------------

_IVY_LSP_ROOT = Path(__file__).resolve().parent.parent

# Two seeds under which 7dbb448's set iteration differs for both the
# dependency and the state-machine fixture, and 7dbb448 labels w_a -> r_a
# "zeta" under the first.
_HASH_SEEDS = ("0", "1")

_SEED_CHILD = (
    "import json, sys\n"
    "from ivy_lsp.lsp import viz_graphs\n"
    "from tests import test_visualize_caps as caps\n"
    "from tests.test_visualization import _FakeServer\n"
    "server = _FakeServer(getattr(caps, sys.argv[1])())\n"
    "result = getattr(viz_graphs, sys.argv[2])(server, json.loads(sys.argv[3]))\n"
    "print(json.dumps(result, sort_keys=True))\n"
)


def _results_under_hash_seeds(builder, handler, params):
    """Run one handler on one fixture in a child Python per hash seed.

    Args:
        builder: Name of a graph builder in this module.
        handler: Name of a handler in ``ivy_lsp.lsp.viz_graphs``.
        params: The handler's params.

    Returns:
        Each child's ``json.dumps(result, sort_keys=True)``, in seed order.
    """
    outputs = []
    for seed in _HASH_SEEDS:
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        env["PYTHONPATH"] = os.pathsep.join(
            [str(_IVY_LSP_ROOT), str(_IVY_LSP_ROOT / "tests")]
        )
        proc = subprocess.run(
            [sys.executable, "-c", _SEED_CHILD, builder, handler, json.dumps(params)],
            cwd=str(_IVY_LSP_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        outputs.append(proc.stdout.strip().splitlines()[-1])
    return outputs


class TestOrderIndependentOfHashSeed:
    def test_dependencies(self):
        """Nodes, edges and the D1 label (lowest id: alpha) under both seeds."""
        outputs = _results_under_hash_seeds(
            "_build_seed_dependency_graph",
            "handle_action_dependency_graph",
            {"includeStateVars": True},
        )
        assert outputs[0] == outputs[1]
        for output in outputs:
            result = json.loads(output)
            assert _ids(result) == [
                "/w_a",
                "/s1",
                "/r_a",
                "/r_b",
                "/r_c",
                "/w_b",
                "/alpha",
                "/zeta",
            ]
            assert _edges(result) == [
                ("/w_a", "/s1", "writes", None),
                ("/w_a", "/r_a", "shared_state", "alpha"),
                ("/w_a", "/r_b", "shared_state", "s1"),
                ("/w_a", "/r_c", "shared_state", "s1"),
                ("/w_a", "/alpha", "writes", None),
                ("/w_a", "/zeta", "writes", None),
                ("/s1", "/r_b", "reads", None),
                ("/s1", "/r_c", "reads", None),
                ("/w_b", "/s1", "writes", None),
                ("/w_b", "/r_b", "shared_state", "s1"),
                ("/w_b", "/r_c", "shared_state", "s1"),
                ("/alpha", "/r_a", "reads", None),
                ("/zeta", "/r_a", "reads", None),
            ]

    def test_state_machine(self):
        """States by degree, the invariant last, transitions by endpoint rank."""
        outputs = _results_under_hash_seeds(
            "_build_seed_state_graph", "handle_state_machine_view", {}
        )
        assert outputs[0] == outputs[1]
        for output in outputs:
            result = json.loads(output)
            assert _ids(result) == [
                "/s",
                "/p",
                "/t",
                "/q",
                "/r",
                "/test/seed_sm.ivy:300",
            ]
            assert _transitions(result) == [
                ("/s", "/p", "act_y"),
                ("/p", "/s", "act_x"),
                ("/p", "/t", "act_x"),
                ("/q", "/s", "act_x"),
                ("/q", "/t", "act_x"),
                ("/r", "/s", "act_x"),
                ("/r", "/t", "act_x"),
            ]

    def test_layers(self):
        """Layers by file, names sorted, under both seeds.

        On an ``add_state_var`` fixture the layers code iterates no set, so the
        two seeds agree even with layers unsorted; the explicit order is what
        pins the sort.
        """
        outputs = _results_under_hash_seeds(
            "_build_unsorted_layers_graph", "handle_layered_overview", {}
        )
        assert outputs[0] == outputs[1]
        for output in outputs:
            result = json.loads(output)
            assert [
                (layer["file"], layer["actions"], layer["stateVars"])
                for layer in result["layers"]
            ] == [
                ("/test/layers/a_proto.ivy", ["close", "recv"], []),
                ("/test/layers/m_proto.ivy", [], ["credit", "window"]),
                ("/test/layers/z_proto.ivy", ["ack", "send"], ["base", "seq"]),
            ]


# ---------------------------------------------------------------------------
# 60 Q11: layers sorted by key, names sorted, then today's cap
# ---------------------------------------------------------------------------


class TestLayersSorted:
    def test_group_by_file(self):
        """Inserted z, a, m: returned a, m, z, each layer's names sorted."""
        server = _FakeServer(_build_unsorted_layers_graph())
        result = handle_layered_overview(server, {"groupBy": "file"})
        assert result["layers"] == [
            {
                "file": "/test/layers/a_proto.ivy",
                "module": None,
                "actions": ["close", "recv"],
                "stateVars": [],
                "requirements": 0,
            },
            {
                "file": "/test/layers/m_proto.ivy",
                "module": None,
                "actions": [],
                "stateVars": ["credit", "window"],
                "requirements": 0,
            },
            {
                "file": "/test/layers/z_proto.ivy",
                "module": None,
                "actions": ["ack", "send"],
                "stateVars": ["base", "seq"],
                "requirements": 0,
            },
        ]

    def test_group_by_module(self):
        """Inserted beta, gamma, alpha: returned alpha, beta, gamma."""
        server = _FakeServer(_build_unsorted_layers_graph())
        result = handle_layered_overview(server, {"groupBy": "module"})
        assert [
            (layer["module"], layer["actions"], layer["stateVars"])
            for layer in result["layers"]
        ] == [
            ("alpha", [], ["credit", "window"]),
            ("beta", ["ack", "send"], ["base", "seq"]),
            ("gamma", ["close", "recv"], []),
        ]

    def test_max_items_keeps_the_first_sorted_layer(self):
        """maxItems=1 after the sort: a_proto, total_layers 3, truncated."""
        server = _FakeServer(_build_unsorted_layers_graph())
        result = handle_layered_overview(server, {"maxItems": 1})
        assert [layer["file"] for layer in result["layers"]] == [
            "/test/layers/a_proto.ivy"
        ]
        assert result["total_layers"] == 3
        assert result["truncated"] is True


# ---------------------------------------------------------------------------
# 75 R1: guards in source order
# ---------------------------------------------------------------------------


class TestGuardsInSourceOrder:
    def test_guards_sort_by_file_line_col_then_formula(self):
        """Guards come back in (file, line, col, text) order.

        They were added later file first, and line-descending within it.
        """
        server = _FakeServer(_build_guards_graph())
        result = handle_state_machine_view(server, {})
        assert result["transitions"] == [
            {
                "source": "/g",
                "target": "/g",
                "action": "recv",
                "guards": ["a20_aa", "a20_zz", "b5_col0", "b5_col8", "b9_guard"],
            }
        ]
