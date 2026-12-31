"""Small requirement graphs for the views that draw them, and a server for one."""

from __future__ import annotations

from ivy_lsp.core.analysis.requirement_graph import (
    ActionNode,
    EdgeType,
    PropertyNode,
    RequirementNode,
    StateVarNode,
    node_id,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.semantic.nodes import RfcRequirement
from tests.helpers.declaring_model import declaring_model


class GraphServer:
    """An editor's server that holds one graph.

    Args:
        graph: The graph; None gives a server with no index and no model.
    """

    def __init__(self, graph=None):
        self.indexer = type("I", (), {"requirement_graph": graph})() if graph else None
        self.initializing = False
        self.workspace_root = ""
        self.exclude_paths = ()
        # Orphans are judged against the model: it declares the graph's actions.
        self.semantic_model = declaring_model(graph) if graph else None


def two_action_graph() -> ScopedRequirementModel:
    """Build a small graph for testing: two actions, one state variable."""
    graph = ScopedRequirementModel()
    # Add requirements FIRST — add_file_requirements() calls remove_file()
    # internally, which deletes all nodes from that filepath.  Actions and
    # state vars must be added AFTER so they are not wiped out.
    r1 = RequirementNode(
        id="/test/quic.ivy:12",
        kind="require",
        formula_text="conn_state(C) = open",
        line=12,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="send_pkt",
        mixin_kind="before",
        bracket_tags=["rfc9000:4.1"],
    )
    r2 = RequirementNode(
        id="/test/quic.ivy:15",
        kind="ensure",
        formula_text="sent(C, P)",
        line=15,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="send_pkt",
        mixin_kind="after",
    )
    graph.add_file_requirements("/test/quic.ivy", [r1, r2])
    graph.add_action(
        ActionNode(
            id="/send_pkt",
            name="send_pkt",
            qualified_name="quic.send_pkt",
            file="/test/quic.ivy",
            line=10,
            protocol="",
        )
    )
    graph.add_action(
        ActionNode(
            id="/recv_pkt",
            name="recv_pkt",
            qualified_name="quic.recv_pkt",
            file="/test/quic.ivy",
            line=20,
            protocol="",
        )
    )
    graph.add_state_var(
        StateVarNode(
            id="/sent",
            name="sent",
            qualified_name="quic.sent",
            file="/test/quic.ivy",
            line=5,
            is_relation=True,
            protocol="",
        )
    )
    graph.add_edge(r1.id, EdgeType.READS, "/sent")
    return graph


def shared_state_graph() -> ScopedRequirementModel:
    """Build a graph where two actions share a state variable."""
    graph = ScopedRequirementModel()
    # Requirements FIRST (add_file_requirements calls remove_file internally)
    r1 = RequirementNode(
        id="/test/quic.ivy:15",
        kind="ensure",
        formula_text="conn_state(C) = sending",
        line=15,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="send_pkt",
        mixin_kind="after",
    )
    r2 = RequirementNode(
        id="/test/quic.ivy:25",
        kind="require",
        formula_text="conn_state(C) = open",
        line=25,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="recv_pkt",
        mixin_kind="before",
    )
    graph.add_file_requirements("/test/quic.ivy", [r1, r2])
    graph.add_action(
        ActionNode(
            id="/send_pkt",
            name="send_pkt",
            qualified_name="quic.send_pkt",
            file="/test/quic.ivy",
            line=10,
            protocol="",
        )
    )
    graph.add_action(
        ActionNode(
            id="/recv_pkt",
            name="recv_pkt",
            qualified_name="quic.recv_pkt",
            file="/test/quic.ivy",
            line=20,
            protocol="",
        )
    )
    graph.add_state_var(
        StateVarNode(
            id="/conn_state",
            name="conn_state",
            qualified_name="quic.conn_state",
            file="/test/quic.ivy",
            line=3,
            is_relation=False,
            protocol="",
        )
    )
    graph.add_edge("/send_pkt", EdgeType.WRITES, "/conn_state")
    graph.add_edge(r2.id, EdgeType.READS, "/conn_state")
    return graph


def state_machine_graph() -> ScopedRequirementModel:
    """Build a graph suitable for state machine view testing.

    Contains:
    - Two actions: send_pkt (writes conn_state), recv_pkt (reads conn_state)
    - One state var: conn_state
    - A require guard on recv_pkt (conn_state = open)
    - An assume guard on recv_pkt (conn_state ~= closed)
    - A property (invariant) that reads conn_state
    """
    graph = ScopedRequirementModel()

    # Requirements FIRST (add_file_requirements calls remove_file internally)
    r1 = RequirementNode(
        id="/test/quic.ivy:15",
        kind="ensure",
        formula_text="conn_state(C) := sending",
        line=15,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="send_pkt",
        mixin_kind="after",
    )
    r2 = RequirementNode(
        id="/test/quic.ivy:25",
        kind="require",
        formula_text="conn_state(C) = open",
        line=25,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="recv_pkt",
        mixin_kind="before",
    )
    r3 = RequirementNode(
        id="/test/quic.ivy:26",
        kind="assume",
        formula_text="conn_state(C) ~= closed",
        line=26,
        start_col=0,
        file="/test/quic.ivy",
        monitor_action="recv_pkt",
        mixin_kind="before",
    )
    graph.add_file_requirements("/test/quic.ivy", [r1, r2, r3])

    graph.add_action(
        ActionNode(
            id="/send_pkt",
            name="send_pkt",
            qualified_name="quic.send_pkt",
            file="/test/quic.ivy",
            line=10,
            protocol="",
        )
    )
    graph.add_action(
        ActionNode(
            id="/recv_pkt",
            name="recv_pkt",
            qualified_name="quic.recv_pkt",
            file="/test/quic.ivy",
            line=20,
            protocol="",
        )
    )
    graph.add_state_var(
        StateVarNode(
            id="/conn_state",
            name="conn_state",
            qualified_name="quic.conn_state",
            file="/test/quic.ivy",
            line=3,
            is_relation=False,
            protocol="",
        )
    )
    graph.add_edge("/send_pkt", EdgeType.WRITES, "/conn_state")
    graph.add_edge(r2.id, EdgeType.READS, "/conn_state")
    graph.add_edge(r3.id, EdgeType.READS, "/conn_state")

    # Property (invariant) that reads conn_state
    prop = PropertyNode(
        id="/test/quic.ivy:50",
        kind="invariant",
        name="conn_valid",
        formula_text="forall C. conn_state(C) ~= invalid",
        file="/test/quic.ivy",
        line=50,
    )
    graph.add_property(prop)
    graph.add_edge(prop.id, EdgeType.READS, "/conn_state")

    return graph


def three_read_vars_graph():
    """One action reading three variables: three state nodes, nine transitions."""
    graph = ScopedRequirementModel()
    req = RequirementNode(
        id="/test/three.ivy:1",
        kind="require",
        formula_text="a = b & b = c",
        line=1,
        start_col=0,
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


def tagged_graph():
    """Build a graph whose one ``require`` carries an RFC tag, over two actions."""
    graph = ScopedRequirementModel()
    r1 = RequirementNode(
        id="/test/q.ivy:12",
        kind="require",
        formula_text="x > 0",
        line=12,
        start_col=0,
        file="/test/q.ivy",
        monitor_action="send",
        mixin_kind="before",
        bracket_tags=["rfc9000:4.1"],
    )
    r2 = RequirementNode(
        id="/test/q.ivy:15",
        kind="ensure",
        formula_text="sent(C, P)",
        line=15,
        start_col=0,
        file="/test/q.ivy",
        monitor_action="send",
        mixin_kind="after",
    )
    graph.add_file_requirements("/test/q.ivy", [r1, r2])
    graph.add_action(
        ActionNode(
            id="/send",
            name="send",
            qualified_name="quic.send",
            file="/test/q.ivy",
            line=10,
            protocol="",
        )
    )
    graph.add_action(
        ActionNode(
            id="/recv",
            name="recv",
            qualified_name="quic.recv",
            file="/test/q.ivy",
            line=20,
            protocol="",
        )
    )
    graph.add_state_var(
        StateVarNode(
            id="/conn_open",
            name="conn_open",
            qualified_name="quic.conn_open",
            file="/test/q.ivy",
            line=5,
            is_relation=False,
            protocol="",
        )
    )
    graph.add_edge(r1.id, EdgeType.READS, "conn_open")
    return graph


def rfc_gaps_graph():
    """Build :func:`tagged_graph` with two RFC requirements loaded."""
    graph = tagged_graph()
    graph.add_rfc_requirement(
        RfcRequirement(
            id="rfc9000:4.1",
            rfc="RFC9000",
            section="4.1",
            text="Connection must be open",
            level="MUST",
        )
    )
    graph.add_rfc_requirement(
        RfcRequirement(
            id="rfc9000:8.1",
            rfc="RFC9000",
            section="8.1",
            text="Must validate address",
            level="MUST",
        )
    )
    return graph
