"""Tests for MCP visualization tool wrappers.

Tests the consolidated MCP tools: ivy_model_summary (detail="summary"|"requirements"),
ivy_visualize (mode="dependencies"|"state_machine"|"layers"),
and ivy_coverage (mode="gaps").

Uses FastMCP.call_tool() for integration-level testing of tool
registration, parameter passing, and JSON output.
"""

import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ivy_lsp.core.analysis.requirement_graph import (
    ActionNode,
    EdgeType,
    RequirementNode,
    StateVarNode,
    node_id,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.semantic.nodes import RfcRequirement
from tests.helpers.declaring_model import declaring_model
from tests.helpers.kept_wholes import kept_files, session_folder
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.reply import reply_text

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_test_graph() -> ScopedRequirementModel:
    """Build a small requirement graph for MCP tool testing."""
    graph = ScopedRequirementModel()
    # Requirements FIRST (add_file_requirements calls remove_file internally)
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
    graph.add_edge(r1.id, EdgeType.READS, "/conn_open")
    return graph


def _build_graph_with_rfc_gaps() -> ScopedRequirementModel:
    """Build a graph with RFC coverage gaps for coverage_gaps testing."""
    graph = _build_test_graph()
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


def _get_mcp_app(requirement_graph=None, workspace_root="/tmp/test-workspace"):
    """Create a FastMCP app with visualization tools registered, without running."""
    from ivy_lsp.mcp.startup import start_mcp

    # Orphans are judged against the model: it declares the graph's actions.
    return start_mcp(
        workspace_root=workspace_root,
        semantic_model=(
            declaring_model(requirement_graph) if requirement_graph else None
        ),
        requirement_graph=requirement_graph,
        _return_app=True,
    )


# ---------------------------------------------------------------------------
# Test: start_mcp accepts requirement_graph parameter
# ---------------------------------------------------------------------------


class TestStartMcpSignature:
    def test_start_mcp_accepts_requirement_graph(self):
        """start_mcp() should accept a requirement_graph keyword argument."""
        mcp = _get_mcp_app(requirement_graph=None)
        assert mcp is not None

    def test_start_mcp_accepts_graph_instance(self):
        """start_mcp() should accept a real RequirementGraph instance."""
        graph = _build_test_graph()
        mcp = _get_mcp_app(requirement_graph=graph)
        assert mcp is not None


# ---------------------------------------------------------------------------
# Test: consolidated visualization tools are registered
# ---------------------------------------------------------------------------


class TestToolRegistration:
    @pytest.mark.asyncio
    async def test_visualization_tools_registered(self):
        """Consolidated visualization tools should appear in list_tools()."""
        mcp = _get_mcp_app(requirement_graph=_build_test_graph())
        tools = await mcp.list_tools()
        tool_names = {t.name for t in tools}
        assert "ivy_visualize" in tool_names
        assert "ivy_coverage" in tool_names

    @pytest.mark.asyncio
    async def test_existing_tools_still_registered(self):
        """Pre-existing tools like ivy_verify should still be present."""
        mcp = _get_mcp_app(requirement_graph=_build_test_graph())
        tools = await mcp.list_tools()
        tool_names = {t.name for t in tools}
        assert "ivy_verify" in tool_names
        assert "ivy_diagnostics" in tool_names
        assert "ivy_status" in tool_names


# ---------------------------------------------------------------------------
# Test: ivy_model_summary (detail="requirements") — formerly ivy_action_requirements
# ---------------------------------------------------------------------------


class TestIvyActionRequirementsTool:
    @pytest.mark.asyncio
    async def test_returns_valid_json(self):
        """Tool should return a parseable JSON string."""
        mcp = _get_mcp_app(requirement_graph=_build_test_graph())
        result = await mcp.call_tool("ivy_visualize", {"mode": "requirements"})
        # call_tool returns content blocks; extract text
        text = _extract_text(result)
        parsed = json.loads(text)
        assert isinstance(parsed["actions"], list)
        assert parsed["modelReady"] is True

    @pytest.mark.asyncio
    async def test_returns_all_actions_when_no_filter(self):
        """Without filters, all actions should be returned."""
        mcp = _get_mcp_app(requirement_graph=_build_test_graph())
        result = await mcp.call_tool("ivy_visualize", {"mode": "requirements"})
        parsed = json.loads(_extract_text(result))
        names = {a["actionName"] for a in parsed["actions"]}
        assert "send" in names
        assert "recv" in names

    @pytest.mark.asyncio
    async def test_action_name_filter(self):
        """Filtering by action_name should return only matching actions."""
        mcp = _get_mcp_app(requirement_graph=_build_test_graph())
        result = await mcp.call_tool(
            "ivy_visualize", {"mode": "requirements", "action_name": "send"}
        )
        parsed = json.loads(_extract_text(result))
        assert len(parsed["actions"]) == 1
        assert parsed["actions"][0]["actionName"] == "send"

    @pytest.mark.asyncio
    async def test_missing_graph_returns_empty(self):
        """When no requirement_graph is provided, modelReady should be False."""
        mcp = _get_mcp_app(requirement_graph=None)
        result = await mcp.call_tool("ivy_visualize", {"mode": "requirements"})
        parsed = json.loads(_extract_text(result))
        assert parsed["modelReady"] is False
        assert parsed["actions"] == []


# ---------------------------------------------------------------------------
# Test: ivy_model_summary (detail="summary") — formerly ivy_model_summary
# ---------------------------------------------------------------------------


class TestIvyModelSummaryTool:
    @pytest.mark.asyncio
    async def test_returns_valid_json(self):
        """Tool should return a parseable JSON string with rows and totals."""
        mcp = _get_mcp_app(requirement_graph=_build_test_graph())
        result = await mcp.call_tool("ivy_visualize", {"mode": "summary"})
        parsed = json.loads(_extract_text(result))
        assert isinstance(parsed["rows"], list)
        assert "totals" in parsed

    @pytest.mark.asyncio
    async def test_row_per_action(self):
        """Each action should produce one row."""
        mcp = _get_mcp_app(requirement_graph=_build_test_graph())
        result = await mcp.call_tool("ivy_visualize", {"mode": "summary"})
        parsed = json.loads(_extract_text(result))
        assert len(parsed["rows"]) == 2

    @pytest.mark.asyncio
    async def test_totals_correct(self):
        """Totals should reflect the graph contents."""
        mcp = _get_mcp_app(requirement_graph=_build_test_graph())
        result = await mcp.call_tool("ivy_visualize", {"mode": "summary"})
        parsed = json.loads(_extract_text(result))
        assert parsed["totals"]["actions"] == 2
        assert parsed["totals"]["requirements"] == 2

    @pytest.mark.asyncio
    async def test_missing_graph_returns_empty(self):
        """When no requirement_graph is provided, rows should be empty."""
        mcp = _get_mcp_app(requirement_graph=None)
        result = await mcp.call_tool("ivy_visualize", {"mode": "summary"})
        parsed = json.loads(_extract_text(result))
        assert parsed["rows"] == []
        assert parsed["totals"]["actions"] == 0


# ---------------------------------------------------------------------------
# Test: ivy_coverage (mode="gaps") — formerly ivy_coverage_gaps
# ---------------------------------------------------------------------------


class TestIvyCoverageGapsTool:
    @pytest.mark.asyncio
    async def test_returns_valid_json(self):
        """Tool should return parseable JSON with gap categories."""
        graph = _build_graph_with_rfc_gaps()
        mcp = _get_mcp_app(requirement_graph=graph)
        result = await mcp.call_tool("ivy_coverage", {"mode": "gaps"})
        parsed = json.loads(_extract_text(result))
        assert isinstance(parsed["unguardedStateVars"], list)
        assert isinstance(parsed["uncoveredRfcRequirements"], list)
        assert isinstance(parsed["orphanRequirements"], list)
        assert "summary" in parsed

    @pytest.mark.asyncio
    async def test_the_manifests_requirements_are_listed_and_counted(self, tmp_path):
        """The graph's own requirements are neither."""
        protocol = tmp_path / "protocol-testing" / "quic"
        protocol.mkdir(parents=True)
        (protocol / "quic_requirements.yaml").write_text(
            "rfc: RFC9000\nrequirements:\n"
            "  rfc9000:5.1:\n    text: t\n    section: '5.1'\n    level: MUST\n"
        )
        mcp = _get_mcp_app(
            requirement_graph=_build_graph_with_rfc_gaps(), workspace_root=str(tmp_path)
        )

        result = await mcp.call_tool("ivy_coverage", {"mode": "gaps"})

        parsed = json.loads(_extract_text(result))
        assert [r["id"] for r in parsed["uncoveredRfcRequirements"]] == ["rfc9000:5.1"]
        s = parsed["summary"]
        assert s["totalActions"] == 2
        assert s["totalRequirements"] == 2
        assert s["totalRfcReqs"] == 1

    @pytest.mark.asyncio
    async def test_missing_graph_returns_empty(self):
        """When no requirement_graph is provided, all gaps should be empty."""
        mcp = _get_mcp_app(requirement_graph=None)
        result = await mcp.call_tool("ivy_coverage", {"mode": "gaps"})
        parsed = json.loads(_extract_text(result))
        assert parsed["unguardedStateVars"] == []
        assert parsed["summary"]["totalActions"] == 0

    @pytest.mark.asyncio
    async def test_gap_lines_are_one_based_and_ids_stay_keys(self):
        mcp = _get_mcp_app(requirement_graph=_build_graph_for_one_based_gap_lines())
        result = await mcp.call_tool("ivy_coverage", {"mode": "gaps"})
        parsed = json.loads(_extract_text(result))

        assert {v["name"]: v["line"] for v in parsed["unguardedStateVars"]} == {
            "retries": 8,
            "phantom": 0,
        }
        # A requirement id is a graph key, not a location: it is not shifted.
        assert [(o["id"], o["line"]) for o in parsed["orphanRequirements"]] == [
            ("/test/orphan.ivy:40", 41)
        ]

    @pytest.mark.asyncio
    async def test_reply_names_its_reading_in_scope_reading_alone(self):
        """No scopeInfo, no patternCoverage and no edges note beside scope_reading."""
        mcp = _get_mcp_app(requirement_graph=_build_graph_with_rfc_gaps())
        result = await mcp.call_tool("ivy_coverage", {"mode": "gaps"})
        parsed = json.loads(_extract_text(result))

        assert "scope_reading" in parsed
        assert "scopeInfo" not in parsed
        assert "patternCoverage" not in parsed
        assert not any(
            "No cross-reference edges" in note for note in parsed.get("notes", [])
        )


def _build_graph_for_one_based_gap_lines() -> ScopedRequirementModel:
    """``_build_test_graph`` plus gap rows on known 0-based engine lines.

    ``retries`` (line 7) and ``phantom`` (no symbol: ``file=""``, line 0) are
    state variables no requirement reads; the requirement at
    ``/test/orphan.ivy:40`` monitors an action the graph does not hold.
    """
    graph = _build_test_graph()
    graph.add_file_requirements(
        "/test/orphan.ivy",
        [
            RequirementNode(
                id="/test/orphan.ivy:40",
                kind="require",
                formula_text="y > 0",
                line=40,
                start_col=0,
                file="/test/orphan.ivy",
                monitor_action="missing",
                mixin_kind="before",
            )
        ],
    )
    for var_id, file, line in (("retries", "/test/q.ivy", 7), ("phantom", "", 0)):
        graph.add_state_var(
            StateVarNode(
                id=node_id("", var_id),
                name=var_id,
                qualified_name=var_id,
                file=file,
                line=line,
                is_relation=False,
                protocol="",
            )
        )
    return graph


# ---------------------------------------------------------------------------
# Helpers: richer graph for visualization tools (dependency graph / state machine)
# ---------------------------------------------------------------------------


def _build_dependency_graph() -> ScopedRequirementModel:
    """Build a graph with READS and WRITES edges for dependency graph tests.

    Graph shape:
    - action "send" has r1 (require, before) that READS "conn_open"
    - action "send" has r2 (ensure, after) and WRITES "pkt_sent"
    - action "recv" has r3 (require, before) that READS "pkt_sent"
    This creates a dependency edge: send -> recv via "pkt_sent".
    """
    graph = ScopedRequirementModel()
    # Requirements FIRST (add_file_requirements calls remove_file internally)
    r1 = RequirementNode(
        id="/test/q.ivy:12",
        kind="require",
        formula_text="conn_open",
        line=12,
        start_col=0,
        file="/test/q.ivy",
        monitor_action="send",
        mixin_kind="before",
    )
    r2 = RequirementNode(
        id="/test/q.ivy:15",
        kind="ensure",
        formula_text="pkt_sent",
        line=15,
        start_col=0,
        file="/test/q.ivy",
        monitor_action="send",
        mixin_kind="after",
    )
    r3 = RequirementNode(
        id="/test/q.ivy:22",
        kind="require",
        formula_text="pkt_sent",
        line=22,
        start_col=0,
        file="/test/q.ivy",
        monitor_action="recv",
        mixin_kind="before",
    )
    graph.add_file_requirements("/test/q.ivy", [r1, r2, r3])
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
    graph.add_state_var(
        StateVarNode(
            id="/pkt_sent",
            name="pkt_sent",
            qualified_name="quic.pkt_sent",
            file="/test/q.ivy",
            line=6,
            is_relation=False,
            protocol="",
        )
    )
    # send reads conn_open, writes pkt_sent
    graph.add_edge(r1.id, EdgeType.READS, "/conn_open")
    graph.add_edge("/send", EdgeType.WRITES, "/pkt_sent")
    # recv reads pkt_sent
    graph.add_edge(r3.id, EdgeType.READS, "/pkt_sent")
    return graph


# ---------------------------------------------------------------------------
# Test: consolidated tools are all registered
# ---------------------------------------------------------------------------


class TestVisualizationToolRegistration:
    @pytest.mark.asyncio
    async def test_consolidated_visualization_tools_registered(self):
        """All consolidated visualization tools should appear in list_tools()."""
        mcp = _get_mcp_app(requirement_graph=_build_test_graph())
        tools = await mcp.list_tools()
        tool_names = {t.name for t in tools}
        assert "ivy_visualize" in tool_names
        assert "ivy_coverage" in tool_names


# ---------------------------------------------------------------------------
# Test: ivy_visualize (mode="dependencies") — formerly ivy_action_dependency_graph
# ---------------------------------------------------------------------------


class TestIvyActionDependencyGraphTool:
    @pytest.mark.asyncio
    async def test_returns_valid_json(self):
        """Tool should return parseable JSON with nodes and edges."""
        mcp = _get_mcp_app(requirement_graph=_build_dependency_graph())
        result = await mcp.call_tool("ivy_visualize", {"mode": "dependencies"})
        parsed = json.loads(_extract_text(result))
        assert isinstance(parsed["nodes"], list)
        assert isinstance(parsed["edges"], list)

    @pytest.mark.asyncio
    async def test_action_nodes_present(self):
        """Both actions should appear as nodes in the dependency graph."""
        mcp = _get_mcp_app(requirement_graph=_build_dependency_graph())
        result = await mcp.call_tool("ivy_visualize", {"mode": "dependencies"})
        parsed = json.loads(_extract_text(result))
        node_ids = {n["id"] for n in parsed["nodes"] if n["type"] == "action"}
        assert "/send" in node_ids
        assert "/recv" in node_ids

    @pytest.mark.asyncio
    async def test_shared_state_edge(self):
        """An edge from send to recv via pkt_sent should exist."""
        mcp = _get_mcp_app(requirement_graph=_build_dependency_graph())
        result = await mcp.call_tool("ivy_visualize", {"mode": "dependencies"})
        parsed = json.loads(_extract_text(result))
        shared_edges = [e for e in parsed["edges"] if e["type"] == "shared_state"]
        assert len(shared_edges) >= 1
        edge = shared_edges[0]
        assert edge["source"] == "/send"
        assert edge["target"] == "/recv"

    @pytest.mark.asyncio
    async def test_include_state_vars(self):
        """With include_state_vars=True, state var nodes should appear."""
        mcp = _get_mcp_app(requirement_graph=_build_dependency_graph())
        result = await mcp.call_tool(
            "ivy_visualize", {"mode": "dependencies", "include_state_vars": True}
        )
        parsed = json.loads(_extract_text(result))
        state_var_nodes = [n for n in parsed["nodes"] if n["type"] == "stateVar"]
        assert len(state_var_nodes) >= 1
        state_var_names = {n["label"] for n in state_var_nodes}
        assert "pkt_sent" in state_var_names

    @pytest.mark.asyncio
    async def test_missing_graph_returns_empty(self):
        """When no requirement_graph is provided, nodes/edges should be empty."""
        mcp = _get_mcp_app(requirement_graph=None)
        result = await mcp.call_tool("ivy_visualize", {"mode": "dependencies"})
        parsed = json.loads(_extract_text(result))
        assert parsed["nodes"] == []
        assert parsed["edges"] == []


# ---------------------------------------------------------------------------
# Test: ivy_visualize (mode="state_machine") — formerly ivy_state_machine_view
# ---------------------------------------------------------------------------


class TestIvyStateMachineViewTool:
    @pytest.mark.asyncio
    async def test_returns_valid_json(self):
        """Tool should return parseable JSON with nodes and transitions."""
        mcp = _get_mcp_app(requirement_graph=_build_dependency_graph())
        result = await mcp.call_tool("ivy_visualize", {"mode": "state_machine"})
        parsed = json.loads(_extract_text(result))
        assert isinstance(parsed["nodes"], list)
        assert isinstance(parsed["transitions"], list)

    @pytest.mark.asyncio
    async def test_state_nodes_present(self):
        """Active state variables should appear as state nodes."""
        mcp = _get_mcp_app(requirement_graph=_build_dependency_graph())
        result = await mcp.call_tool("ivy_visualize", {"mode": "state_machine"})
        parsed = json.loads(_extract_text(result))
        state_nodes = [n for n in parsed["nodes"] if n["type"] == "state"]
        state_labels = {n["label"] for n in state_nodes}
        # conn_open is read, pkt_sent is read and written
        assert "pkt_sent" in state_labels
        assert "conn_open" in state_labels

    @pytest.mark.asyncio
    async def test_transitions_include_action(self):
        """Transitions should reference the action name."""
        mcp = _get_mcp_app(requirement_graph=_build_dependency_graph())
        result = await mcp.call_tool("ivy_visualize", {"mode": "state_machine"})
        parsed = json.loads(_extract_text(result))
        action_names = {t["action"] for t in parsed["transitions"]}
        assert "send" in action_names

    @pytest.mark.asyncio
    async def test_state_var_filter(self):
        """Filtering by state_var_filter should limit state nodes."""
        mcp = _get_mcp_app(requirement_graph=_build_dependency_graph())
        result = await mcp.call_tool(
            "ivy_visualize", {"mode": "state_machine", "state_var_filter": "pkt_sent"}
        )
        parsed = json.loads(_extract_text(result))
        state_nodes = [n for n in parsed["nodes"] if n["type"] == "state"]
        assert len(state_nodes) == 1
        assert state_nodes[0]["label"] == "pkt_sent"

    @pytest.mark.asyncio
    async def test_missing_graph_returns_empty(self):
        """When no requirement_graph is provided, nodes/transitions should be empty."""
        mcp = _get_mcp_app(requirement_graph=None)
        result = await mcp.call_tool("ivy_visualize", {"mode": "state_machine"})
        parsed = json.loads(_extract_text(result))
        assert parsed["nodes"] == []
        assert parsed["transitions"] == []


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def _extract_text(result) -> str:
    """Extract text content from MCP call_tool result.

    call_tool can return different shapes depending on the MCP SDK version:
    - tuple(list[TextContent], dict) -- SDK >= 1.9
    - list[TextContent] -- older SDKs
    - dict -- raw dict
    """
    if isinstance(result, dict):
        if "result" in result:
            return result["result"]
        return json.dumps(result)
    # Handle tuple: (content_blocks, metadata_dict)
    if isinstance(result, tuple):
        content_blocks = result[0]
        # If the second element is a dict with "result", use that directly
        if len(result) > 1 and isinstance(result[1], dict) and "result" in result[1]:
            return result[1]["result"]
        # Otherwise, extract from the content blocks list
        result = content_blocks
    # Sequence of content blocks
    texts = []
    for block in result:
        if hasattr(block, "text"):
            texts.append(block.text)
        elif isinstance(block, dict) and "text" in block:
            texts.append(block["text"])
    return "\n".join(texts)


# ---------------------------------------------------------------------------
# Test: the text of a view of no graph
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.usefixtures("formatted_replies")
@pytest.mark.parametrize(
    "mode", ["dependencies", "state_machine", "layers", "summary", "requirements"]
)
async def test_the_text_of_a_view_of_no_graph_shows_no_empty_view(tmp_path, mode):
    """A workspace with no ``.ivy`` file: the graph's build fails."""
    app = _get_mcp_app(requirement_graph=None, workspace_root=str(tmp_path))
    text = reply_text(await app.call_tool("ivy_visualize", {"mode": mode}))

    assert "**Outcome**: ERROR" in text, text
    assert "model_not_ready" in text
    assert "No view was made -- this is not an empty model." in text
    assert "## " not in text


# ---------------------------------------------------------------------------
# Test: every ivy_visualize line is 1-based; ids stay graph keys
# ---------------------------------------------------------------------------


def _build_graph_for_one_based_view_lines() -> ScopedRequirementModel:
    """The dependency graph plus a no-symbol state variable and an invariant.

    Engine lines are 0-based: actions send@10, recv@20; requirements @12, @15,
    @22; state vars conn_open@5, pkt_sent@6; invariant @30. ``ghost`` is a
    state variable with no symbol, built as ``file=""`` and line 0 -- it has
    no location, so its MCP line must be 0, never 1.
    """
    from ivy_lsp.core.analysis.requirement_graph import PropertyNode

    graph = _build_dependency_graph()
    graph.add_state_var(
        StateVarNode(
            id="/ghost",
            name="ghost",
            qualified_name="ghost",
            file="",
            line=0,
            is_relation=False,
            protocol="",
        )
    )
    graph.add_edge("/test/q.ivy:22", EdgeType.READS, "/ghost")
    graph.add_edge("/test/q.ivy:15", EdgeType.CONSTRAINS, "/send")
    graph.add_edge("/send", EdgeType.WRITES, "/pkt_sent")
    graph.add_property(
        PropertyNode(
            id="/test/q.ivy:30",
            kind="invariant",
            name="open_before_sent",
            formula_text="pkt_sent -> conn_open",
            file="/test/q.ivy",
            line=30,
        )
    )
    graph.add_edge("/test/q.ivy:30", EdgeType.READS, "/conn_open")
    return graph


async def _call_visualize_for_one_based_lines(args: dict) -> dict:
    mcp = _get_mcp_app(requirement_graph=_build_graph_for_one_based_view_lines())
    return json.loads(_extract_text(await mcp.call_tool("ivy_visualize", args)))


def _view_lines_by_key(entries: list, key: str) -> dict:
    return {e[key]: e["line"] for e in entries}


class TestVisualizeLinesAreOneBased:
    @pytest.mark.asyncio
    async def test_requirements_mode_shows_every_line_one_based(self):
        parsed = await _call_visualize_for_one_based_lines({"mode": "requirements"})
        actions = {a["actionName"]: a for a in parsed["actions"]}

        assert actions["send"]["line"] == 11
        assert actions["recv"]["line"] == 21
        before = actions["send"]["monitors"]["before"][0]
        after = actions["send"]["monitors"]["after"][0]
        assert (before["line"], after["line"]) == (13, 16)
        # A requirement id is a graph key, not a location: it is not shifted.
        assert before["id"] == "/test/q.ivy:12"
        assert _view_lines_by_key(actions["send"]["stateVarsRead"], "name") == {
            "conn_open": 6
        }
        assert _view_lines_by_key(actions["send"]["stateVarsWritten"], "name") == {
            "pkt_sent": 7
        }
        assert _view_lines_by_key(actions["recv"]["stateVarsRead"], "name") == {
            "pkt_sent": 7,
            "ghost": 0,
        }

    @pytest.mark.asyncio
    async def test_summary_mode_rows_are_one_based(self):
        parsed = await _call_visualize_for_one_based_lines({"mode": "summary"})
        assert _view_lines_by_key(parsed["rows"], "actionName") == {
            "send": 11,
            "recv": 21,
        }

    @pytest.mark.asyncio
    async def test_summary_rows_left_by_the_size_cut_are_one_based(self, monkeypatch):
        """The kept rows also stand in the list remembered whole: one shift each."""
        from ivy_lsp.infra.utils import response_cap

        whole = await _call_visualize_for_one_based_lines({"mode": "summary"})
        # Both rows fit alone, but not beside the totals.
        limit = len(json.dumps(whole["rows"]))
        monkeypatch.setattr(response_cap, "MAX_RESPONSE_BYTES", limit)
        # Another call than the first, which a repeat would answer.
        cut = await _call_visualize_for_one_based_lines(
            {"mode": "summary", "max_items": 0}
        )

        assert (len(cut["rows"]), cut["total"]) == (1, 2)
        assert cut["rows"] == whole["rows"][:1]

    @pytest.mark.asyncio
    async def test_dependencies_mode_nodes_are_one_based_and_keep_their_ids(self):
        parsed = await _call_visualize_for_one_based_lines(
            {"mode": "dependencies", "include_state_vars": True}
        )
        assert _view_lines_by_key(parsed["nodes"], "id") == {
            "/send": 11,
            "/recv": 21,
            "/conn_open": 6,
            "/pkt_sent": 7,
            "/ghost": 0,
        }

    @pytest.mark.asyncio
    async def test_state_machine_mode_nodes_are_one_based_and_keep_their_ids(self):
        parsed = await _call_visualize_for_one_based_lines({"mode": "state_machine"})
        assert _view_lines_by_key(parsed["nodes"], "id") == {
            "/conn_open": 6,
            "/pkt_sent": 7,
            "/ghost": 0,
            "/test/q.ivy:30": 31,
        }


# ---------------------------------------------------------------------------
# Test: the summary says where each action is; the editor keeps full paths
# ---------------------------------------------------------------------------


def _graph_of_actions(files_by_action: dict) -> ScopedRequirementModel:
    """A graph of one action per file, each at the engine's line 10."""
    graph = ScopedRequirementModel()
    for name, file in files_by_action.items():
        graph.add_action(
            ActionNode(
                id=node_id("", name),
                name=name,
                qualified_name=name,
                file=file,
                line=10,
                protocol="",
            )
        )
    return graph


@pytest.fixture
def formatted_replies(monkeypatch):
    """Give one test the default reply, the formatter's text."""
    from ivy_lsp.infra.config import reset_config

    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    reset_config()


@pytest.fixture
def session(monkeypatch, tmp_path):
    """Give one test a Session folder under *tmp_path*, where a cut reply is whole."""
    yield from session_folder(monkeypatch, tmp_path)


@pytest.mark.usefixtures("formatted_replies")
class TestSummaryNamesWhereEachActionIs:
    @pytest.mark.asyncio
    async def test_a_file_under_the_root_is_shown_relative_to_it(self, tmp_path):
        file = str(tmp_path / "protocol-testing" / "q" / "q.ivy")
        mcp = _get_mcp_app(_graph_of_actions({"send": file}), str(tmp_path))
        text = reply_text(await mcp.call_tool("ivy_visualize", {"mode": "summary"}))

        assert "| `send` | 0 | 0 | 0 | `protocol-testing/q/q.ivy:11` |" in text
        assert str(tmp_path) not in text

    @pytest.mark.asyncio
    async def test_a_file_outside_the_root_keeps_its_full_path(self, tmp_path):
        """A directory whose name only starts with the root's is outside it."""
        root = tmp_path / "ws"
        beside, library = str(tmp_path / "ws2" / "a.ivy"), "/lib/tcp.ivy"
        mcp = _get_mcp_app(
            _graph_of_actions({"send": beside, "recv": library}), str(root)
        )
        text = reply_text(await mcp.call_tool("ivy_visualize", {"mode": "summary"}))

        assert f"| `send` | 0 | 0 | 0 | `{beside}:11` |" in text
        assert f"| `recv` | 0 | 0 | 0 | `{library}:11` |" in text

    @pytest.mark.asyncio
    async def test_an_action_with_no_file_shows_no_location(self, tmp_path):
        mcp = _get_mcp_app(_graph_of_actions({"send": ""}), str(tmp_path))
        text = reply_text(await mcp.call_tool("ivy_visualize", {"mode": "summary"}))

        assert "| `send` | 0 | 0 | 0 | — |" in text

    @pytest.mark.asyncio
    async def test_the_rows_the_size_cut_drops_say_where_they_are(
        self, session, monkeypatch
    ):
        from ivy_lsp.infra.utils import response_cap

        # No row fits, so the reply shows none; its whole result holds both.
        monkeypatch.setattr(response_cap, "MAX_RESPONSE_BYTES", 1)
        files = {name: f"protocol-testing/q/{name}.ivy" for name in ("send", "recv")}
        graph = _graph_of_actions({n: str(session / f) for n, f in files.items()})
        mcp = _get_mcp_app(graph, str(session))
        text = reply_text(await mcp.call_tool("ivy_visualize", {"mode": "summary"}))

        assert "`send`" not in text and "`recv`" not in text
        (kept,) = kept_files(session)
        rows = json.loads(kept.read_text())["rows"]
        assert {r["actionName"]: (r["file"], r["line"]) for r in rows} == {
            name: (file, 11) for name, file in files.items()
        }

    @pytest.mark.asyncio
    async def test_with_no_root_yet_a_file_keeps_its_full_path(
        self, tmp_path, monkeypatch
    ):
        """A server that names no root, whose graph is ready all the same."""
        from ivy_lsp.mcp.context import ToolContext
        from ivy_lsp.mcp.server import create_mcp_app

        # A file under the process's folder, which stands for no root.
        monkeypatch.chdir(tmp_path)
        file = str(tmp_path / "q.ivy")
        server = MagicMock()
        server.initializing = False
        server.workspace_context = None
        server.indexer.workspace_root = ""
        server.indexer.requirement_graph = _graph_of_actions({"send": file})
        ctx = ToolContext.from_lsp_server(server)
        assert ctx.root == ""
        text = reply_text(
            await create_mcp_app(ctx).call_tool("ivy_visualize", {"mode": "summary"})
        )

        assert f"| `send` | 0 | 0 | 0 | `{file}:11` |" in text

    @pytest.mark.asyncio
    async def test_the_editor_gets_the_full_path_of_the_same_graph(self, tmp_path):
        from ivy_lsp.lsp.server import IvyLanguageServer

        file = str(tmp_path / "protocol-testing" / "q" / "q.ivy")
        graph = _graph_of_actions({"send": file})
        mcp = _get_mcp_app(graph, str(tmp_path))
        await mcp.call_tool("ivy_visualize", {"mode": "summary"})

        server = IvyLanguageServer()
        indexer = SimpleNamespace(
            requirement_graph=graph,
            workspace_root=str(tmp_path),
            resolver=SimpleNamespace(exclude_paths=()),
        )
        with patch.object(IvyLanguageServer, "indexer", indexer):
            summary = server.protocol.fm.features["ivy/modelSummaryTable"]
            (row,) = (await summary({}))["rows"]
        assert (row["file"], row["line"]) == (file, 10)


# ---------------------------------------------------------------------------
# Test: the other views and the suggestions name a file from the root too
# ---------------------------------------------------------------------------


def _graph_of_one_file(file: str) -> ScopedRequirementModel:
    """An action with a monitor, one with none, two variables in use and one unread."""
    graph = _graph_of_actions({"send": file, "idle": file})
    monitor = RequirementNode(
        id=f"{file}:12",
        kind="require",
        formula_text="open_c",
        line=12,
        start_col=0,
        file=file,
        monitor_action="send",
        mixin_kind="before",
    )
    graph.add_requirement(monitor)
    for name in ("open_c", "open_d", "ghost"):
        graph.add_state_var(
            StateVarNode(
                id=node_id("", name),
                name=name,
                qualified_name=name,
                file=file,
                line=5,
                is_relation=False,
                protocol="",
            )
        )
    graph.add_edge(monitor.id, EdgeType.CONSTRAINS, node_id("", "send"))
    for name in ("open_c", "open_d"):
        graph.add_edge(monitor.id, EdgeType.READS, node_id("", name))
        graph.add_edge(node_id("", "send"), EdgeType.WRITES, node_id("", name))
    return graph


def _files_named(value) -> list[str]:
    """Every value under a ``file`` key of a reply, however deep."""
    if isinstance(value, list):
        return [name for item in value for name in _files_named(item)]
    if not isinstance(value, dict):
        return []
    own = [value["file"]] if value.get("file") else []
    return own + _files_named(list(value.values()))


# Each view, and how many places of the graph's file it names.
_VIEWS = [
    ("ivy_visualize", {"mode": "dependencies", "include_state_vars": True}, 4),
    ("ivy_visualize", {"mode": "state_machine"}, 2),
    ("ivy_visualize", {"mode": "layers"}, 1),
    ("ivy_visualize", {"mode": "summary"}, 2),
    ("ivy_visualize", {"mode": "requirements"}, 7),
    ("ivy_quality", {"mode": "suggestions"}, 2),
]


@pytest.mark.parametrize(
    ("tool", "args", "places"), _VIEWS, ids=[args["mode"] for _, args, _ in _VIEWS]
)
class TestAViewNamesAFileFromTheRoot:
    async def _files(self, app, tool, args) -> list[str]:
        return _files_named(json.loads(extract_text(await app.call_tool(tool, args))))

    async def test_a_file_under_the_root(self, tmp_path, tool, args, places):
        name = "protocol-testing/q/q.ivy"
        app = _get_mcp_app(_graph_of_one_file(str(tmp_path / name)), str(tmp_path))
        assert await self._files(app, tool, args) == [name] * places

    async def test_a_root_given_through_a_link(self, tmp_path, tool, args, places):
        """The graph holds the file's real path."""
        name = "protocol-testing/q/q.ivy"
        real = tmp_path.resolve() / "real"
        real.mkdir()
        (tmp_path / "ws").symlink_to(real)
        app = _get_mcp_app(_graph_of_one_file(str(real / name)), str(tmp_path / "ws"))
        assert await self._files(app, tool, args) == [name] * places

    @pytest.mark.parametrize("target", ["ws/specs/q_src", "far"])
    async def test_a_file_of_a_linked_protocol_goes_by_the_link(
        self, tmp_path, tool, args, places, target
    ):
        """Wherever the link leads, out of the workspace too."""
        root = tmp_path.resolve() / "ws"
        real = tmp_path.resolve() / target
        real.mkdir(parents=True)
        (root / "protocol-testing").mkdir(parents=True)
        (root / "protocol-testing/q").symlink_to(real)
        app = _get_mcp_app(_graph_of_one_file(str(real / "q.ivy")), str(root))
        assert await self._files(app, tool, args) == ["protocol-testing/q/q.ivy"] * (
            places
        )

    async def test_a_file_outside_the_root_keeps_its_full_path(
        self, tmp_path, tool, args, places
    ):
        """A folder whose name only starts with the root's is outside it."""
        beside = str(tmp_path / "ws2/q.ivy")
        app = _get_mcp_app(_graph_of_one_file(beside), str(tmp_path / "ws"))
        assert await self._files(app, tool, args) == [beside] * places

    async def test_a_file_on_another_drive_keeps_its_full_path(
        self, tmp_path, monkeypatch, tool, args, places
    ):
        """No relative path leads to it, on Windows."""
        library, relpath = str(tmp_path / "lib/order.ivy"), os.path.relpath

        def on_drives(path, start=os.curdir):
            if path == library:
                raise ValueError("path is on mount 'C:', start on mount 'D:'")
            return relpath(path, start)

        monkeypatch.setattr(os.path, "relpath", on_drives)
        app = _get_mcp_app(_graph_of_one_file(library), str(tmp_path / "ws"))
        assert await self._files(app, tool, args) == [library] * places

    async def test_with_no_root_yet_a_file_keeps_its_full_path(
        self, tmp_path, monkeypatch, tool, args, places
    ):
        from ivy_lsp.mcp.context import ToolContext
        from ivy_lsp.mcp.server import create_mcp_app

        # A file under the process's folder, which stands for no root.
        monkeypatch.chdir(tmp_path)
        file = str(tmp_path / "q.ivy")
        server = MagicMock()
        server.initializing = False
        server.workspace_context = None
        server.indexer.workspace_root = ""
        server.indexer.requirement_graph = _graph_of_one_file(file)
        app = create_mcp_app(ToolContext.from_lsp_server(server))
        assert await self._files(app, tool, args) == [file] * places


@pytest.mark.usefixtures("formatted_replies")
@pytest.mark.parametrize(
    ("args", "cut_list"),
    [
        ({"mode": "dependencies", "max_items": 1}, "nodes"),
        ({"mode": "state_machine", "max_items": 1}, "nodes"),
        ({"mode": "layers", "group_by": "file"}, "layers"),
        ({"mode": "requirements"}, "actions"),
    ],
    ids=["dependencies", "state_machine", "layers", "requirements"],
)
async def test_the_whole_of_a_cut_view_names_its_files_so(
    session, monkeypatch, args, cut_list
):
    """Its lines count from 1 there too, as in the reply."""
    from ivy_lsp.infra.utils import response_cap

    # A graph view is cut by max_items; of the others, nothing fits the reply.
    if "max_items" not in args:
        monkeypatch.setattr(response_cap, "MAX_RESPONSE_BYTES", 1)
    graph = _graph_of_one_file(str(session / "protocol-testing/q/q.ivy"))
    app = _get_mcp_app(graph, str(session))

    await app.call_tool("ivy_visualize", args)

    (kept,) = kept_files(session)
    whole = json.loads(kept.read_text())[cut_list]
    assert whole and set(_files_named(whole)) == {"protocol-testing/q/q.ivy"}
    assert {entry.get("line", 11) for entry in whole} <= {6, 11}


async def test_the_context_of_the_suggestions_names_its_file_so(tmp_path):
    name = "protocol-testing/q/q.ivy"
    (tmp_path / "protocol-testing/q").mkdir(parents=True)
    (tmp_path / name).write_text("#lang ivy1.7\n")
    app = _get_mcp_app(_graph_of_one_file(str(tmp_path / name)), str(tmp_path))
    call = {"mode": "suggestions", "relative_path": name}

    reply = json.loads(extract_text(await app.call_tool("ivy_quality", call)))

    assert reply["context"]["file"] == name
    assert {s["file"] for s in reply["suggestions"]} == {name}
