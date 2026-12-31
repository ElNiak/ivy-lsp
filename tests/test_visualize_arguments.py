"""Tests for ``ivy_visualize``'s ``sort_by``, ``group_by`` and ``mode`` arguments.

Pins engine-landing 42 R4c/R5 and 57 F10: each enumerated argument is refused
in three layers -- the input schema offers exactly the enum, an MCP-path call
with an unknown value raises FastMCP's ``ToolError`` naming the argument, and
an in-handler check returns ``error_response`` naming it before any work.
Also pins R5's ``sort_by="requirement_count"``: rows sort on
``totalRequirements``, highest first.
"""

from __future__ import annotations

import json

import pytest

from ivy_lsp.core.analysis.requirement_graph import ActionNode, RequirementNode, node_id
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _enum_values(prop: dict) -> set:
    """Collect every enum value a JSON-schema property offers, across anyOf."""
    values = set(prop.get("enum") or [])
    for branch in prop.get("anyOf", []):
        values |= set(branch.get("enum") or [])
    return values


def _build_graph_with_uneven_requirement_counts() -> ScopedRequirementModel:
    """Three actions whose requirement counts order differs from name and insertion.

    Inserted alpha (1 requirement), beta (3), gamma (2): neither insertion
    order nor name order puts the highest count first, so a sort that does not
    read ``totalRequirements`` cannot produce beta, gamma, alpha.
    """
    graph = ScopedRequirementModel()
    reqs = []
    for action, count in (("alpha", 1), ("beta", 3), ("gamma", 2)):
        for i in range(count):
            reqs.append(
                RequirementNode(
                    id=f"/test/q.ivy:{action}:{i}",
                    kind="require",
                    formula_text=f"{action}_ok({i})",
                    line=100 + i,
                    start_col=0,
                    file="/test/q.ivy",
                    monitor_action=action,
                    mixin_kind="before",
                )
            )
    graph.add_file_requirements("/test/q.ivy", reqs)
    for line, action in enumerate(("alpha", "beta", "gamma")):
        graph.add_action(
            ActionNode(
                id=node_id("", action),
                name=action,
                qualified_name=f"q.{action}",
                file="/test/q.ivy",
                line=line,
                protocol="",
            )
        )
    return graph


def _mcp_app_with_graph(tmp_path, graph):
    from ivy_lsp.mcp.startup import start_mcp

    return start_mcp(
        workspace_root=str(tmp_path), requirement_graph=graph, _return_app=True
    )


async def _call_registered_fn(tmp_path, **kwargs) -> dict:
    """Call ``ivy_visualize``'s registered function, bypassing FastMCP validation.

    FastMCP refuses a value outside a ``Literal`` before the handler runs, so
    the in-handler check (layer 3) is only reachable this way. The conftest sets
    ``IVY_LSP_RAW_JSON=1``, so ``safe_tool`` returns the handler's dict as is.
    """
    app = get_mcp_app(workspace_root=str(tmp_path))
    result = await app._tool_manager.get_tool("ivy_visualize").fn(**kwargs)
    assert isinstance(result, dict), f"expected the raw dict, got {type(result)}"
    return result


# ---------------------------------------------------------------------------
# Layer 1: the input schema offers exactly the enum
# ---------------------------------------------------------------------------


class TestSchemaEnums:
    @pytest.mark.asyncio
    async def test_sort_by_schema_offers_exactly_two_values(self, tmp_path):
        """R5: sort_by's schema enumerates name and requirement_count."""
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        tools = {t.name: t for t in await mcp.list_tools()}
        prop = tools["ivy_visualize"].inputSchema["properties"]["sort_by"]
        assert _enum_values(prop) == {"name", "requirement_count"}

    @pytest.mark.asyncio
    async def test_group_by_schema_offers_exactly_two_values(self, tmp_path):
        """R4c: group_by's schema enumerates file and module."""
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        tools = {t.name: t for t in await mcp.list_tools()}
        prop = tools["ivy_visualize"].inputSchema["properties"]["group_by"]
        assert _enum_values(prop) == {"file", "module"}


# ---------------------------------------------------------------------------
# Layer 2: an MCP-path call with an unknown value raises ToolError
# ---------------------------------------------------------------------------


class TestMcpPathRefusal:
    @pytest.mark.asyncio
    async def test_mcp_path_refuses_unknown_sort_by(self, tmp_path):
        """R5: FastMCP refuses a sort_by outside the enum, naming it."""
        import mcp.server.fastmcp.exceptions as mcp_exc

        mcp = get_mcp_app(workspace_root=str(tmp_path))
        with pytest.raises(mcp_exc.ToolError, match="sort_by"):
            await mcp.call_tool(
                "ivy_visualize", {"mode": "summary", "sort_by": "counts"}
            )

    @pytest.mark.asyncio
    async def test_mcp_path_refuses_unknown_group_by(self, tmp_path):
        """R4c: FastMCP refuses a group_by outside the enum, naming it."""
        import mcp.server.fastmcp.exceptions as mcp_exc

        mcp = get_mcp_app(workspace_root=str(tmp_path))
        with pytest.raises(mcp_exc.ToolError, match="group_by"):
            await mcp.call_tool(
                "ivy_visualize", {"mode": "layers", "group_by": "directory"}
            )


# ---------------------------------------------------------------------------
# Layer 3: the in-handler check names the argument
# ---------------------------------------------------------------------------


class TestInHandlerRefusal:
    @pytest.mark.asyncio
    async def test_handler_refuses_unknown_sort_by(self, tmp_path):
        """F10: the handler itself refuses an unknown sort_by, naming it."""
        data = await _call_registered_fn(tmp_path, mode="summary", sort_by="counts")
        assert data["success"] is False
        assert data["message"] == (
            "Invalid 'sort_by' 'counts'. Valid: name, requirement_count."
        )

    @pytest.mark.asyncio
    async def test_handler_refuses_unknown_group_by(self, tmp_path):
        """F10: the handler itself refuses an unknown group_by, naming it."""
        data = await _call_registered_fn(tmp_path, mode="layers", group_by="directory")
        assert data["success"] is False
        assert data["message"] == (
            "Invalid 'group_by' 'directory'. Valid: file, module."
        )

    @pytest.mark.asyncio
    async def test_handler_refuses_unknown_mode(self, tmp_path):
        """Characterization: the handler's own mode check names the mode."""
        data = await _call_registered_fn(tmp_path, mode="graph")
        assert data["success"] is False
        assert "Unknown mode 'graph'" in data["message"]


# ---------------------------------------------------------------------------
# R5: requirement_count sorts on totalRequirements, highest first
# ---------------------------------------------------------------------------


class TestSortByRequirementCount:
    @pytest.mark.asyncio
    async def test_requirement_count_puts_highest_total_first(self, tmp_path):
        """R5: rows come back beta (3), gamma (2), alpha (1)."""
        mcp = _mcp_app_with_graph(
            tmp_path, _build_graph_with_uneven_requirement_counts()
        )
        result = await mcp.call_tool(
            "ivy_visualize", {"mode": "summary", "sort_by": "requirement_count"}
        )
        rows = json.loads(extract_text(result))["rows"]
        assert [r["actionName"] for r in rows] == ["beta", "gamma", "alpha"]
        assert [r["totalRequirements"] for r in rows] == [3, 2, 1]
