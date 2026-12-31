"""``ivy_workflow_state``'s handler, taken from a mock MCP server.

``tests/conftest.py`` names this module in ``pytest_plugins``, so every test file sees
its fixture, ``record_tool``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

import pytest


@dataclass
class MockToolContext:
    """The part of a ToolContext that ``ivy_workflow_state`` reads.

    Attributes:
        root: The workspace root.
        active_workspace: The active workspace; None when none is set.
        workspace_groups: The workspace groups the marker declares.
        include_resolver: The include resolver, a mock.
    """

    root: str
    active_workspace: Any = None
    workspace_groups: dict = field(default_factory=dict)
    include_resolver: Any = field(default_factory=MagicMock)

    def build_context_metadata(self) -> dict:
        """Minimal mock matching ToolContext.build_context_metadata()."""
        ctx: dict = {}
        ws = self.active_workspace
        if ws is None or not getattr(ws, "active_group", None):
            return ctx
        ctx["workspace"] = ws.active_group
        ctx["layers"] = sorted(ws.active_layers)
        ctx["set_by"] = getattr(ws, "set_by", "unknown")
        return ctx


def registered_workflow_state(ctx: MockToolContext):
    """Register the tool on a mock MCP server and return its handler.

    Args:
        ctx: The tool context the handler reads.

    Returns:
        The handler of ``ivy_workflow_state``.
    """
    from ivy_lsp.mcp.tools.workflow_state import register_workflow_state_tools

    mcp = MagicMock()
    tool_fn = None

    def capture_tool():
        def decorator(fn):
            nonlocal tool_fn
            tool_fn = fn
            return fn

        return decorator

    mcp.tool = capture_tool
    register_workflow_state_tools(mcp, ctx)
    assert tool_fn is not None
    return tool_fn


@pytest.fixture
def record_tool(tmp_path):
    """``ivy_workflow_state``'s handler over a workspace of two protocols.

    Returns:
        ``(handler, workspace root)``. The root holds the folders of ``bgp`` and
        ``quic``, both empty.
    """
    for home in ("bgp", "quic"):
        (tmp_path / "protocol-testing" / home).mkdir(parents=True)
    ctx = MockToolContext(root=str(tmp_path))
    return registered_workflow_state(ctx), tmp_path
