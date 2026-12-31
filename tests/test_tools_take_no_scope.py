"""No MCP tool takes a test's name as ``scope``; a test is named by its path.

Five tools took ``scope=<test basename>`` and resolved it to the first loaded
protocol's test of that name. Two protocols hold 100 such names (apt mirrors
quic's tests), so a quic test's name always reached apt's mirror, and an
unknown name ran unscoped with a log line only. ``relative_path`` already
names a test by its path and scopes to its include closure, so ``scope`` is
retired on all five, with no alias.
"""

from __future__ import annotations

import pytest

from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app

pytestmark = pytest.mark.asyncio

_FORMER_SCOPE_TOOLS = (
    "ivy_analysis",
    "ivy_compile",
    "ivy_coverage",
    "ivy_diagnostics",
    "ivy_verify",
)


@pytest.fixture(scope="module")
def app():
    """Build the real FastMCP app; ``create_mcp_app`` only registers tools."""
    ctx = ToolContext(root="/tmp/test-tools-take-no-scope")
    return create_mcp_app(ctx)


@pytest.mark.parametrize("tool", _FORMER_SCOPE_TOOLS)
async def test_the_served_schema_has_no_scope(app, tool):
    tools = {t.name: t for t in await app.list_tools()}
    properties = tools[tool].inputSchema.get("properties", {})
    assert "relative_path" in properties
    assert "scope" not in properties
