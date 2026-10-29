"""No ivy-tools tool declares an output schema, so every reply reaches a stdio caller.

A stdio reply carries no ``structuredContent``: the markdown is the reply, and the
result dict rides along only on the delegated hop (engine-landing 154). FastMCP
checks ``structuredContent`` against a tool's output schema whenever the tool has
one, and it builds one from a ``dict[str, ...]`` return annotation. ``ivy_iut_test``
carried such an annotation, so each of its stdio replies became the MCP library's
``validation error for DictModel``, raised after the tool had run (engine-landing
395).
"""

from __future__ import annotations

import pytest

from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app

pytestmark = pytest.mark.asyncio


async def test_no_registered_tool_declares_an_output_schema(tmp_path):
    app = create_mcp_app(ToolContext(root=str(tmp_path)))
    tools = await app.list_tools()
    assert [tool.name for tool in tools if tool.outputSchema is not None] == []


async def test_an_iut_test_refusal_reaches_a_stdio_caller(tmp_path, monkeypatch):
    """A root with no ``panther/plugins`` above it is refused before any run.

    The reply is the markdown a stdio caller gets, not the raw JSON the other
    tests read.
    """
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    app = create_mcp_app(ToolContext(root=str(tmp_path)))
    result = await app.call_tool(
        "ivy_iut_test",
        {"protocol": "bgp", "test_name": "t", "iut_name": "frr_bgp"},
    )
    text = "".join(getattr(block, "text", "") for block in result.content)
    assert "PANTHER root not found" in text
