"""Tests for tool metadata completeness."""

import pytest

from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools import get_tool_metadata

VALID_TIERS = {"instant", "fast", "slow", "blocking"}
VALID_RENDERING = {"hook", "raw"}
HOOK_RENDERED_TOOLS = {
    "ivy_verify",
    "ivy_compile",
    "ivy_diagnostics",
    "ivy_coverage",
    "ivy_quality",
    "ivy_assumptions",
    "ivy_manifest",
    "ivy_iut_test",
}


class TestToolMetadataFields:
    def test_all_tools_have_tier(self):
        all_meta = get_tool_metadata()
        for name, meta in all_meta.items():
            assert "tier" in meta, f"{name} missing 'tier' field"
            assert (
                meta["tier"] in VALID_TIERS
            ), f"{name} has invalid tier: {meta['tier']}"

    def test_all_tools_have_rendering(self):
        all_meta = get_tool_metadata()
        for name, meta in all_meta.items():
            assert "rendering" in meta, f"{name} missing 'rendering' field"
            assert (
                meta["rendering"] in VALID_RENDERING
            ), f"{name} has invalid rendering: {meta['rendering']}"

    def test_hook_rendered_tools_match(self):
        all_meta = get_tool_metadata()
        actual_hook = {
            name for name, meta in all_meta.items() if meta.get("rendering") == "hook"
        }
        assert actual_hook == HOOK_RENDERED_TOOLS


@pytest.mark.parametrize(
    "tool, arguments, looks",
    [
        ("ivy_status", {"mode": "progress"}, False),
        ("ivy_index", {"action": "stop"}, False),
        # These two take no slot either, and answer from the loaded copy.
        ("ivy_status", {}, True),
        ("ivy_status", {"mode": "health"}, True),
        ("ivy_index", {"action": "status"}, True),
        ("ivy_workspace", {"action": "get"}, True),
    ],
)
async def test_a_call_that_answers_while_all_else_is_busy_waits_for_no_look(
    tmp_path, tool, arguments, looks
):
    """A look can wait for a load of every stored index, and such a call must not."""
    looked: list[str] = []
    ctx = ToolContext(root=str(tmp_path))
    ctx.follow_workspace_files = lambda: looked.append(tool)

    await create_mcp_app(ctx).call_tool(tool, arguments)

    assert looked == [tool] * looks
