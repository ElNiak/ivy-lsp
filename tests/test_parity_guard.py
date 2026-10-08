"""Hand-kept lists of MCP tools are held to the tools the server registers.

Two tables name every tool by hand. ``TOOL_TIMEOUTS`` gives each tool its
default time budget, and ``.ivy-lsp.yaml``'s ``tool_timeouts`` warns on any key
it does not hold, so it is also the list of tool names a user may write there.
``_TOOL_METADATA``, read through ``get_tool_metadata()``, gives each tool its
category, speed tier and install gate. A tool added or removed without them
would leave a tool with no budget of its own, or a stale name accepted in the
config file. Each must hold exactly the names ``list_tools()`` returns.

Every check fails through :func:`_parity.assert_members`, which names the list,
the members missing and extra, and the file to edit.
"""

from __future__ import annotations

import pytest
from _parity import assert_members

from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tool_budgets import TOOL_TIMEOUTS
from ivy_lsp.mcp.tools import get_tool_metadata


@pytest.fixture(scope="module")
def app():
    """Build the real FastMCP app once; ``create_mcp_app`` only registers."""
    ctx = ToolContext(root="/tmp/test-parity-guard", executor=None)
    return create_mcp_app(ctx)


@pytest.fixture
async def registered(app) -> set[str]:
    """The names of the tools the server registers."""
    names = {tool.name for tool in await app.list_tools()}
    assert names, "list_tools() returned no tool to compare with"
    return names


# ---------------------------------------------------------------------------
# The failure message.
# ---------------------------------------------------------------------------


def test_an_equality_failure_names_the_members_missing_and_extra_and_the_file():
    with pytest.raises(AssertionError) as caught:
        assert_members(
            "TABLE",
            "ivy_lsp/table.py",
            ["a", "extra"],
            ["a", "missing"],
            source="the registered tools",
            relation="equal",
            edit="ivy_lsp/table.py",
        )
    assert str(caught.value).splitlines() == [
        "TABLE (ivy_lsp/table.py) is not equal to the registered tools.",
        "  Missing (in the source, not in TABLE): ['missing']",
        "  Extra (in TABLE, not in the source): ['extra']",
        "  Edit ivy_lsp/table.py, or the source if it is the one wrong.",
    ]


def test_a_subset_failure_names_only_the_extra_members():
    with pytest.raises(AssertionError) as caught:
        assert_members(
            "TABLE",
            "ivy_lsp/table.py",
            ["a", "extra"],
            ["a", "b"],
            source="the registered tools",
            relation="subset",
            edit="ivy_lsp/table.py",
        )
    assert str(caught.value).splitlines() == [
        "TABLE (ivy_lsp/table.py) is not a subset of the registered tools.",
        "  Extra (in TABLE, not in the source): ['extra']",
        "  Edit ivy_lsp/table.py, or the source if it is the one wrong.",
    ]


def test_lists_that_agree_pass_both_relations():
    for relation in ("equal", "subset"):
        assert_members(
            "TABLE",
            "ivy_lsp/table.py",
            ["b", "a"],
            ["a", "b"],
            source="the registered tools",
            relation=relation,
            edit="ivy_lsp/table.py",
        )
    assert_members(
        "TABLE",
        "ivy_lsp/table.py",
        ["a"],
        ["a", "b"],
        source="the registered tools",
        relation="subset",
        edit="ivy_lsp/table.py",
    )


# ---------------------------------------------------------------------------
# The engine's hand-kept tool lists.
# ---------------------------------------------------------------------------


async def test_the_timeout_table_names_the_registered_tools(registered):
    assert_members(
        "TOOL_TIMEOUTS",
        "ivy_lsp/mcp/tool_budgets.py",
        TOOL_TIMEOUTS,
        registered,
        source="the tools list_tools() returns",
        relation="equal",
        edit="ivy_lsp/mcp/tool_budgets.py",
    )


async def test_the_metadata_table_names_the_registered_tools(registered):
    assert_members(
        "_TOOL_METADATA",
        "ivy_lsp/mcp/tools/__init__.py",
        get_tool_metadata(),
        registered,
        source="the tools list_tools() returns",
        relation="equal",
        edit="ivy_lsp/mcp/tools/__init__.py",
    )
