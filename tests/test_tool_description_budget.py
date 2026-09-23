"""Tests for dedented MCP tool description registration (map #14 ticket 03).

FastMCP registers each tool's ``description`` from the raw handler docstring
(``mcp/server/fastmcp/tools/base.py``: ``func_doc = description or fn.__doc__
or ""``). Every handler docstring in ``ivy_lsp/mcp/tools/*.py`` is indented
eight spaces deep, so the client's 2,048-char description budget is spent on
indentation rather than content. Ticket 03 wraps the real FastMCP app in a
thin proxy that registers ``inspect.cleandoc(fn.__doc__)`` instead, and this
module is the budget/regression suite for that proxy:

1. every registered description equals the dedented handler docstring;
2. every registered description stays under ``DESCRIPTION_BUDGET`` -- except
   the tools still over after dedenting alone, which stay
   ``xfail(strict=True)`` until a later task cuts their text;
3. every ``@safe_tool``-decorated handler is still also spelled
   ``@mcp.tool(...)`` (the plugin's parity check parses the source for
   exactly this shape);
4. ``tools/__init__.py`` carries no silent broad ``except`` handler (ticket
   16 ruling 1, since this task touches that file).

``DESCRIPTION_BUDGET``/``CLIENT_DESCRIPTION_LIMIT`` are imported lazily,
inside the tests that need them, rather than at module scope: they do not
exist until this ticket's implementation lands, and importing them at module
scope would fail collection for the whole file, hiding the independent
pass/fail signal of checks 1, 3, and 4.
"""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path

import pytest
from _silent_handlers import find_silent_broad_handlers

from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app

# ---------------------------------------------------------------------------
# The 21 tools registered today (register_all_tools -> create_mcp_app).
# Static so parametrize() can run at collection time -- it can't await.
# ---------------------------------------------------------------------------

_EXPECTED_TOOL_NAMES = (
    "ivy_analysis",
    "ivy_assumptions",
    "ivy_compile",
    "ivy_coverage",
    "ivy_diagnostics",
    "ivy_extract_requirements",
    "ivy_index",
    "ivy_iut_test",
    "ivy_manifest",
    "ivy_model_info",
    "ivy_patterns",
    "ivy_propagation",
    "ivy_quality",
    "ivy_readback",
    "ivy_rfc",
    "ivy_search",
    "ivy_status",
    "ivy_verify",
    "ivy_visualize",
    "ivy_workflow_state",
    "ivy_workspace",
)

# Measured (inspect.cleandoc against the real handler docstrings, via
# ivy_lsp.mcp.server.create_mcp_app) still over DESCRIPTION_BUDGET=1900
# after dedenting alone. Plan task 3's ruling names four of these
# (ivy_workflow_state, ivy_search, ivy_coverage, ivy_verify); measurement
# adds a fifth, ivy_visualize (cleandoc length 1,964) -- see the ticket 03
# report for the full 21-row table. This is a measured deviation from the
# ruling, not a re-decision: cutting description text is a later task (plan
# task 4 / ticket 41), so this set stays xfail(strict=True) until that lands.
_OVER_BUDGET_AFTER_DEDENT = frozenset(
    {
        "ivy_coverage",
        "ivy_search",
        "ivy_verify",
        "ivy_visualize",
        "ivy_workflow_state",
    }
)


def _budget_constants() -> tuple[int, int]:
    """Import the budget constants lazily.

    Deferred so an unimplemented ``DESCRIPTION_BUDGET`` /
    ``CLIENT_DESCRIPTION_LIMIT`` only fails the tests that need them,
    instead of erroring collection for the whole module.

    Returns:
        A ``(description_budget, client_description_limit)`` tuple.
    """
    from ivy_lsp.mcp.tools import CLIENT_DESCRIPTION_LIMIT, DESCRIPTION_BUDGET

    return DESCRIPTION_BUDGET, CLIENT_DESCRIPTION_LIMIT


@pytest.fixture(scope="module")
def app():
    """Build the real FastMCP app once via the module's own tool registration.

    ``create_mcp_app`` is pure registration (no prewarm, no I/O), so a
    module-scoped instance is safe to share across every test below.
    """
    ctx = ToolContext(root="/tmp/test-tool-description-budget", executor=None)
    return create_mcp_app(ctx)


def _budget_params() -> list:
    """Build parametrize() entries, xfail-marking the measured over-budget names."""
    params = []
    for name in _EXPECTED_TOOL_NAMES:
        if name in _OVER_BUDGET_AFTER_DEDENT:
            params.append(
                pytest.param(
                    name,
                    marks=pytest.mark.xfail(
                        strict=True,
                        reason="over budget until plan task 4 / ticket 41 cuts it",
                    ),
                )
            )
        else:
            params.append(name)
    return params


# ---------------------------------------------------------------------------
# 1. Registration: every description is the dedented handler docstring.
# ---------------------------------------------------------------------------


class TestRegistrationUsesCleandoc:
    @pytest.mark.asyncio
    async def test_registered_tool_count_is_21(self, app):
        """The app registers exactly today's 21 tools (guards an empty list)."""
        tools = await app.list_tools()
        assert len(tools) == 21

    @pytest.mark.asyncio
    async def test_every_description_equals_cleandoc_of_handler_doc(self, app):
        """Every registered description equals ``inspect.cleandoc(handler.__doc__)``."""
        tools = await app.list_tools()
        assert tools, "list_tools() returned nothing to check"
        mismatches = []
        for tool in tools:
            handler = app._tool_manager.get_tool(tool.name).fn
            expected = inspect.cleandoc(handler.__doc__ or "")
            if tool.description != expected:
                mismatches.append(tool.name)
        assert mismatches == []


# ---------------------------------------------------------------------------
# 2. Budget: every registered description <= DESCRIPTION_BUDGET.
# ---------------------------------------------------------------------------


class TestDescriptionBudget:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_name", _budget_params())
    async def test_description_within_budget(self, app, tool_name):
        """Every registered tool's description stays within DESCRIPTION_BUDGET."""
        description_budget, _client_limit = _budget_constants()
        tools = {t.name: t for t in await app.list_tools()}
        assert tool_name in tools
        assert len(tools[tool_name].description) <= description_budget

    def test_budget_is_below_the_client_limit(self):
        """DESCRIPTION_BUDGET leaves headroom under CLIENT_DESCRIPTION_LIMIT."""
        description_budget, client_limit = _budget_constants()
        assert description_budget < client_limit

    @pytest.mark.asyncio
    async def test_static_name_list_matches_the_registered_set(self, app):
        """The static list parametrize() runs over matches the registered set."""
        tools = await app.list_tools()
        assert {t.name for t in tools} == set(_EXPECTED_TOOL_NAMES)


# ---------------------------------------------------------------------------
# 3. Decorator spelling: every @safe_tool handler also carries @mcp.tool().
# ---------------------------------------------------------------------------


class TestDecoratorSpelling:
    def test_every_safe_tool_handler_has_mcp_tool_decorator(self):
        """Every ``@safe_tool`` handler is also spelled ``@mcp.tool(...)``.

        The plugin's ``tests/test_mcp_unknown_params.py`` parity check
        recognises engine tools the same way: an ``ivy_*``-named function
        whose decorators, unparsed, contain ``mcp.tool``. The dedenting
        proxy this ticket adds must not change that shape.
        """
        tools_dir = Path(__file__).resolve().parent.parent / "ivy_lsp" / "mcp" / "tools"
        found = 0
        for path in sorted(tools_dir.glob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
                    continue
                decorator_srcs = [ast.unparse(d) for d in node.decorator_list]
                if not any("safe_tool" in d for d in decorator_srcs):
                    continue
                found += 1
                assert any(
                    "mcp.tool" in d for d in decorator_srcs
                ), f"{path.name}:{node.name} has @safe_tool but no @mcp.tool()"
        assert found == 21


# ---------------------------------------------------------------------------
# 4. Ticket 16 ruling 1: tools/__init__.py carries no silent broad except.
# ---------------------------------------------------------------------------


class TestNoSilentBroadHandlers:
    def test_tools_init_has_no_silent_broad_handlers(self):
        """``tools/__init__.py`` is touched by this ticket, so it must be clean."""
        path = os.path.join(
            os.path.dirname(__file__), "..", "ivy_lsp", "mcp", "tools", "__init__.py"
        )
        assert find_silent_broad_handlers(path) == []
