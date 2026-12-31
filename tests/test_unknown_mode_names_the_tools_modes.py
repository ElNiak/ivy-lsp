"""Each tool listed here names all its modes or actions when it refuses another.

The names are read from the tool's input schema, which FastMCP builds from the
parameter's type. A mode added to the type and not to the text fails here. So does
one that the check at the start of a tool still refuses.
"""

from __future__ import annotations

import pytest

from tests.helpers.mcp_helpers import get_mcp_app

pytestmark = pytest.mark.unit


def _joined(names: list[str]) -> str:
    return ", ".join(names)


async def _registered(root, tool, parameter):
    """Return the tool's function and every name its schema allows for *parameter*."""
    app = get_mcp_app(workspace_root=str(root))
    schema = {t.name: t.inputSchema for t in await app.list_tools()}[tool]
    names = schema["properties"][parameter]["enum"]
    return app._tool_manager.get_tool(tool).fn, names


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "parameter", "others", "refusal", "shown"),
    [
        ("ivy_diagnostics", "mode", {}, "Valid modes: {}", list),
        (
            "ivy_assumptions",
            "mode",
            {"relative_path": "a.ivy"},
            "Valid: {}.",
            _joined,
        ),
        ("ivy_patterns", "mode", {"protocol": "p"}, "Valid: {}", sorted),
        ("ivy_quality", "mode", {}, "Valid modes: {}", sorted),
        ("ivy_rfc", "mode", {}, "Valid: {}.", _joined),
        ("ivy_workflow_state", "action", {}, "Valid: {}.", _joined),
        ("ivy_visualize", "mode", {}, "Valid modes: {}", sorted),
        ("ivy_coverage", "mode", {}, "Valid modes: {}", sorted),
        ("ivy_workspace", "action", {}, "Valid actions: {}.", _joined),
        ("ivy_manifest", "mode", {}, "Valid: {}.", _joined),
    ],
)
async def test_the_refusal_names_every_member_of_the_type(
    tmp_path, tool, parameter, others, refusal, shown
):
    """The registered function is called: FastMCP refuses the value before it."""
    handler, names = await _registered(tmp_path, tool, parameter)

    data = await handler(**{parameter: "bogus", **others})

    valid = refusal.format(shown(names))
    assert data["success"] is False
    assert data["message"] == f"Unknown {parameter} 'bogus'. {valid}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "others"),
    [
        ("ivy_diagnostics", {}),
        ("ivy_assumptions", {"relative_path": "a.ivy"}),
        ("ivy_patterns", {"protocol": "p"}),
        ("ivy_quality", {}),
        ("ivy_visualize", {}),
        ("ivy_coverage", {}),
    ],
)
async def test_the_check_refuses_no_member_of_the_type(tmp_path, tool, others):
    """These tools check the mode first; the others refuse what no branch takes."""
    handler, names = await _registered(tmp_path, tool, "mode")

    replies = {name: await handler(mode=name, **others) for name in names}

    refused = [
        name
        for name, data in replies.items()
        if data.get("message", "").startswith("Unknown mode")
    ]
    assert refused == []
