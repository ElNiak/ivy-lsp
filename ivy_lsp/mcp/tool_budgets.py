"""Per-tool time budgets, read by the tool runner.

The tool runner (``ivy_lsp.mcp.tools``) reads this table to compute each tool's
effective timeout, and derives the sidecar-delegation wait from it. This is a
leaf module: it imports nothing from ``ivy_lsp``. The table is slated to move
into the YAML configuration as defaults.
"""

from __future__ import annotations

TOOL_TIMEOUTS: dict[str, float] = {
    "ivy_verify": 900.0,
    "ivy_assumptions": 120.0,
    "ivy_compile": 360.0,
    "ivy_model_info": 60.0,
    "ivy_diagnostics": 120.0,
    "ivy_analysis": 60.0,
    "ivy_status": 10.0,
    "ivy_index": 300.0,
    "ivy_coverage": 120.0,
    "ivy_extract_requirements": 30.0,
    "ivy_manifest": 60.0,
    "ivy_readback": 30.0,
    # The search itself is milliseconds, but a cold call builds the
    # requirement graph first, so this matches its graph-backed peers
    # (ivy_coverage, ivy_diagnostics) rather than its own "fast" tier.
    "ivy_search": 120.0,
    "ivy_visualize": 60.0,
    "ivy_patterns": 60.0,
    "ivy_quality": 60.0,
    "ivy_propagation": 60.0,
    "ivy_rfc": 30.0,
    "ivy_workspace": 10.0,
    "ivy_workflow_state": 10.0,
    "ivy_iut_test": 360.0,
}

DEFAULT_TIMEOUT: float = 60.0

# No reader at present: the stdio bridge that added this headroom to a tool's
# budget was deleted. Slated to be renamed into the sidecar-delegation margin
# (delegation timeout = effective budget + margin) when this table moves to
# the YAML configuration.
BRIDGE_MARGIN_SECS: float = 30.0


def get_tool_budget(tool_name: str) -> float:
    """Return the base time budget for *tool_name* in seconds.

    Args:
        tool_name: Bare MCP tool name, e.g. ``ivy_verify``.

    Returns:
        The tool's configured budget, or :data:`DEFAULT_TIMEOUT` if unknown.
        Env overrides and the global scale factor are applied by the tool
        runner, not here.
    """
    return TOOL_TIMEOUTS.get(tool_name, DEFAULT_TIMEOUT)
