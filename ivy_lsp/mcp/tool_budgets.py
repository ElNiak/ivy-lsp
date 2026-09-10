"""Per-tool time budgets, shared by the tool runner and the stdio bridge.

This is a deliberate leaf module: ``ivy_lsp.mcp.bridge`` is a thin stdio shim
that imports almost nothing, and importing ``ivy_lsp.mcp.tools`` would pull the
whole tool registry into every bridge process. Both need the same numbers --
the bridge is the OUTERMOST timeout layer, so a budget it does not know about
is a budget no tool can actually spend.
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

# Headroom the bridge allows a tool beyond its own budget, so the server's
# timeout fires first and returns a real diagnostic. If the bridge fired first
# the client would get a generic transport error while the server kept working
# on a request nobody is waiting for.
BRIDGE_MARGIN_SECS: float = 30.0


def get_tool_budget(tool_name: str) -> float:
    """Return the base time budget for *tool_name* in seconds.

    Args:
        tool_name: Bare MCP tool name, e.g. ``ivy_verify``.

    Returns:
        The tool's configured budget, or :data:`DEFAULT_TIMEOUT` if unknown.
        Env overrides and the global scale factor are applied by the tool
        runner, not here -- the bridge deliberately uses the unscaled base
        plus :data:`BRIDGE_MARGIN_SECS`.
    """
    return TOOL_TIMEOUTS.get(tool_name, DEFAULT_TIMEOUT)
