"""Built-in per-tool time budgets: the defaults of the ``tool_timeouts`` map.

``ivy_lsp.infra.config`` imports this table as the defaults of the
``tool_timeouts`` key of ``.ivy-lsp.yaml``, and computes each tool's effective
timeout from it (file rows and env overrides applied there). This is a leaf
module: it imports nothing from ``ivy_lsp``, because the configuration loader
imports it and the loader must stay importable from every other module.
"""

from __future__ import annotations

TOOL_TIMEOUTS: dict[str, float] = {
    "ivy_verify": 900.0,
    # Derived, both: the effective default is compile_timeout + 60, computed in
    # ivy_lsp.infra.config unless a file row sets it. 360 is that value at the
    # default compile_timeout (300 s).
    "ivy_assumptions": 360.0,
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

# Default of the ``delegation_margin`` setting. A delegated call waits its
# runner deadline plus this margin (the delegation deadline), and passes the
# same value to the transport as that call's ``sse_read_timeout``.
DELEGATION_MARGIN_SECS: float = 30.0
