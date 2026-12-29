"""Formatters for the two tools that record a run: an IUT test, the workflow state.

The values hooks read from them (an IUT run's verdict and output directory, a
record act's ids) are stated by the reply header, so these bodies hold the rest.
"""

from __future__ import annotations

from ivy_lsp.mcp.tools.formatters.primitives import (
    _code_block,
    _headed,
    _section,
    _warnings_apart,
)


def _format_ivy_iut_test(data: dict) -> str:
    """Format an ``ivy_iut_test`` result: its verdict, warnings, summary and tails.

    Args:
        data: The IUT run's result dict.

    Returns:
        The markdown body.
    """
    from ivy_lsp.mcp.tools.formatters import _format_generic

    verdict = data.get("verdict") or "unknown"
    lines = _headed(_section(f"IUT Test: {verdict}", 2), data)
    summary = data.get("experiment_summary")
    if isinstance(summary, dict) and summary:
        lines += ["", _section("Experiment summary"), _format_generic(summary)]
    for key, title in (
        ("error", "Error"),
        ("test_stdout", "Test output"),
        ("test_stderr", "Test errors"),
        ("iut_logs", "IUT logs"),
    ):
        text = data.get(key)
        if text:
            # A tail names the whole text's length; the closing line names
            # where the whole is.
            total = data.get(f"{key}_total")
            if isinstance(total, int) and total > len(str(text)):
                title += f" (last {len(str(text))} of {total} characters)"
            lines += ["", _section(title), _code_block(str(text))]
    return "\n".join(lines)


def _format_ivy_workflow_state(data: dict) -> str:
    """Format an ``ivy_workflow_state`` result, whatever its action.

    The result does not name its action, and each action returns its own
    fields, so the body is the generic rendering under one heading and the
    warnings: scalars as ``**key**: value`` lines, journal entries and other
    uniform rows as tables.

    Args:
        data: The workflow-state result dict.

    Returns:
        The markdown body.
    """
    from ivy_lsp.mcp.tools.formatters import _format_generic

    _warnings, rest = _warnings_apart(data)
    heading = _headed(_section("Workflow state", 2), data)
    return "\n".join([*heading, _format_generic(rest)])
