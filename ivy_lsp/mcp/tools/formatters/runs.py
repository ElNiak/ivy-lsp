"""Formatters for the two tools that record a run: an IUT test, the workflow state.

The values hooks read from them (an IUT run's verdict and output directory, a
record act's ids) are stated by the reply header, so these bodies hold the rest.
"""

from __future__ import annotations

from ivy_lsp.mcp.tools.formatters.primitives import _code_block, _section


def _format_ivy_iut_test(data: dict) -> str:
    """Format an ``ivy_iut_test`` result: its verdict, summary and output tails.

    Args:
        data: The IUT run's result dict.

    Returns:
        The markdown body.
    """
    from ivy_lsp.mcp.tools.formatters import _format_generic

    verdict = data.get("verdict") or "unknown"
    lines = [_section(f"IUT Test: {verdict}", 2)]
    summary = data.get("experiment_summary")
    if isinstance(summary, dict) and summary:
        lines += ["", _section("Experiment summary"), _format_generic(summary)]
    for key, title in (
        ("error", "Error"),
        ("test_stdout", "Test output (tail)"),
        ("test_stderr", "Test errors (tail)"),
        ("iut_logs", "IUT logs (tail)"),
    ):
        text = data.get(key)
        if text:
            lines += ["", _section(title), _code_block(str(text))]
    return "\n".join(lines)


def _format_ivy_workflow_state(data: dict) -> str:
    """Format an ``ivy_workflow_state`` result, whatever its action.

    The result does not name its action, and each action returns its own
    fields, so the body is the generic rendering under one heading: scalars as
    ``**key**: value`` lines, journal entries and other uniform rows as tables.

    Args:
        data: The workflow-state result dict.

    Returns:
        The markdown body.
    """
    from ivy_lsp.mcp.tools.formatters import _format_generic

    return _section("Workflow state", 2) + "\n" + _format_generic(data)
