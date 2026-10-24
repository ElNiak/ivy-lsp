"""Markdown formatters for MCP tool results.

Each MCP tool has a dedicated formatter that converts its JSON result dict
into human-readable markdown.  ``format_tool_result()`` dispatches by tool
name; ``format_error()`` handles error/timeout responses.

The ``safe_tool`` decorator in ``tools/__init__`` calls these after the
tool handler returns, so tool files themselves remain unchanged (Phase 1).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

from ivy_lsp.mcp.tools.formatters.primitives import _code_block, _format_context_banner
from ivy_lsp.mcp.tools.formatters.traceability import (
    _format_ivy_coverage,
    _format_ivy_extract_requirements,
    _format_ivy_manifest,
)
from ivy_lsp.mcp.tools.formatters.verification import (
    _format_ivy_compile,
    _format_ivy_diagnostics,
    _format_ivy_model_info,
    _format_ivy_verification_dashboard,
    _format_ivy_verify,
)
from ivy_lsp.mcp.tools.formatters.visualization import (
    _format_ivy_capabilities,
    _format_ivy_health_check,
    _format_ivy_include_graph,
    _format_ivy_quality,
    _format_ivy_scope,
    _format_model_summary_requirements,
    _format_model_summary_table,
    _format_patterns_analysis,
    _format_patterns_check,
    _format_patterns_comparison,
    _format_patterns_scaffold,
    _format_patterns_validation,
    _format_viz_dependencies,
    _format_viz_layers,
    _format_viz_state_machine,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Import per-tool formatters from sub-modules
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Error formatter
# ---------------------------------------------------------------------------


def format_error(data: dict) -> str:
    """Format an error/timeout response as markdown.

    ``error_summary`` is read alongside ``message`` and ``error`` because a
    failing ``ivy_verify`` sets only that key: ``verification.py`` fills it from
    ``extract_error_summary()``, whose whole job is to produce the human-readable
    one-liner this function wants (a failing check, else ``file:line: message``
    from the first error diagnostic, else the last line of raw output). Reading
    only ``message``/``error`` rendered the most informative failure the server
    produces as the literal ``**Error** -- Unknown error``.

    That mattered less than it looks on Claude Code, which delivers
    ``structuredContent`` rather than this text (see ``mcp/tools/__init__.py``),
    so the dict still carried ``error_summary`` and the model still saw it. It
    matters fully on any MCP client without ``structuredContent`` support, where
    this string is the only thing the user gets.

    When an explicit ``message`` and an ``error_summary`` both exist they say
    different things -- the caller's framing and the tool's diagnostic -- so both
    are emitted rather than the first one winning.
    """
    summary = data.get("error_summary")
    msg = data.get("message") or data.get("error") or summary or "Unknown error"
    parts = [f"**Error** -- {msg}"]

    if summary and summary != msg:
        parts.append(f"\n{summary}")

    note = data.get("note")
    if note:
        parts.append(f"\n> {note}")

    if data.get("timeout"):
        tool = data.get("tool", "unknown")
        parts.append(f"\nTool `{tool}` exceeded its timeout limit.")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Generic fallback
# ---------------------------------------------------------------------------


def _format_generic(data: dict) -> str:
    """Render any dict as indented JSON in a code fence (fallback)."""
    # Remove internal fields
    cleaned = {k: v for k, v in data.items() if not k.startswith("_")}
    return _code_block(json.dumps(cleaned, indent=2), "json")


# ---------------------------------------------------------------------------
# Dispatch registry
# ---------------------------------------------------------------------------

_FORMATTERS: dict[str, Callable | dict[str, Callable]] = {
    "ivy_verify": _format_ivy_verify,
    "ivy_compile": _format_ivy_compile,
    "ivy_model_info": _format_ivy_model_info,
    "ivy_diagnostics": {
        "structural": _format_ivy_diagnostics,
        "full": _format_ivy_diagnostics,
        "collisions": _format_ivy_diagnostics,
        "dashboard": _format_ivy_verification_dashboard,
    },
    "ivy_analysis": {
        "includes": _format_ivy_include_graph,
        "scope": _format_ivy_scope,
    },
    "ivy_status": {
        "capabilities": _format_ivy_capabilities,
        "health": _format_ivy_health_check,
    },
    "ivy_coverage": _format_ivy_coverage,
    "ivy_extract_requirements": _format_ivy_extract_requirements,
    "ivy_manifest": _format_ivy_manifest,
    "ivy_visualize": {
        "dependencies": _format_viz_dependencies,
        "state_machine": _format_viz_state_machine,
        "layers": _format_viz_layers,
        "summary": _format_model_summary_table,
        "requirements": _format_model_summary_requirements,
    },
    "ivy_patterns": {
        "analyze": _format_patterns_analysis,
        "validate": _format_patterns_validation,
        "compare": _format_patterns_comparison,
        "check": _format_patterns_check,
        "scaffold": _format_patterns_scaffold,
    },
    "ivy_propagation": _format_generic,
    "ivy_quality": _format_ivy_quality,
    "ivy_rfc": _format_generic,
}


def has_formatter(tool_name: str, data: dict) -> bool:
    """Whether a real per-tool formatter would handle ``data``.

    Mirrors :func:`format_tool_result`'s dispatch, including its mode lookup for
    the multi-mode tools, and reports False where that dispatch would fall
    through to :func:`_format_generic`.

    Exists so the caller can tell a *domain* failure -- a verification that ran
    and found errors, which the per-tool formatter renders in full -- from an
    *error envelope*, which has no per-tool shape to render.

    Args:
        tool_name: The MCP tool that produced ``data``.
        data: The result dict, needed for the mode lookup.

    Returns:
        True when a tool-specific formatter is registered and reachable.
    """
    entry = _FORMATTERS.get(tool_name)
    if entry is None:
        return False
    if isinstance(entry, dict):
        mode = data.get("mode") or data.get("action", "")
        return entry.get(mode) is not None
    return True


def format_tool_result(tool_name: str, data: dict) -> str:
    """Dispatch to a per-tool formatter, falling back to generic."""
    if not isinstance(data, dict):
        return _code_block(str(data))
    entry = _FORMATTERS.get(tool_name, _format_generic)
    if isinstance(entry, dict):
        mode = data.get("mode") or data.get("action", "")
        formatter = entry.get(mode, _format_generic)
    else:
        formatter = entry
    banner = _format_context_banner(data)
    try:
        body = formatter(data)
    except Exception as exc:
        logger.warning(
            "Formatter %s failed for tool %s (%s: %s); falling back to the generic formatter",
            getattr(formatter, "__name__", repr(formatter)),
            tool_name,
            type(exc).__name__,
            exc,
            exc_info=True,
        )
        try:
            body = _format_generic(data)
        except Exception as generic_exc:
            logger.warning(
                "Formatter %s failed for tool %s (%s: %s); falling back to a JSON code block",
                getattr(_format_generic, "__name__", repr(_format_generic)),
                tool_name,
                type(generic_exc).__name__,
                generic_exc,
                exc_info=True,
            )
            body = _code_block(json.dumps(data, indent=2), "json")
    return (banner + "\n" + body) if banner else body


__all__ = ["format_error", "format_tool_result", "has_formatter", "_format_generic"]
