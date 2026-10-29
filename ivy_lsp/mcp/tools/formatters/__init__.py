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

from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import preserved
from ivy_lsp.mcp.tools.formatters.primitives import (
    _code_block,
    _format_context_banner,
    _kv,
    _section,
    _table,
)
from ivy_lsp.mcp.tools.formatters.runs import (
    _format_ivy_iut_test,
    _format_ivy_workflow_state,
)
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

    On stdio a reply carries no ``structuredContent``, so this text, under the
    reply header, is all the model and the hooks get.

    When an explicit ``message`` and an ``error_summary`` both exist they say
    different things -- the caller's framing and the tool's diagnostic -- so both
    are emitted rather than the first one winning.

    Each of the result's ``warnings`` gets a ``> **Warning**:`` line: on stdio
    the reply's text is all its reader gets, so a warning attached to an error
    envelope (an Ivy install mismatch, a slot host's answer) is said here.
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

    for warning in data.get("warnings") or []:
        if isinstance(warning, str) and warning:
            parts.append(f"\n> **Warning**: {warning}")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Generic fallback
# ---------------------------------------------------------------------------


#: The fields the reply header states, left out of a generic body so that each
#: is said once.
_HEADER_FIELDS = frozenset({"outcome", "preserved_output"})


def _inline(value: Any) -> str:
    """A value on one line: a list comma-joined, a dict as ``key=value`` pairs."""
    if isinstance(value, list):
        return ", ".join(_inline(item) for item in value)
    if isinstance(value, dict):
        return "; ".join(f"{key}={_inline(item)}" for key, item in value.items())
    return " ".join(str(value).split("\n"))


def _cell(value: Any) -> str:
    """A table cell: one line, with ``|`` escaped."""
    return _inline(value).replace("|", "\\|")


def _uniform_rows(items: list) -> list[str] | None:
    """The shared keys of a list of flat dicts, or None when it is not one."""
    if not items or not all(isinstance(item, dict) for item in items):
        return None
    keys = list(items[0].keys())
    for item in items:
        if list(item.keys()) != keys:
            return None
        if any(isinstance(v, (dict, list)) for v in item.values()):
            return None
    return keys


def _generic_lines(data: dict, level: int, top: bool) -> list[str]:
    """The markdown lines of :func:`_format_generic` for one dict."""
    lines: list[str] = []
    for key, value in data.items():
        if str(key).startswith("_") or (top and key in _HEADER_FIELDS):
            continue
        if isinstance(value, dict):
            nested = _generic_lines(value, min(level + 1, 6), top=False)
            lines += ["", _section(str(key), level), *(nested or ["*(empty)*"])]
        elif isinstance(value, list):
            lines += ["", _section(str(key), level)]
            keys = _uniform_rows(value)
            if not value:
                lines.append("*(none)*")
            elif keys is not None:
                rows = [[_cell(item.get(k)) for k in keys] for item in value]
                lines.append(_table(keys, rows))
            else:
                lines += [f"- {_inline(item)}" for item in value]
        elif isinstance(value, str) and "\n" in value:
            lines += ["", _section(str(key), level), _code_block(value)]
        else:
            lines.append(_kv(str(key), _inline(value)))
    return lines


def _format_generic(data: dict) -> str:
    """Render any dict as markdown: the body of a tool with no formatter of its own.

    A scalar is a ``**key**: value`` line, a list of flat dicts sharing one set
    of keys is a table, any other list is a bullet list, a nested dict is a
    section of its own, and multi-line text is a code block. Internal fields
    (``_context`` and the like) and the fields the reply header states
    (``outcome``, ``preserved_output``) are left out.

    Args:
        data: The result dict.

    Returns:
        The markdown body.
    """
    lines = _generic_lines(data, level=3, top=True)
    return "\n".join(lines).strip("\n") or "*(no fields)*"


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
    "ivy_iut_test": _format_ivy_iut_test,
    "ivy_workflow_state": _format_ivy_workflow_state,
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


def format_reply(tool_name: str, data: dict, body: str) -> str:
    """One whole reply: the reply header, then *body*.

    The header states the outcome, the context banner, where the whole result
    is kept and the values hooks read
    (:func:`ivy_lsp.mcp.outcome.format_reply_header`), so the body never has to.

    Args:
        tool_name: The MCP tool that produced ``data``.
        data: The result dict, with its ``outcome`` when it has one.
        body: The markdown that follows the header, already cut to size.

    Returns:
        The reply's text.
    """
    header = _outcome.format_reply_header(
        data,
        banner=_format_context_banner(data),
        preserved_path=data.get(preserved.PATH_FIELD),
        tool=tool_name,
    )
    return header + body


def format_tool_result(tool_name: str, data: dict) -> str:
    """One whole reply for ``data``: the reply header, then its formatted body."""
    if not isinstance(data, dict):
        return _code_block(str(data))
    return format_reply(tool_name, data, format_tool_body(tool_name, data))


def format_tool_body(tool_name: str, data: dict) -> str:
    """Dispatch to a per-tool formatter, falling back to generic.

    Args:
        tool_name: The MCP tool that produced ``data``.
        data: The result dict.

    Returns:
        The reply's body, without the header :func:`format_reply` puts on it.
    """
    entry = _FORMATTERS.get(tool_name, _format_generic)
    if isinstance(entry, dict):
        mode = data.get("mode") or data.get("action", "")
        formatter = entry.get(mode, _format_generic)
    else:
        formatter = entry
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
    return body


__all__ = [
    "format_error",
    "format_reply",
    "format_tool_body",
    "format_tool_result",
    "has_formatter",
    "_format_generic",
]
