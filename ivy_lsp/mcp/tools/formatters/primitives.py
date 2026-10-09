"""Shared markdown building-block helpers for tool formatters."""

from __future__ import annotations

from typing import Any

from ivy_lsp.infra.config import get_config
from ivy_lsp.mcp.client import ROUTE_OWN, ROUTE_SLOT


def _section(title: str, level: int = 3) -> str:
    """Return a markdown section header."""
    return f"{'#' * level} {title}"


def _kv(key: str, value: Any) -> str:
    """Return a bold key-value line."""
    return f"**{key}**: {value}"


def _badge(label: str) -> str:
    """Return an inline badge like `[MUST]`."""
    return f"`{label}`"


def _pct_bar(pct: float, width: int = 20) -> str:
    """Return a text progress bar like [############........] 60.0%."""
    filled = int(round(pct / 100 * width))
    bar = "#" * filled + "." * (width - filled)
    return f"[{bar}] {pct:.1f}%"


def _diag_line(d: dict) -> str:
    """Format a single diagnostic as a bullet line."""
    sev = d.get("severity", "info")
    icon = {"error": "X", "warning": "!", "hint": "?", "info": "i"}.get(sev, "-")
    loc = d.get("file", "")
    line = d.get("line")
    if loc and line:
        loc = f"`{loc}:{line}`"
    elif loc:
        loc = f"`{loc}`"
    elif line:
        loc = f"line {line}"
    msg = d.get("message", "")
    parts = [f"[{icon}]"]
    if loc:
        parts.append(loc)
    parts.append(msg)
    return "- " + " ".join(parts)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    """Build a markdown table from headers and rows."""
    lines = ["| " + " | ".join(str(h) for h in headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def _code_block(content: str, lang: str = "") -> str:
    """Wrap content in a fenced code block."""
    return f"```{lang}\n{content}\n```"


def _bullet_list(items: list[str], max_items: int = 30) -> str:
    """Return a bullet list, truncating if needed."""
    lines = [f"- `{item}`" for item in items[:max_items]]
    if len(items) > max_items:
        lines.append(f"- ... and {len(items) - max_items} more")
    return "\n".join(lines)


def _format_context_banner(data: dict) -> str:
    """Render a one-line workspace/scope context banner as a blockquote.

    Reads ``_context`` from the result dict (injected by safe_tool).
    A delegated result's ``_context`` carries the route, rendered as a
    ``Sidecar host`` part, alone when the caller had no workspace.
    Returns empty string when no context is available or when
    the ``no_context_banner`` setting (``IVY_LSP_NO_CONTEXT_BANNER``) is on.
    """
    ctx = data.get("_context")
    if not ctx or get_config().no_context_banner:
        return ""
    parts: list[str] = []
    ws = ctx.get("workspace")
    if ws:
        layers = ", ".join(ctx.get("layers", []))
        parts.append(f"**Workspace**: {ws} ({layers})")
    elif ctx.get("mirror"):
        # Scope set without workspace
        parts.append("**Workspace**: (not set)")
    in_scope = ctx.get("files_in_scope")
    total = ctx.get("files_total")
    if in_scope is not None and total is not None:
        parts.append(f"**Files**: {in_scope}/{total}")
    col_scope = ctx.get("collisions_in_scope")
    col_total = ctx.get("collisions_total")
    if col_total and col_total > 0:
        parts.append(f"**Collisions**: {col_scope or 0}/{col_total}")
    # Phase 2: mirror context
    mirror = ctx.get("mirror")
    if mirror:
        ivy_role = ctx.get("ivy_role", "unknown")
        tests_role = ctx.get("tests_role", "unknown")
        closure = ctx.get("closure_size", "?")
        parts.append(
            f"**Mirror**: {mirror} (Ivy={ivy_role}, tests {tests_role}, {closure} files)"
        )
    if "route" in ctx:
        parts.append(_sidecar_host_part(ctx))
    if not parts:
        return ""
    return "> " + " | ".join(parts) + "\n"


_RULE_WORDS = {ROUTE_OWN: "own", ROUTE_SLOT: "workspace slot"}


def _sidecar_host_part(ctx: dict) -> str:
    """The banner part naming the sidecar host that ran a delegated call.

    Args:
        ctx: A delegated result's ``_context``, which carries ``route`` (the rule
            the host was held by, or ``None``) and ``host_session_id``.

    Returns:
        ``**Sidecar host**: <rule>, session <id>``, with ``rule not recorded``
        and ``session not named`` standing in for a ``None``.
    """
    rule = _RULE_WORDS.get(ctx.get("route"), "rule not recorded")
    session = ctx.get("host_session_id")
    named = f"session {session}" if session else "session not named"
    return f"**Sidecar host**: {rule}, {named}"
