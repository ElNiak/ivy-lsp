"""Shared markdown building-block helpers for tool formatters."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Iterator, Sequence
from typing import Any, TypeVar

from ivy_lsp.infra.config import get_config
from ivy_lsp.mcp.client import ROUTE_OWN, ROUTE_SLOT

_T = TypeVar("_T")

#: Whether the call being answered asked for everything (``max_items=0``), set
#: by ``safe_tool`` at the start of each call: a formatter then shows every row.
render_everything: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ivy_render_everything", default=False
)

#: The cuts a formatter made in the body being rendered, as ``(shown, total)``
#: pairs; ``None`` outside :func:`noting_cuts`.
_cuts: contextvars.ContextVar[list[tuple[int, int]] | None] = contextvars.ContextVar(
    "ivy_formatter_cuts", default=None
)


@contextlib.contextmanager
def noting_cuts() -> Iterator[list[tuple[int, int]]]:
    """Collect the cuts :func:`capped` makes while a body is rendered.

    Yields:
        The list the cuts are appended to, as ``(shown, total)`` pairs.
    """
    noted: list[tuple[int, int]] = []
    token = _cuts.set(noted)
    try:
        yield noted
    finally:
        _cuts.reset(token)


def capped(rows: Sequence[_T], limit: int) -> list[_T]:
    """The rows a formatter shows: the first *limit*, or every one.

    Every row is shown when *limit* is 0 or less, when the call asked for
    everything (:data:`render_everything`), or when there are no more than
    *limit*. A cut is noted (:func:`noting_cuts`), so the reply's closing
    line names where the whole result is; the formatter says what it left out.

    Args:
        rows: The rows to show.
        limit: The most to show.

    Returns:
        The rows shown, as a new list.
    """
    if limit <= 0 or render_everything.get() or len(rows) <= limit:
        return list(rows)
    noted = _cuts.get()
    if noted is not None:
        noted.append((limit, len(rows)))
    return list(rows[:limit])


def _section(title: str, level: int = 3) -> str:
    """Return a markdown section header."""
    return f"{'#' * level} {title}"


def _kv(key: str, value: Any) -> str:
    """Return a bold key-value line."""
    return f"**{key}**: {value}"


def ended_early_lines(data: dict) -> list[str]:
    """The line saying that the deep index ended before it had read every file.

    The reply, or a part of it, then rests on the files read by that end. The
    line stands near the top of a body, as a long body is cut at its end.

    Args:
        data: The result dict.

    Returns:
        The one line, or nothing when *data* has no ``deep_index_ended_early``.
    """
    ended_early = data.get("deep_index_ended_early")
    if not ended_early:
        return []
    return [
        _kv(
            "Deep index ended early",
            f"{ended_early['reread']} of {ended_early['of']} test entry points "
            "and verification harnesses re-read",
        )
    ]


def _badge(label: str) -> str:
    """Return an inline badge like `[MUST]`."""
    return f"`{label}`"


def _pct_bar(pct: float, width: int = 20) -> str:
    """Return a text progress bar like [############........] 60.0%."""
    filled = int(round(pct / 100 * width))
    bar = "#" * filled + "." * (width - filled)
    return f"[{bar}] {pct:.1f}%"


def _inline(value: Any) -> str:
    """A value on one line: a list comma-joined, a dict as ``key=value`` pairs."""
    if isinstance(value, list):
        return ", ".join(_inline(item) for item in value)
    if isinstance(value, dict):
        return "; ".join(f"{key}={_inline(item)}" for key, item in value.items())
    return " ".join(str(value).split("\n"))


def _cell(value: Any) -> str:
    """A table cell: one line, with ``|`` escaped so it cannot end the cell."""
    return _inline(value).replace("|", "\\|")


def _code_cell(value: Any) -> str:
    """A name or path as inline code, or ``—`` when there is none."""
    return f"`{value}`" if value else "—"


def _table(headers: list[Any], rows: list[list[Any]]) -> str:
    """Build a markdown table from headers and rows, each cell through :func:`_cell`.

    Args:
        headers: The column titles.
        rows: The rows, each a list of cell values, raw: the table escapes them.

    Returns:
        The table, with no blank line around it.
    """
    lines = ["| " + " | ".join(_cell(h) for h in headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(_cell(c) for c in row) + " |")
    return "\n".join(lines)


def _rows_more(shown: int, total: int) -> list[str]:
    """The line under a capped table naming how many rows it leaves out, or nothing.

    Apart from the table, after a blank line: a line straight after a table
    reads as one of its rows.

    Args:
        shown: The rows the table shows.
        total: The list's whole length, any rows its handler cut included.

    Returns:
        ``["", "*… and N more rows*"]``, or ``[]`` when nothing was left out.
    """
    if total <= shown:
        return []
    return [
        "",
        f"*… and {total - shown} more {'row' if total - shown == 1 else 'rows'}*",
    ]


def clipped(text: Any, limit: int) -> str:
    """A text cut to *limit* characters, ending with ``…`` when it is cut.

    A cut is noted (:func:`noting_cuts`), as :func:`capped` notes one, so the
    reply's closing line names the whole result, where the text is whole. A
    call that asked for everything (:data:`render_everything`) is not cut.

    Args:
        text: The text; ``None`` is the empty text.
        limit: The most characters to keep.

    Returns:
        The text, whole or cut.
    """
    whole = "" if text is None else str(text)
    if render_everything.get() or len(whole) <= limit:
        return whole
    noted = _cuts.get()
    if noted is not None:
        noted.append((limit, len(whole)))
    return whole[:limit] + "…"


def _location(file: Any, line: Any = None) -> str:
    """Where a row points: ``file:line`` or ``file`` as code, ``line N``, or ``—``.

    A line of 0 is a line: only ``None`` and the empty string are none.
    """
    has_line = line is not None and line != ""
    if file and has_line:
        return f"`{file}:{line}`"
    if file:
        return f"`{file}`"
    if has_line:
        return f"line {line}"
    return "—"


def sites_cell(sites: Sequence[dict], limit: int = 3) -> str:
    """A collapsed row's sites: the first *limit* (:func:`capped`), then ``+N more``.

    Args:
        sites: ``{file, line}`` per site.
        limit: The most sites to name.

    Returns:
        The cell's text.
    """
    shown = capped(sites, limit)
    text = ", ".join(_location(s.get("file"), s.get("line")) for s in shown)
    if len(sites) > len(shown):
        text += f" +{len(sites) - len(shown)} more"
    return text


def diag_table(diags: Sequence[dict], limit: int, file: Any = None) -> list[str]:
    """Diagnostics as a table: one row per distinct finding, the first *limit* shown.

    A row a shaping step collapsed (:mod:`ivy_lsp.mcp.tools.facts_once`) carries
    ``count`` and ``seen_in``; the table then adds a Count and a Seen in column,
    the sites cut to three (:func:`sites_cell`'s rule, for names).

    Args:
        diags: The diagnostics.
        limit: The most rows to show.
        file: The file the reply header already names, when it names one: a
            row in that file shows its line alone.

    Returns:
        The table's lines, and the line naming the rows left out.
    """
    collapsed = any("count" in d or "seen_in" in d for d in diags)
    headers = ["Severity", "Location", "Message"]
    if collapsed:
        headers += ["Count", "Seen in"]
    shown = capped(diags, limit)
    rows = []
    for d in shown:
        own_file = file and d.get("file") == file
        row = [
            d.get("severity", "info"),
            _location(None if own_file else d.get("file"), d.get("line")),
            d.get("message", ""),
        ]
        if collapsed:
            # A row nothing collapsed names the one run or layer it came from.
            seen_in = d.get("seen_in") or ([d["source"]] if d.get("source") else [])
            row += [d.get("count", 1), _names_cell(seen_in)]
        rows.append(row)
    return [_table(headers, rows), *_rows_more(len(shown), len(diags))]


def _names_cell(names: Sequence[str], limit: int = 3) -> str:
    """Up to *limit* names (:func:`capped`), then ``+N more``."""
    shown = capped(names, limit)
    text = ", ".join(str(name) for name in shown)
    if len(names) > len(shown):
        text += f" +{len(names) - len(shown)} more"
    return text


def _code_block(content: str, lang: str = "") -> str:
    """Wrap content in a fenced code block."""
    return f"```{lang}\n{content}\n```"


def _listed(lines: list[str], total: int, limit: int = 30) -> list[str]:
    """A list's first *limit* bullet *lines* (:func:`capped`), then how many more.

    *total* counts the whole list, any rows its handler cut included, so the
    "more" line names everything the reply leaves out of it.

    Args:
        lines: One bullet line per row the result carries.
        total: The list's length before any cut.
        limit: The most rows to show.

    Returns:
        The lines to show.
    """
    shown = capped(lines, limit)
    if total > len(shown):
        shown.append(f"- ... and {total - len(shown)} more")
    return shown


def _bullet_list(items: list[str], max_items: int = 30) -> str:
    """A bullet list of the first *max_items* (:func:`capped`), then how many more."""
    shown = capped(items, max_items)
    lines = [f"- `{item}`" for item in shown]
    if len(items) > len(shown):
        lines.append(f"- ... and {len(items) - len(shown)} more")
    return "\n".join(lines)


def _warning_lines(data: dict) -> list[str]:
    """The result's ``warnings``, each a line of prose."""
    warnings = data.get("warnings", [])
    if not warnings:
        return []
    return ["", *(f"> **Warning**: {w}" for w in warnings)]


def _headed(heading: str, data: dict) -> list[str]:
    """A body's heading, and under it the reply's warnings.

    They stand first because a long body is cut at its end.
    """
    warnings = _warning_lines(data)
    return [heading, *warnings, ""] if warnings else [heading]


def _warnings_apart(data: dict) -> tuple[list[str], dict]:
    """A result's warnings as the lines that open its body, and the other fields.

    For a body with no heading of its own to stand under (:func:`_headed`).
    """
    warnings = _warning_lines(data)
    if not warnings:
        return [], data
    rest = {key: value for key, value in data.items() if key != "warnings"}
    return [*warnings[1:], ""], rest


def _format_context_banner(data: dict) -> str:
    """Render a one-line workspace/scope context banner as a blockquote.

    Reads ``_context`` from the result dict (injected by safe_tool), and the
    result's own ``scope_reading`` (a coverage call's) for its Scope part.
    A delegated result's ``_context`` carries the route, rendered as a
    ``Sidecar host`` part, alone when the caller had no workspace.
    Returns empty string when there is neither, or when
    the ``no_context_banner`` setting (``IVY_LSP_NO_CONTEXT_BANNER``) is on.
    """
    ctx = data.get("_context") or {}
    reading = data.get("scope_reading")
    if not (ctx or reading) or get_config().no_context_banner:
        return ""
    parts: list[str] = []
    ws = ctx.get("workspace")
    if ws:
        layers = ", ".join(ctx.get("layers", []))
        parts.append(f"**Workspace**: {ws} ({layers})")
    elif reading:
        # Scope read without workspace
        parts.append("**Workspace**: (not set)")
    in_scope = ctx.get("files_in_scope")
    total = ctx.get("files_total")
    if in_scope is not None and total is not None:
        parts.append(f"**Files**: {in_scope}/{total}")
    col_scope = ctx.get("collisions_in_scope")
    col_total = ctx.get("collisions_total")
    if col_total and col_total > 0:
        parts.append(f"**Collisions**: {col_scope or 0}/{col_total}")
    if reading:
        parts.append(_scope_part(reading))
    if "route" in ctx:
        parts.append(_sidecar_host_part(ctx))
    if not parts:
        return ""
    return "> " + " | ".join(parts) + "\n"


_READ_AS_WORDS = {
    "test_scope": "test scope",
    "directory": "directory",
    "file": "file",
}


def _scope_part(reading: dict) -> str:
    """The banner part naming what a coverage call read.

    Args:
        reading: A result's ``scope_reading``: ``{path, read_as, files}``.

    Returns:
        ``**Scope**: <path> (<reading>, <n> files)`` -- for a protocol's folder,
        ``**Scope**: protocol-testing/<p> (protocol, <n> files)``, the
        ``read_as`` word printed as itself -- or ``**Scope**: whole model (<n>
        files)`` when the call had neither a path nor a protocol's folder.
    """
    files = reading["files"]
    count = f"{files} {'file' if files == 1 else 'files'}"
    read_as = reading["read_as"]
    if read_as == "whole_model":
        return f"**Scope**: whole model ({count})"
    words = _READ_AS_WORDS.get(read_as, read_as)
    return f"**Scope**: {reading['path']} ({words}, {count})"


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
