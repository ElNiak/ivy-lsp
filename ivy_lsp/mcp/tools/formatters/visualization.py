"""Formatters for visualization, analysis, pattern, and quality MCP tools.

Covers: ivy_include_graph, ivy_capabilities, ivy_scope, ivy_health_check,
ivy_visualize, ivy_model_summary, ivy_patterns, ivy_quality.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from ivy_lsp.mcp.tools.formatters.primitives import (
    _badge,
    _bullet_list,
    _code_block,
    _kv,
    _pct_bar,
    _section,
    _table,
)

# ---------------------------------------------------------------------------
# Analysis formatters
# ---------------------------------------------------------------------------


def _format_ivy_include_graph(data: dict) -> str:
    # Single-file mode
    if "file" in data:
        file_ = data["file"]
        parts = [f"## Include Graph: `{file_}`"]

        unchecked = data.get("includes_unchecked")
        if unchecked is not None:
            parts.append("")
            parts.append(
                "**INCOMPLETE:** "
                + data.get(
                    "note",
                    f"no include resolver in this process; {unchecked} includes "
                    "unchecked",
                )
            )

        includes = data.get("includes", [])
        if includes:
            parts.append("")
            parts.append(_section("Includes"))
            for inc in includes:
                mod = inc.get("module", "")
                resolved = inc.get("resolved_path")
                line = f"- `{mod}`"
                if resolved:
                    line += f" -> `{resolved}`"
                candidates = inc.get("candidates")
                if candidates and len(candidates) > 1:
                    line += f" *(ambiguous: {len(candidates)} candidates)*"
                parts.append(line)
        else:
            parts.append("\nNo includes.")

        included_by = data.get("included_by", [])
        if included_by:
            parts.append("")
            parts.append(_section("Included By"))
            parts.append(_bullet_list(included_by))

        transitive = data.get("transitive_includes", [])
        if transitive:
            parts.append("")
            parts.append(_section(f"Transitive Closure ({len(transitive)})"))
            parts.append(_bullet_list(transitive))

        return "\n".join(parts)

    # Full graph mode
    files = data.get("files", {})
    total = data.get("total_files", len(files))
    parts = [f"## Include Graph (full workspace)"]
    parts.append(_kv("Total files", total))
    if files:
        parts.append("")
        for fp, info in list(files.items())[:30]:
            incs = info.get("includes", [])
            parts.append(f"- `{fp}` ({len(incs)} includes)")
        if len(files) > 30:
            parts.append(f"- ... and {len(files) - 30} more files")
    return "\n".join(parts)


def _engine_side(engine: dict) -> str:
    """One side's engine code in words: its mode and commit, or ``not told``.

    A told report with no mode reads ``told without a mode``, the plugin's
    words for it.
    """
    if not engine.get("told"):
        return "not told"
    if engine.get("mode") is None:
        return "told without a mode"
    commit = engine.get("commit")
    return f"{engine.get('mode')}, commit {commit if commit is not None else 'unknown'}"


def _engine_lines(engine: dict) -> list[str]:
    """The ``ivy_status`` engine section as ``_kv`` lines.

    Args:
        engine: The section :func:`~ivy_lsp.infra.engine_code.ivy_status_engine`
            returns.

    Returns:
        This server's engine code, the Language Server's, the comparison, and
        the note when there is one.
    """
    uncommitted = engine.get("uncommitted")
    own = _engine_side(engine)
    if engine.get("told"):
        count = "not reported" if uncommitted is None else uncommitted
        own += f", uncommitted {count}"

    language_server = engine.get("language_server")
    if not isinstance(language_server, dict):
        host = "none"
    else:
        where = (
            f"{language_server.get('route')} route, "
            f"port {language_server.get('port')}"
        )
        if not language_server.get("reported"):
            host = f"{where}: not reported"
        elif not isinstance(language_server.get("engine"), dict):
            host = f"{where}: cannot be read"
        else:
            host = f"{where}: {_engine_side(language_server['engine'])}"

    lines = [
        _kv("This server", own),
        _kv("Language Server", host),
        _kv("Comparison", engine.get("comparison")),
    ]
    if engine.get("note"):
        lines.append(_kv("Note", engine["note"]))
    return lines


def _format_ivy_capabilities(data: dict) -> str:
    parts = ["## Ivy Capabilities"]

    # CLI tools
    cli_tools = data.get("cli_tools", {})
    if cli_tools:
        parts.append(_section("CLI Tools"))
        for tool, available in cli_tools.items():
            icon = "+" if available else "-"
            parts.append(f"- [{icon}] `{tool}`")

    # MCP tools
    mcp_tools = data.get("mcp_tools", {})
    mcp_count = data.get("mcp_tool_count", len(mcp_tools))
    if mcp_tools:
        parts.append("")
        parts.append(_section(f"MCP Tools ({mcp_count})"))
        by_category: dict[str, list[str]] = {}
        for name, meta in mcp_tools.items():
            cat = meta.get("category", "other") if isinstance(meta, dict) else "other"
            by_category.setdefault(cat, []).append(name)
        for cat in sorted(by_category):
            tools = sorted(by_category[cat])
            parts.append(f"- **{cat}**: {', '.join(f'`{t}`' for t in tools)}")

    staging = data.get("staging_health")
    if staging:
        parts.append("")
        parts.append(_section("Staging Health"))
        if isinstance(staging, dict):
            for k, v in staging.items():
                parts.append(f"- {_kv(k, v)}")
        else:
            parts.append(str(staging))

    engine = data.get("engine")
    if isinstance(engine, dict):
        parts.append("")
        parts.append(_section("Engine"))
        parts.extend(f"- {line}" for line in _engine_lines(engine))

    return "\n".join(parts)


def _format_ivy_scope(data: dict) -> str:
    file_ = data.get("file", "")
    parts = [f"## Scope: `{file_}`"]

    mirrors = data.get("endpoint_mirrors", [])
    if "test_scope" in data:
        own = data["test_scope"]
        if own:
            parts.append(
                _kv("Test scope", f"`{own.get('path', '')}` ({own.get('kind', '')})")
            )
        elif mirrors:
            parts.append(
                _kv("Test scope", "none of its own; the tests that hold it follow")
            )

    if mirrors:
        roles = data.get("mirror_roles") or {}
        parts.append(_kv("Endpoint mirrors", len(mirrors)))
        for m in mirrors:
            role = roles.get(m)
            parts.append(f"  - `{m}` -> {role}" if role else f"  - `{m}`")
    else:
        parts.append("No test scope holds this file.")

    role = data.get("tester_role")
    if role:
        parts.append(_kv("Tester role", role))

    closure_size = data.get("include_closure_size")
    if closure_size is not None:
        parts.append(_kv("Include closure", f"{closure_size} files"))

    closure = data.get("include_closure", [])
    if closure:
        parts.append("")
        parts.append(_section("Include Closure"))
        parts.append(_bullet_list(closure))

    exported = data.get("exported_actions", [])
    if exported:
        parts.append("")
        parts.append(_section("Exported Actions"))
        parts.append(_bullet_list(exported))

    imported = data.get("imported_actions", [])
    if imported:
        parts.append("")
        parts.append(_section("Imported Actions"))
        parts.append(_bullet_list(imported))

    partition = data.get("partition")
    if partition:
        parts.append(_kv("Partition", partition))

    collision = data.get("collision_report")
    if collision:
        parts.append("")
        parts.append(_section("Collision Report"))
        parts.append(_kv("Basename", f"`{collision.get('basename', '')}`"))
        for v in collision.get("variants", []):
            parts.append(f"  - `{v}`")

    return "\n".join(parts)


def _install_value(value: object) -> str:
    """One install-record value: ``null``, ``true``/``false``, or text in backticks."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return f"`{value}`"


def _format_ivy_health_check(data: dict) -> str:
    parts = ["## Health Check"]

    server = data.get("server", {})
    if server:
        parts.append(_kv("Workspace", f"`{server.get('workspace', '')}`"))
        staging = server.get("staging_dir")
        if staging:
            parts.append(_kv("Staging", f"`{staging}`"))
        resolver = server.get("include_resolver")
        if isinstance(resolver, dict):
            if not resolver.get("available"):
                parts.append(
                    _kv("Include resolver", f"unavailable ({resolver.get('reason')})")
                )
            elif resolver.get("error"):
                parts.append(
                    _kv(
                        "Include resolver",
                        f"available, health failed: {resolver['error']}",
                    )
                )
            else:
                parts.append(
                    _kv(
                        "Include resolver",
                        f"{resolver.get('layer_count')} layers, "
                        f"{resolver.get('files_mapped_to_layers')} files mapped, "
                        f"{resolver.get('symlink_failures')} symlink failures",
                    )
                )

    model = data.get("model_status", {})
    if model:
        state = model.get("state", "unknown")
        parts.append(_kv("Model", state))
        if model.get("error"):
            parts.append(f"  > Error: {model['error']}")

    workspace_context = data.get("workspace_context")
    if workspace_context:
        parts.append(_kv("Workspace context", workspace_context))

    # The server's Ivy install record: the health runbook decides on its
    # origin and match, and on stdio this body is where a model reads them.
    install = data.get("ivy_install")
    if isinstance(install, dict):
        parts.append("")
        parts.append(_section("Ivy install"))
        for key, value in install.items():
            parts.append(_kv(key, _install_value(value)))
    elif install:
        parts.append(_kv("Ivy install", install))

    protocols = data.get("protocols")
    if protocols:
        parts.append(
            _kv(
                "Protocols",
                ", ".join(
                    f"{name} {info.get('status', '?')} ({info.get('files', '?')})"
                    for name, info in protocols.items()
                ),
            )
        )

    engine = data.get("engine")
    if isinstance(engine, dict):
        parts.append("")
        parts.append(_section("Engine"))
        parts.extend(_engine_lines(engine))

    # Capabilities
    caps = data.get("capabilities", {})
    if caps:
        parts.append("")
        parts.append(_section("Capabilities"))
        for tool, avail in caps.items():
            icon = "+" if avail else "-"
            parts.append(f"- [{icon}] `{tool}`")

    # File count
    wf = data.get("workspace_files")
    if wf is not None and wf >= 0:
        basis = data.get("workspace_files_basis")
        parts.append(_kv("Workspace files", f"{wf} ({basis})" if basis else wf))

    # Verification cache
    vcache = data.get("verification_cache")
    if vcache and not vcache.get("error"):
        parts.append("")
        parts.append(_section("Verification Cache"))
        parts.append(_kv("Size", vcache.get("cache_size", 0)))
        parts.append(_kv("Verified", len(vcache.get("verified_files", []))))
        parts.append(_kv("Failed", len(vcache.get("failed_files", []))))

    # Tool metrics
    metrics = data.get("tool_metrics", {})
    if metrics:
        parts.append("")
        parts.append(_section("Tool Metrics"))
        rows = []
        for tn, m in sorted(metrics.items()):
            rows.append(
                [
                    tn,
                    str(m.get("call_count", 0)),
                    f"{m.get('avg_duration_seconds', 0):.2f}s",
                    str(m.get("error_count", 0)),
                    str(m.get("timeout_count", 0)),
                ]
            )
        parts.append(
            _table(
                ["Tool", "Calls", "Avg Duration", "Errors", "Timeouts"],
                rows,
            )
        )

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Visualization formatters (ivy_visualize, one per mode)
#
# Each reads only keys its handler returns: lsp/viz_graphs.py for the three
# graph modes, lsp/visualization.py for summary and requirements.
# ---------------------------------------------------------------------------

# The monitor slots of a requirements-mode action, in render order.
_MONITOR_SLOTS = ("before", "after", "around", "implement", "direct")


def _count_of(shown: int, total: Any) -> str:
    """Return ``shown``, or ``shown of total`` when the list was cut."""
    return f"{shown} of {total}" if total is not None else str(shown)


def _node_labels(nodes: list) -> dict:
    """Map each graph node's id to its label, for rendering edge endpoints."""
    return {n.get("id"): n.get("label") or n.get("id") for n in nodes}


def _names(values: list, limit: int = 10) -> str:
    """Render up to *limit* names as inline code, noting how many were left out."""
    shown = ", ".join(f"`{v}`" for v in values[:limit])
    if len(values) > limit:
        shown += f", ... and {len(values) - limit} more"
    return shown


def _format_viz_dependencies(data: dict) -> str:
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])
    parts = ["## Action Dependencies"]
    parts.append(_kv("Nodes", _count_of(len(nodes), data.get("total_nodes"))))
    parts.append(_kv("Edges", _count_of(len(edges), data.get("total_edges"))))

    if nodes:
        parts.append("")
        parts.append(_section("Nodes"))
        for n in nodes[:30]:
            label = n.get("label") or n.get("id", "?")
            type_ = n.get("type", "")
            parts.append(f"- `{label}`" + (f" ({type_})" if type_ else ""))
        if len(nodes) > 30:
            parts.append(f"- ... and {len(nodes) - 30} more")

    if edges:
        labels = _node_labels(nodes)
        parts.append("")
        parts.append(_section("Edges"))
        for e in edges[:30]:
            source = labels.get(e.get("source"), e.get("source", "?"))
            target = labels.get(e.get("target"), e.get("target", "?"))
            line = f"- `{source}` -> `{target}`"
            if e.get("label"):
                line += f" via `{e['label']}`"
            elif e.get("type"):
                line += f" ({e['type']})"
            parts.append(line)
        if len(edges) > 30:
            parts.append(f"- ... and {len(edges) - 30} more")

    if data.get("truncated"):
        parts.append("\n*(truncated)*")

    return "\n".join(parts)


def _format_viz_state_machine(data: dict) -> str:
    nodes = data.get("nodes", [])
    transitions = data.get("transitions", [])
    parts = ["## State Machine View"]
    parts.append(_kv("Nodes", _count_of(len(nodes), data.get("total_nodes"))))
    parts.append(
        _kv(
            "Transitions",
            _count_of(len(transitions), data.get("total_transitions")),
        )
    )

    if nodes:
        parts.append("")
        parts.append(_section("Nodes"))
        for n in nodes[:20]:
            label = n.get("label") or n.get("id", "?")
            type_ = n.get("type", "")
            parts.append(f"- `{label}`" + (f" ({type_})" if type_ else ""))
        if len(nodes) > 20:
            parts.append(f"- ... and {len(nodes) - 20} more")

    if transitions:
        labels = _node_labels(nodes)
        parts.append("")
        parts.append(_section("Transitions"))
        for t in transitions[:20]:
            source = labels.get(t.get("source"), t.get("source", "?"))
            target = labels.get(t.get("target"), t.get("target", "?"))
            line = f"- `{t.get('action', '?')}`: `{source}` -> `{target}`"
            guards = t.get("guards") or []
            if guards:
                line += f" [guards: {'; '.join(guards)[:120]}]"
            parts.append(line)
        if len(transitions) > 20:
            parts.append(f"- ... and {len(transitions) - 20} more")

    if data.get("truncated"):
        parts.append("\n*(truncated)*")

    return "\n".join(parts)


def _format_viz_layers(data: dict) -> str:
    layers = data.get("layers", [])
    parts = ["## Layered Overview"]
    parts.append(_kv("Layers", _count_of(len(layers), data.get("total_layers"))))

    for layer in layers[:20]:
        name = layer.get("file") or layer.get("module") or "?"
        actions = layer.get("actions", [])
        state_vars = layer.get("stateVars", [])
        parts.append(
            f"- **{name}**: {len(actions)} actions, {len(state_vars)} state vars, "
            f"{layer.get('requirements', 0)} requirements"
        )
        if actions:
            parts.append(f"  - actions: {_names(actions)}")
        if state_vars:
            parts.append(f"  - state vars: {_names(state_vars)}")
    if len(layers) > 20:
        parts.append(f"- ... and {len(layers) - 20} more")

    if data.get("truncated"):
        parts.append("\n*(truncated)*")

    return "\n".join(parts)


def _format_model_summary_table(data: dict) -> str:
    rows_data = data.get("rows", [])
    parts = ["## Model Summary"]

    if rows_data:
        rows = []
        for r in rows_data:
            rows.append(
                [
                    f"`{r.get('actionName', '?')}`",
                    str(r.get("totalRequirements", 0)),
                    str(r.get("stateVarsRead", 0)),
                    str(r.get("stateVarsWritten", 0)),
                ]
            )
        parts.append(
            _table(
                ["Action", "Requirements", "State Vars Read", "State Vars Written"],
                rows,
            )
        )

        if data.get("total") is not None:
            parts.append(f"*(showing {len(rows_data)} of {data['total']} rows)*")
        if data.get("hasMore"):
            parts.append("*(more rows available)*")
    else:
        parts.append("No actions found.")

    totals = data.get("totals")
    if totals:
        parts.append(
            _kv(
                "Totals",
                f"{totals.get('actions', 0)} actions, "
                f"{totals.get('requirements', 0)} requirements, "
                f"{totals.get('stateVars', 0)} state vars, "
                f"{totals.get('rfcTagsCovered', 0)}/{totals.get('rfcTagsTotal', 0)} "
                "RFC tags",
            )
        )

    return "\n".join(parts)


def _format_model_summary_requirements(data: dict) -> str:
    actions = data.get("actions", [])
    parts = ["## Action Requirements"]

    if not actions:
        parts.append("No action requirements found.")
        return "\n".join(parts)

    for a in actions[:30]:
        monitors = a.get("monitors", {})
        entries = [
            (slot, entry) for slot in _MONITOR_SLOTS for entry in monitors.get(slot, [])
        ]
        parts.append(
            f"\n**`{a.get('actionName', '?')}`** ({len(entries)} requirements)"
        )
        for slot, entry in entries[:10]:
            kind = entry.get("kind", "")
            text = entry.get("formulaText", "")[:80]
            parts.append(
                f"- {slot}: {_badge(kind)} {text}" if kind else f"- {slot}: {text}"
            )
        if len(entries) > 10:
            parts.append(f"  - ... and {len(entries) - 10} more")
    if len(actions) > 30:
        parts.append(f"\n... and {len(actions) - 30} more actions")

    pagination = data.get("pagination") or {}
    if pagination.get("hasMore"):
        parts.append(
            f"\n*(showing {len(actions)} of {pagination.get('total', '?')} actions; "
            "more available)*"
        )

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Pattern formatters
#
# One per ivy_patterns mode, each reading only keys its reply carries:
# core/analysis/patterns.py builds the analyze, validate and scaffold replies and
# wraps compare's, whose patterns dict pattern_library.compare_protocols builds;
# the check is in mcp/tools/patterns.py.
# ---------------------------------------------------------------------------

# The most rows an analyze or validate table shows.
_PATTERN_ROWS_SHOWN = 50

# The severities validate builds, whose counts come first, in this order.
_SEVERITIES = ("error", "warning", "info")


def _cell(value: Any) -> str:
    """Return a table cell's text, its ``|`` escaped so it cannot end the cell."""
    return str(value).replace("|", "\\|")


def _code_cell(value: Any) -> str:
    """Return a name or path as an inline-code cell, or ``—`` when it is null."""
    return f"`{_cell(value)}`" if value else "—"


def _format_patterns_check(data: dict) -> str:
    protocol = data.get("protocol", "?")
    score = data.get("completeness_score", 0)
    present = data.get("present", 0)
    total = data.get("total_layers", 0)
    parts = [f"## Pattern Check: `{protocol}`"]
    parts.append(_pct_bar(score))
    parts.append(
        f"{present}/{total} layers present ({data.get('total_ivy_files', 0)} .ivy files)"
    )
    parts.append(_kv("Manifest", "Yes" if data.get("has_manifest") else "No"))

    layers_present = data.get("layers_present", [])
    if layers_present:
        parts.append("")
        parts.append(_section("Present Layers"))
        for lp in layers_present:
            files = ", ".join(f"`{f}`" for f in lp.get("files", []))
            parts.append(f"- **{lp.get('layer', '?')}**: {files}")

    layers_missing = data.get("layers_missing", [])
    if layers_missing:
        parts.append("")
        parts.append(_section("Missing Layers"))
        parts.append(_bullet_list(layers_missing))

    suggestions = data.get("suggestions", [])
    if suggestions:
        parts.append("")
        parts.append(_section("Suggestions"))
        for s in suggestions:
            priority = s.get("priority", "medium")
            parts.append(f"- [{priority}] {s.get('suggestion', '')}")

    return "\n".join(parts)


def _format_patterns_analysis(data: dict) -> str:
    rows = data.get("patterns") or []
    parts = [f"## Pattern Analysis: `{data.get('protocol', '?')}`"]

    summary = data.get("summary") or {}
    if summary:
        counts = [[_cell(kind), count] for kind, count in summary.items()]
        parts.append("")
        parts.append(_table(["Kind", "Count"], counts))

    # A reply the 2 MB cap cut counts every detected row in totalCount.
    total = data.get("totalCount", len(rows))
    if not total:
        # Not "none detected": pattern= may have filtered out rows summary counts.
        parts.append("")
        parts.append("No pattern rows in this reply.")
        return "\n".join(parts)

    shown = rows[:_PATTERN_ROWS_SHOWN]
    table_rows = [
        [
            _cell(row.get("kind", "?")),
            _code_cell(row.get("name")),
            _code_cell(row.get("file")),
            row.get("line", 0),
        ]
        for row in shown
    ]
    parts.append("")
    parts.append(_table(["Kind", "Name", "File", "Line"], table_rows))
    if total > len(shown):
        # A blank line ends the table; GFM reads an unseparated line as a row.
        parts.append("")
        parts.append(
            f"*(showing {len(shown)} of {total} rows; "
            "`pattern=<kind>` keeps one kind)*"
        )

    return "\n".join(parts)


def _format_patterns_validation(data: dict) -> str:
    issues = data.get("issues") or []
    parts = [f"## Pattern Validation: `{data.get('protocol', '?')}`"]

    # Any other severity follows the known ones, as first seen, so the parts always
    # sum to the total.
    severities = Counter(issue.get("severity", "?") for issue in issues)
    known = [s for s in _SEVERITIES if s in severities]
    others = [s for s in severities if s not in _SEVERITIES]
    by_severity = ", ".join(f"{severities[s]} {s}" for s in known + others)
    total = data.get("issue_count", len(issues))
    parts.append(_kv("Issues", f"{total} ({by_severity})" if by_severity else total))

    if not issues:
        parts.append("")
        parts.append("No issues found.")
        return "\n".join(parts)

    shown = issues[:_PATTERN_ROWS_SHOWN]
    table_rows = [
        [
            _cell(issue.get("severity", "?")),
            _cell(issue.get("pattern", "?")),
            _cell(issue.get("message", "")),
            _code_cell(issue.get("file")),
            issue.get("line", 0),
            _code_cell(issue.get("related")),
        ]
        for issue in shown
    ]
    headers = ["Severity", "Pattern", "Message", "File", "Line", "Related"]
    parts.append("")
    parts.append(_table(headers, table_rows))
    if total > len(shown):
        parts.append("")
        parts.append(f"*(showing {len(shown)} of {total} issues)*")

    return "\n".join(parts)


def _format_patterns_comparison(data: dict) -> str:
    protocol_a = data.get("protocol_a", "?")
    protocol_b = data.get("protocol_b", "?")
    parts = [f"## Pattern Comparison: `{protocol_a}` vs `{protocol_b}`"]

    # present_in_a and present_in_b follow from the counts, so they are not shown.
    rows = [
        [
            _cell(kind),
            counts.get("count_a", 0),
            counts.get("count_b", 0),
            counts.get("delta", 0),
        ]
        for kind, counts in (data.get("patterns") or {}).items()
    ]
    parts.append("")
    parts.append(_table(["Kind", _cell(protocol_a), _cell(protocol_b), "Delta"], rows))

    return "\n".join(parts)


def _format_patterns_scaffold(data: dict) -> str:
    parts = ["## Pattern Scaffold"]
    parts.append(_kv("Protocol", data.get("protocol", "?")))
    parts.append(_kv("Pattern", data.get("pattern", "?")))
    layer = data.get("layer")
    parts.append(_kv("Layer", "—" if layer is None else layer))
    dependencies = ", ".join(f"`{d}`" for d in data.get("dependencies") or [])
    parts.append(_kv("Dependencies", dependencies or "none"))

    for generated in data.get("files") or []:
        content = generated.get("content") or ""
        parts.append("")
        parts.append(_section(f"`{generated.get('target', '?')}`"))
        parts.append(_kv("Template", f"`{generated.get('template', '?')}`"))
        unfilled = generated.get("unfilled_placeholders") or []
        if not unfilled:
            parts.append(_kv("Unfilled placeholders", "none"))
        else:
            parts.append("**Unfilled placeholders**:")
            for placeholder in unfilled:
                line = f"- `{placeholder.get('name', '?')}`"
                description = placeholder.get("description")
                parts.append(f"{line}: {description}" if description else line)
        parts.append(_code_block(content.rstrip("\n"), "ivy"))

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Quality formatters
# ---------------------------------------------------------------------------


def _format_ivy_quality(data: dict) -> str:
    """Dispatcher by mode (detected from response shape)."""
    if "checks" in data:
        return _format_quality_gate(data)
    return _format_quality_suggestions(data)


# The suggestion types ivy_quality returns, whose counts come first, in this order.
_SUGGESTION_TYPES = ("uncovered_action", "unguarded_state", "pattern_hint")


def _format_quality_suggestions(data: dict) -> str:
    suggestions = data.get("suggestions") or []
    parts = [f"## Quality Suggestions ({len(suggestions)})"]
    if not suggestions:
        # Not "nothing to suggest": an empty list also answers a graph not built.
        parts.append("")
        parts.append("No suggestions in this reply.")
        return "\n".join(parts)

    # Any other type follows the known ones, as first seen, so the parts always
    # sum to the count in the heading.
    types = Counter(s.get("type", "?") for s in suggestions)
    known = [t for t in _SUGGESTION_TYPES if t in types]
    others = [t for t in types if t not in _SUGGESTION_TYPES]
    parts.append(_kv("Types", ", ".join(f"{types[t]} {t}" for t in known + others)))

    # A suggestion about an action or a state variable is a row; a pattern hint,
    # about the whole file, is a line of its own after the table.
    rows = [s for s in suggestions if s.get("type") != "pattern_hint"]
    if rows:
        shown = rows[:_PATTERN_ROWS_SHOWN]
        table_rows = [
            [
                _cell(s.get("type", "?")),
                _code_cell(s.get("name")),
                _code_cell(s.get("file")),
                s.get("line", 0),
                _cell(s.get("priority", "?")),
                _cell(s.get("reason", "")),
            ]
            for s in shown
        ]
        headers = ["Type", "Name", "File", "Line", "Priority", "Reason"]
        parts.append("")
        parts.append(_table(headers, table_rows))
        if len(rows) > len(shown):
            # A blank line ends the table; GFM reads an unseparated line as a row.
            parts.append("")
            parts.append(f"*(showing {len(shown)} of {len(rows)} rows)*")

    hints = [s for s in suggestions if s.get("type") == "pattern_hint"]
    if hints:
        parts.append("")
        parts.extend(f"- {s.get('message', '')}" for s in hints)

    if data.get("truncated"):
        parts.append("")
        parts.append(f"*(showing {len(suggestions)} of {data.get('total', '?')})*")

    return "\n".join(parts)


def _format_quality_gate(data: dict) -> str:
    protocol = data.get("protocol", "?")
    gate_level = data.get("gate_level", "?")
    passed = data.get("passed", False)
    status = "PASSED" if passed else "FAILED"
    checks = data.get("checks", [])
    parts = [f"## Quality Gate: {status} ({gate_level})"]
    parts.append(_kv("Protocol", f"`{protocol}`"))
    parts.append(
        f"{data.get('checks_passed', 0)}/{data.get('checks_total', 0)} checks passed"
    )

    if checks:
        parts.append("")
        for c in checks:
            icon = "+" if c.get("passed") else "X"
            level = c.get("level", "")
            detail = c.get("detail", "")
            parts.append(f"- [{icon}] **{c.get('check', '?')}** ({level}): {detail}")

            unresolved = c.get("unresolved", [])
            for u in unresolved[:5]:
                parts.append(f"  - `{u.get('file', '')}` -> `{u.get('include', '')}`")
            if len(unresolved) > 5:
                parts.append(f"  - ... and {len(unresolved) - 5} more")

    skipped = data.get("skipped_files", [])
    if skipped:
        parts.append("")
        parts.append(f"*{len(skipped)} files skipped (unreadable)*")

    return "\n".join(parts)
