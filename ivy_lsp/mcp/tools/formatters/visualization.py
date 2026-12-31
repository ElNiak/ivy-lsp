"""Formatters for visualization, analysis, pattern, and quality MCP tools.

Covers: ivy_include_graph, ivy_capabilities, ivy_scope, ivy_health_check,
ivy_status progress, ivy_visualize, ivy_model_summary, ivy_patterns,
ivy_quality.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from ivy_lsp.mcp.tools.formatters.primitives import (
    _badge,
    _bullet_list,
    _code_block,
    _code_cell,
    _headed,
    _inline,
    _kv,
    _listed,
    _location,
    _pct_bar,
    _rows_more,
    _section,
    _table,
    _warning_lines,
    capped,
    clipped,
    ended_early_lines,
)

# How much of a guard list or a formula a row shows; the whole result holds the rest.
_GUARD_CHARS = 120
_FORMULA_CHARS = 80
# How much of a progress row's argument summary its cell shows.
_ARGS_CHARS = 60

# ---------------------------------------------------------------------------
# Analysis formatters
# ---------------------------------------------------------------------------


def _format_ivy_include_graph(data: dict) -> str:
    # Single-file mode
    if "file" in data:
        file_ = data["file"]
        parts = _headed(f"## Include Graph: `{file_}`", data)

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

    # Summary mode: the entry points and the most-included modules
    if "entry_points" in data or "most_included" in data:
        return _format_include_summary(data)

    # Full graph mode
    files = data.get("files", {})
    total = data.get("total_files", len(files))
    parts = _headed("## Include Graph (full workspace)", data)
    parts.append(_kv("Total files", total))
    if files:
        parts.append("")
        shown = capped(list(files.items()), 30)
        for fp, info in shown:
            incs = info.get("includes", [])
            parts.append(f"- `{fp}` ({len(incs)} includes)")
        if len(files) > len(shown):
            parts.append(f"- ... and {len(files) - len(shown)} more files")
    return "\n".join(parts)


def _format_include_summary(data: dict) -> str:
    """``ivy_analysis`` includes summary: the entry points and the most-included."""
    parts = _headed("## Include Graph (summary)", data)
    parts.append(_kv("Total files", data.get("total_files", 0)))
    entry_points = data.get("entry_points") or []
    if entry_points:
        total = data.get("entry_point_count", len(entry_points))
        parts += ["", _section(f"Entry Points ({total})")]
        parts += _listed([f"- `{fp}`" for fp in entry_points], total)
    most = data.get("most_included") or []
    if most:
        rows = [
            [_code_cell(m.get("module")), m.get("included_by_count", 0)] for m in most
        ]
        parts += [
            "",
            _section("Most Included"),
            _table(["Module", "Included by"], rows),
        ]
    if data.get("hint"):
        parts += ["", f"*{data['hint']}*"]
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
    parts = _headed("## Ivy Capabilities", data)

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

    stored = data.get("stored_indexes")
    if isinstance(stored, dict):
        parts.append("")
        parts.append(_section("Stored indexes"))
        parts.append(f"- {_kv('Load', stored.get('load', '?'))}")
        for name, info in (stored.get("protocols") or {}).items():
            parts.append(f"- {_kv(name, info.get('status', '?'))}")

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
    parts = _headed(f"## Scope: `{file_}`", data)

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
    parts += ended_early_lines(data)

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
    parts = _headed("## Health Check", data)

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


def _seconds_cell(value: Any) -> str:
    """A progress row's seconds, or ``—`` when there are none."""
    return "—" if value is None else f"{value:.1f} s"


def _args_cell(record: dict) -> str:
    """A progress row's argument summary (``extra.args``), clipped; ``—`` for none.

    A job carries no summary, and neither does a call made with no argument.
    """
    extra = record.get("extra")
    args = extra.get("args") if isinstance(extra, dict) else None
    if not args:
        return "—"
    return clipped(_inline(args), _ARGS_CHARS)


def _notes_cell(record: dict) -> str:
    """A progress row's facts from ``extra``, in one fixed order; ``—`` for none.

    On stdio the table is the whole reply, so a fact a record keeps in
    ``extra`` reaches its reader only here: a recovered call, the delegator a
    host's record runs for, a call that tried a host and ran here, a compile
    cache hit, a superseded build, a build past its deadline, and the seconds a
    run-clock job waited before it ran.
    """
    extra = record.get("extra")
    if not isinstance(extra, dict):
        return "—"
    notes = []
    if extra.get("recovered_from"):
        notes.append(f"recovered from {extra['recovered_from']}")
    if extra.get("caller_call_id"):
        notes.append(f"for {extra['caller_call_id']}")
    if extra.get("delegation") == "not_sent":
        notes.append(f"not sent: {extra.get('delegation_reason')}")
    if extra.get("cache_hit"):
        notes.append("cache hit")
    if extra.get("superseded"):
        notes.append("superseded")
    if extra.get("deadline_passed"):
        notes.append("deadline passed")
    if isinstance(extra.get("queued_s"), (int, float)):
        notes.append(f"queued {extra['queued_s']:.1f} s")
    return "; ".join(notes) or "—"


def _progress_host(host: Any) -> str:
    """The host a progress answer read, in words, or that none is held."""
    if not isinstance(host, dict):
        return "none held"
    rule = host.get("route") or "rule not recorded"
    error = host.get("error")
    state = f"not read: {error}" if error else "read"
    return f"port {host.get('port')} ({rule}), {state}"


def _format_ivy_progress(data: dict) -> str:
    """``ivy_status`` progress: a table row per record, then the host and the warnings.

    The rows are the answer's, in its order (in flight first); the first 30
    are shown (:func:`capped`), and a line under the table names the rest.

    Args:
        data: The progress answer: ``records``, ``host``, ``retention_s`` and
            any ``warnings``.

    Returns:
        The markdown body.
    """
    records = data.get("records") or []
    parts = ["## Progress"]
    if records:
        shown = capped(records, 30)
        rows = [
            [
                record.get("where"),
                _code_cell(record.get("id")),
                record.get("name"),
                _args_cell(record),
                record.get("phase"),
                record.get("detail") or "—",
                _seconds_cell(record.get("elapsed_s")),
                _seconds_cell(record.get("budget_remaining_s")),
                _notes_cell(record),
            ]
            for record in shown
        ]
        parts.append(
            _table(
                [
                    "Where",
                    "Id",
                    "Name",
                    "Args",
                    "Phase",
                    "Detail",
                    "Elapsed",
                    "Budget left",
                    "Notes",
                ],
                rows,
            )
        )
        parts += _rows_more(len(shown), len(records))
    else:
        parts.append("No record is held.")
    parts += ["", _kv("Host", _progress_host(data.get("host")))]
    retention = data.get("retention_s")
    if retention is not None:
        parts.append(_kv("Retention", f"{retention:g} s"))
    # The header's Message row already states a warning the message holds (a
    # host not read): the body repeats none of them, so each fact is said once.
    message = str(data.get("message") or "")
    said_once = [w for w in data.get("warnings") or [] if not (w and w in message)]
    parts += _warning_lines({"warnings": said_once})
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
    names = capped(values, limit)
    shown = ", ".join(f"`{v}`" for v in names)
    if len(values) > len(names):
        shown += f", ... and {len(values) - len(names)} more"
    return shown


def _format_viz_dependencies(data: dict) -> str:
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])
    parts = _headed("## Action Dependencies", data)
    parts.append(_kv("Nodes", _count_of(len(nodes), data.get("total_nodes"))))
    parts.append(_kv("Edges", _count_of(len(edges), data.get("total_edges"))))

    if nodes:
        parts += ["", _section("Nodes"), *_nodes_table(nodes, 30)]

    if edges:
        labels = _node_labels(nodes)
        shown = capped(edges, 30)
        rows = [
            [
                _code_cell(labels.get(e.get("source"), e.get("source", "?"))),
                _code_cell(labels.get(e.get("target"), e.get("target", "?"))),
                f"`{e['label']}`" if e.get("label") else (e.get("type") or "—"),
            ]
            for e in shown
        ]
        parts += [
            "",
            _section("Edges"),
            _table(["Source", "Target", "Via"], rows),
            *_rows_more(len(shown), len(edges)),
        ]

    return "\n".join(parts)


def _nodes_table(nodes: list, limit: int) -> list[str]:
    """A graph's nodes as a table, the first *limit* shown and the rest counted."""
    shown = capped(nodes, limit)
    rows = [
        [_code_cell(n.get("label") or n.get("id", "?")), n.get("type") or "—"]
        for n in shown
    ]
    return [_table(["Node", "Type"], rows), *_rows_more(len(shown), len(nodes))]


def _format_viz_state_machine(data: dict) -> str:
    nodes = data.get("nodes", [])
    transitions = data.get("transitions", [])
    parts = _headed("## State Machine View", data)
    parts.append(_kv("Nodes", _count_of(len(nodes), data.get("total_nodes"))))
    parts.append(
        _kv(
            "Transitions",
            _count_of(len(transitions), data.get("total_transitions")),
        )
    )

    if nodes:
        parts += ["", _section("Nodes"), *_nodes_table(nodes, 20)]

    if transitions:
        labels = _node_labels(nodes)
        shown = capped(transitions, 20)
        rows = [
            [
                _code_cell(t.get("action", "?")),
                _code_cell(labels.get(t.get("source"), t.get("source", "?"))),
                _code_cell(labels.get(t.get("target"), t.get("target", "?"))),
                clipped("; ".join(t.get("guards") or []), _GUARD_CHARS) or "—",
            ]
            for t in shown
        ]
        parts += [
            "",
            _section("Transitions"),
            _table(["Action", "Source", "Target", "Guards"], rows),
            *_rows_more(len(shown), len(transitions)),
        ]

    return "\n".join(parts)


def _format_viz_layers(data: dict) -> str:
    layers = data.get("layers", [])
    parts = _headed("## Layered Overview", data)
    parts.append(_kv("Layers", _count_of(len(layers), data.get("total_layers"))))

    shown = capped(layers, 20)
    rows = [
        [
            _code_cell(layer.get("file") or layer.get("module") or "?"),
            layer.get("requirements", 0),
            _counted_names(layer.get("actions", [])),
            _counted_names(layer.get("stateVars", [])),
        ]
        for layer in shown
    ]
    if rows:
        parts += ["", _table(["Layer", "Requirements", "Actions", "State vars"], rows)]
    parts += _rows_more(len(shown), data.get("total_layers", len(layers)))

    return "\n".join(parts)


def _counted_names(values: list) -> str:
    """A list's count, then its first names (:func:`_names`), or ``0``."""
    return f"{len(values)}: {_names(values)}" if values else "0"


def _format_model_summary_table(data: dict) -> str:
    rows_data = data.get("rows", [])
    parts = _headed("## Model Summary", data)

    if rows_data:
        rows = []
        for r in rows_data:
            rows.append(
                [
                    f"`{r.get('actionName', '?')}`",
                    str(r.get("totalRequirements", 0)),
                    str(r.get("stateVarsRead", 0)),
                    str(r.get("stateVarsWritten", 0)),
                    # A row with no file carries line 0: it has no location.
                    _location(r.get("file"), r.get("line") or None),
                ]
            )
        headers = ["Action", "Requirements", "State Vars Read", "State Vars Written"]
        parts.append(_table([*headers, "Location"], rows))

        if data.get("total") is not None:
            # A blank line ends the table; GFM reads an unseparated line as a row.
            parts.append("")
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
    parts = _headed("## Action Requirements", data)

    if not actions:
        parts.append("No action requirements found.")
        return "\n".join(parts)

    shown_actions = capped(actions, 30)
    for a in shown_actions:
        monitors = a.get("monitors", {})
        entries = [
            (slot, entry) for slot in _MONITOR_SLOTS for entry in monitors.get(slot, [])
        ]
        parts.append(
            f"\n**`{a.get('actionName', '?')}`** ({len(entries)} requirements)"
        )
        shown_entries = capped(entries, 10)
        rows = [
            [
                slot,
                _badge(entry["kind"]) if entry.get("kind") else "—",
                clipped(entry.get("formulaText", ""), _FORMULA_CHARS),
            ]
            for slot, entry in shown_entries
        ]
        if rows:
            parts.append(_table(["Slot", "Kind", "Formula"], rows))
        parts += _rows_more(len(shown_entries), len(entries))
    if len(actions) > len(shown_actions):
        parts.append(f"\n... and {len(actions) - len(shown_actions)} more actions")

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


def _format_patterns_check(data: dict) -> str:
    protocol = data.get("protocol", "?")
    score = data.get("completeness_score", 0)
    present = data.get("present", 0)
    total = data.get("total_layers", 0)
    parts = _headed(f"## Pattern Check: `{protocol}`", data)
    parts.append(_pct_bar(score))
    parts.append(
        f"{present}/{total} layers present "
        f"({data.get('total_ivy_files', 0)} .ivy files)"
    )
    parts.append(_kv("Manifest", "Yes" if data.get("has_manifest") else "No"))

    layers_present = data.get("layers_present", [])
    if layers_present:
        parts.append("")
        parts.append(_section("Present Layers"))
        for lp in layers_present:
            shown = lp.get("files", [])
            files = ", ".join(f"`{f}`" for f in shown)
            total = lp.get("files_total", len(shown))
            if total > len(shown):
                files += f", ... and {total - len(shown)} more"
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
    parts = _headed(f"## Pattern Analysis: `{data.get('protocol', '?')}`", data)

    summary = data.get("summary") or {}
    if summary:
        counts = [[kind, count] for kind, count in summary.items()]
        parts.append("")
        parts.append(_table(["Kind", "Count"], counts))

    # A reply the 2 MB cap cut counts every detected row in patterns_total.
    total = data.get("patterns_total", len(rows))
    if not total:
        # Not "none detected": pattern= may have filtered out rows summary counts.
        parts.append("")
        parts.append("No pattern rows in this reply.")
        return "\n".join(parts)

    shown = capped(rows, _PATTERN_ROWS_SHOWN)
    table_rows = [
        [
            row.get("kind", "?"),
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
    parts = _headed(f"## Pattern Validation: `{data.get('protocol', '?')}`", data)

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

    shown = capped(issues, _PATTERN_ROWS_SHOWN)
    table_rows = [
        [
            issue.get("severity", "?"),
            issue.get("pattern", "?"),
            issue.get("message", ""),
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
    parts = _headed(f"## Pattern Comparison: `{protocol_a}` vs `{protocol_b}`", data)

    # present_in_a and present_in_b follow from the counts, so they are not shown.
    rows = [
        [
            kind,
            counts.get("count_a", 0),
            counts.get("count_b", 0),
            counts.get("delta", 0),
        ]
        for kind, counts in (data.get("patterns") or {}).items()
    ]
    parts.append("")
    parts.append(_table(["Kind", protocol_a, protocol_b, "Delta"], rows))

    return "\n".join(parts)


def _format_patterns_scaffold(data: dict) -> str:
    parts = _headed("## Pattern Scaffold", data)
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
    parts = _headed(f"## Quality Suggestions ({len(suggestions)})", data)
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
        shown = capped(rows, _PATTERN_ROWS_SHOWN)
        table_rows = [
            [
                s.get("type", "?"),
                _code_cell(s.get("name")),
                _code_cell(s.get("file")),
                s.get("line", 0),
                s.get("priority", "?"),
                s.get("reason", ""),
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
    parts = _headed(f"## Quality Gate: {status} ({gate_level})", data)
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
            shown = capped(unresolved, 5)
            for u in shown:
                parts.append(f"  - `{u.get('file', '')}` -> `{u.get('include', '')}`")
            total = c.get("unresolved_total", len(unresolved))
            if total > len(shown):
                parts.append(f"  - ... and {total - len(shown)} more")

    skipped = data.get("skipped_files", [])
    if skipped:
        parts.append("")
        parts.append(f"*{len(skipped)} files skipped (unreadable)*")

    return "\n".join(parts)
