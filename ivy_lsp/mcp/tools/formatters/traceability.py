"""Formatters for traceability-related MCP tools.

Covers: ivy_coverage (stats/matrix/gaps/diff), ivy_rfc's model information,
ivy_extract_requirements, ivy_manifest (info/validate/staleness/refresh).
"""

from __future__ import annotations

from ivy_lsp.mcp.tools.formatters.primitives import (
    _badge,
    _bullet_list,
    _code_block,
    _code_cell,
    _headed,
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
    sites_cell,
)

# How much of a requirement's text a row shows; the whole result holds the rest.
_GAPS_TEXT_CHARS = 80
_EXTRACT_TEXT_CHARS = 120


def _coverage_headed(heading: str, data: dict) -> list[str]:
    """A coverage body's heading and warnings, and one more for its tag warnings.

    Their table can be long, so it stays last, where a cut can take it.
    """
    tags = len(data.get("tag_warnings") or [])
    if not tags:
        return _headed(heading, data)
    said = "1 RFC tag has a warning" if tags == 1 else f"{tags} RFC tags have a warning"
    said += ", in the table Tag Warnings, the last of this reply (`tag_warnings`)."
    return _headed(heading, {"warnings": [*data.get("warnings", []), said]})


def _tag_warnings_lines(data: dict) -> list[str]:
    """The tag warnings as one table: each tag once, its count and its first sites."""
    entries = data.get("tag_warnings") or []
    if not entries:
        return []
    rows = [
        [
            _code_cell(entry.get("tag")),
            entry.get("kind", "?"),
            entry.get("count", 0),
            sites_cell(entry.get("sites") or []),
            entry.get("text", ""),
        ]
        for entry in entries
    ]
    return [
        "",
        _section("Tag Warnings"),
        _table(["Tag", "Kind", "Count", "Sites", "Warning"], rows),
    ]


# ---------------------------------------------------------------------------
# ivy_coverage
# ---------------------------------------------------------------------------


def _format_ivy_coverage(data: dict) -> str:
    """Dispatcher: detects mode from response shape."""
    # diff mode; a diff that compared nothing carries no delta
    if "delta_direction" in data or "current_scope_reading" in data:
        return _format_coverage_diff(data)
    # matrix mode
    if "matrix" in data:
        return _format_coverage_matrix(data)
    # gaps mode
    if "unguardedStateVars" in data or "uncoveredRfcRequirements" in data:
        return _format_coverage_gaps(data)
    # stats mode (default)
    return _format_coverage_stats(data)


def _in_the_window(data: dict) -> bool:
    """Whether some of the scope's files are not analysed yet.

    The counts then read the analysed files only.

    The reply's advice warning says how many and why, so no row repeats the
    count.
    """
    analysed = data.get("analysed")
    if not isinstance(analysed, dict):
        return False
    files, of = analysed.get("files"), analysed.get("of")
    return isinstance(files, int) and isinstance(of, int) and files < of


def _format_coverage_stats(data: dict) -> str:
    total = data.get("total", 0)
    covered = data.get("covered", 0)
    pct = data.get("coverage_percent", 0)
    parts = _coverage_headed("## RFC Coverage Statistics", data)
    parts.append(_pct_bar(pct))
    parts.append(f"{covered}/{total} requirements covered")
    if "confirmed" in data:
        said = ("confirmed", "disputed", "unconfirmed")
        counts = ", ".join(f"{data.get(key, 0)} {key}" for key in said)
        parts.append(f"Of these, by their read-backs: {counts}")
    parts += ended_early_lines(data)

    by_level = data.get("by_level", {})
    if by_level:
        parts.append("")
        rows = []
        for level, info in sorted(by_level.items()):
            rows.append(
                [
                    _badge(level),
                    str(info.get("covered", 0)),
                    str(info.get("total", 0)),
                    f"{info.get('coverage_percent', 0):.1f}%",
                ]
            )
        parts.append(_table(["Level", "Covered", "Total", "%"], rows))

    by_layer = data.get("by_layer", {})
    if by_layer:
        parts.append("")
        parts.append(_section("By Layer"))
        rows = []
        for layer, info in sorted(by_layer.items()):
            rows.append(
                [
                    layer,
                    str(info.get("covered", 0)),
                    str(info.get("total", 0)),
                    f"{info.get('coverage_percent', 0):.1f}%",
                ]
            )
        parts.append(_table(["Layer", "Covered", "Total", "%"], rows))

    # compact=False keeps the internal _covered_ids beside every uncovered id:
    # the list is shown whole, and G3's critics read it under this heading.
    uncovered = data.get("uncovered_ids", [])
    if uncovered and "_covered_ids" in data:
        parts.append("")
        parts.append(_section(f"Uncovered (all {len(uncovered)})"))
        parts.extend(f"- `{rid}`" for rid in uncovered)
    elif uncovered:
        total = data.get("uncovered_ids_total", len(uncovered))
        parts.append("")
        parts.append(_section(f"Uncovered ({total})"))
        parts.extend(_listed([f"- `{rid}`" for rid in uncovered], total))

    manifests = data.get("manifests", [])
    if manifests:
        parts.append("")
        parts.append(_section("Manifests"))
        parts.append(_bullet_list(manifests))

    parts += _tag_warnings_lines(data)
    return "\n".join(parts)


def _format_coverage_matrix(data: dict) -> str:
    total_reqs = data.get("total_requirements", 0)
    covered = data.get("covered", 0)
    uncovered = data.get("uncovered", 0)
    parts = _coverage_headed("## Traceability Matrix", data)
    parts.append(f"{covered}/{total_reqs} covered, {uncovered} uncovered")
    parts += ended_early_lines(data)

    matrix = data.get("matrix", [])
    if matrix:
        parts.append("")
        rows = []
        for m in matrix:
            cov = "Yes" if m.get("covered") else "No"
            assertions = m.get("assertions", [])
            loc = ""
            if assertions:
                first = assertions[0]
                loc = f"`{first.get('file', '')}:{first.get('line', '')}`"
                # The row's sites may be cut; its total counts them all.
                total = m.get("assertions_total", len(assertions))
                if total > 1:
                    loc += f" (+{total - 1})"
            rows.append(
                [
                    f"`{m.get('id', '')}`",
                    _badge(m.get("level", "")),
                    cov,
                    loc,
                ]
            )
        parts.append(_table(["Requirement", "Level", "Covered", "Location"], rows))

        if data.get("matrix_truncated"):
            # Apart from the table: a line straight after it reads as a row.
            parts.append("")
            parts.append(
                f"*(showing {len(matrix)} of {data.get('matrix_total', '?')} rows)*"
            )

    # A scoped matrix's other requirements: no assertion site in its scope.
    unasserted = data.get("unasserted_ids", [])
    if unasserted:
        total = data.get("unasserted_total", len(unasserted))
        parts.append("")
        parts.append(_section(f"No assertion in this scope ({total})"))
        parts.extend(_listed([f"- `{rid}`" for rid in unasserted], total))

    parts += _tag_warnings_lines(data)
    return "\n".join(parts)


def _gaps_table(
    data: dict, key: str, total_key: str, title: str, headers: list[str], row
) -> list[str]:
    """One of gaps' lists as a table, its first rows shown and the rest counted.

    The summary rows count each list, so the heading does not count it again;
    a list its handler cut carries its total, and the line under the table
    counts against it.
    """
    items = data.get(key, [])
    if not items:
        return []
    total = data.get(total_key, len(items))
    shown = capped(items, 30)
    return [
        "",
        _section(title),
        _table(headers, [row(item) for item in shown]),
        *_rows_more(len(shown), total),
    ]


def _format_coverage_gaps(data: dict) -> str:
    parts = _headed("## Coverage Gaps", data)

    summary = data.get("summary", {})
    if summary:
        parts.append(_kv("Total RFC reqs", summary.get("totalRfcReqs", "?")))
        parts.append(_kv("Uncovered RFC", summary.get("uncoveredRfcCount", "?")))
        parts.append(_kv("Unguarded state vars", summary.get("unguardedCount", "?")))
        if summary.get("unguardedExpansionCount"):
            parts.append(
                _kv(
                    "Of these, instance expansions (listed last)",
                    summary["unguardedExpansionCount"],
                )
            )
        # Left out when orphans were not judged; the warnings say why.
        if "orphanReqCount" in summary:
            parts.append(_kv("Orphan requirements", summary["orphanReqCount"]))
    parts += ended_early_lines(data)

    parts += _gaps_table(
        data,
        "unguardedStateVars",
        "unguarded_vars_total",
        "Unguarded State Variables",
        ["Name", "File"],
        lambda v: [
            (
                f"{_code_cell(v['qualifiedName'])} (instance expansion)"
                if v.get("expansion")
                else _code_cell(v.get("name", v.get("var", "?")))
            ),
            _code_cell(v.get("file")),
        ],
    )
    parts += _gaps_table(
        data,
        "uncoveredRfcRequirements",
        "uncovered_requirements_total",
        "Uncovered RFC Requirements",
        ["Id", "Level", "RFC", "Section", "Text"],
        lambda r: [
            _code_cell(r.get("id", "?")),
            _badge(r.get("level", "")),
            r.get("rfc") or "—",
            r.get("section") or "—",
            clipped(r.get("text", ""), _GAPS_TEXT_CHARS),
        ],
    )
    parts += _gaps_table(
        data,
        "orphanRequirements",
        "orphan_requirements_total",
        "Orphan Requirements",
        ["Id", "Kind", "Location", "Reason"],
        lambda o: [
            _code_cell(o.get("id", "?")),
            o.get("kind", "?"),
            _location(o.get("file"), o.get("line")),
            o.get("reason", ""),
        ],
    )

    return "\n".join(parts)


def _format_coverage_diff(data: dict) -> str:
    if _in_the_window(data):
        # Nothing was compared: a Baseline or Delta row would read 0.0%.
        parts = ["## Coverage Diff: not compared"]
        parts.append(data.get("summary", ""))
        parts.append("")
        parts.append(_kv("Current", f"{data.get('current_coverage_percent', 0):.1f}%"))
        parts += ended_early_lines(data)
        # No part above them can be long.
        parts += _warning_lines(data)
        return "\n".join(parts)

    direction = data.get("delta_direction", "unchanged")
    delta = data.get("delta_percent", 0)
    parts = _headed(f"## Coverage Diff: {direction}", data)
    parts.append(data.get("summary", ""))
    parts.append("")
    parts.append(_kv("Baseline", f"{data.get('baseline_coverage_percent', 0):.1f}%"))
    parts.append(_kv("Current", f"{data.get('current_coverage_percent', 0):.1f}%"))
    parts.append(_kv("Delta", f"{'+' if delta > 0 else ''}{delta:.1f}%"))
    parts += ended_early_lines(data)

    for key, title in (("recovered", "Recovered"), ("new_gaps", "New Gaps")):
        items = data.get(key, [])
        if items:
            total = data.get(f"{key}_total", len(items))
            parts.append("")
            parts.append(_section(f"{title} ({total})"))
            parts.extend(_listed([f"- `{item}`" for item in items], total))

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# ivy_rfc's model information
# ---------------------------------------------------------------------------

#: The compact table's columns: one row per requirement the section lists.
_MODEL_INFORMATION_COLUMNS = [
    "id",
    "level",
    "layer",
    "covered",
    "link",
    "assertions",
    "tests",
    "read-back",
]

#: What only the whole result holds, said after the table of a block that lists
#: anything; the reply header's Preserved line names that result's file, or,
#: when nothing was kept there, the reply's closing line names its Session-folder copy.
MODEL_INFORMATION_LEFT_OUT = (
    "Each requirement's text, testable, note and witness, each line's site, kind, "
    "declaration and code, the test lists and the unlisted lines are not shown "
    "here: the Preserved line above names the file that holds them, or else the "
    "reply's closing line does."
)


def _flag(value: object) -> str:
    """A flag's cell: yes, no, or — when the engine cannot tell (null)."""
    if value is None:
        return "—"
    return "yes" if value else "no"


def _count(value: object) -> str:
    """A count's cell, or — when the engine cannot tell (null)."""
    return "—" if value is None else str(value)


#: Where a delegated block was read, by its ``route``.
_READ_ON = {
    "own": "read on this session's Language Server",
    "slot": "read on the workspace slot's host",
}


def _read_where(block: dict) -> str:
    """Where a block was read: the server its route reached, or this process and why."""
    route = block.get("route")
    if route == "local":
        return f"read in the MCP process: {block.get('reason')}"
    return _READ_ON.get(str(route), "read on a Language Server")


def _reading_line(block: dict) -> str:
    """What the block read, how fresh it is and where it was read, in one sentence."""
    reading = block.get("scope_reading") or {}
    analysed = block.get("analysed") or {}
    path = reading.get("path")
    graph = block.get("graph")
    skipped = block.get("skipped_protocols") or []
    if skipped:
        graph = f"{graph} (skipped: {', '.join(skipped)})"
    return (
        f"Read as {reading.get('read_as')}{f' `{path}`' if path else ''} "
        f"({reading.get('files')} files, {analysed.get('files')} of "
        f"{analysed.get('of')} analysed); graph {graph}; index "
        f"{block.get('index_freshness')}; model {block.get('model_state')}; "
        f"{_read_where(block)}."
    )


def _format_model_information(block: dict) -> str:
    """A section's model information as a client reads it, inside the body cut.

    A reading line, the line of a deep index that ended early, if one did
    (:func:`ended_early_lines`), then one table row per requirement the section
    lists (id, level, layer, covered, link state, ``assertions_total``,
    ``tests_total``, read-back), the unlisted count, and, when the block lists
    anything, :data:`MODEL_INFORMATION_LEFT_OUT`. Each requirement's manifest
    facts, each line's facts and every list are left to the whole result.

    Args:
        block: The reply's ``model_information``.

    Returns:
        The markdown, opening with its section heading.
    """
    records = block.get("requirements") or []
    unlisted_total = block.get("unlisted_total") or 0
    lines = [_section("Model information"), "", _reading_line(block)]
    lines += [*ended_early_lines(block), ""]
    if records:
        rows = [
            [
                record["id"],
                record["level"],
                record["layer"],
                _flag(record["covered"]),
                record["link_state"] or "—",
                _count(record["assertions_total"]),
                _count(record["tests_total"]),
                _flag(record["readback"]),
            ]
            for record in records
        ]
        lines.append(_table(_MODEL_INFORMATION_COLUMNS, rows))
    else:
        lines.append("No requirement of the manifests lists this section.")
    lines += ["", f"Unlisted lines: {unlisted_total}"]
    if records or unlisted_total:
        lines += ["", MODEL_INFORMATION_LEFT_OUT]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# ivy_extract_requirements
# ---------------------------------------------------------------------------


def _format_ivy_extract_requirements(data: dict) -> str:
    """Dispatcher by output format."""
    if "yaml" in data:
        return _format_extract_manifest(data)
    return _format_extract_structured(data)


def _format_extract_structured(data: dict) -> str:
    reqs = data.get("requirements", [])
    total = data.get("total", len(reqs))
    parts = _headed(f"## Extracted Requirements ({total})", data)

    by_level = data.get("by_level", {})
    if by_level:
        level_parts = [f"{_badge(k)}: {v}" for k, v in sorted(by_level.items())]
        parts.append(" | ".join(level_parts))

    if reqs:
        shown = capped(reqs, 50)
        rows = [
            [
                _code_cell(r.get("id")),
                _badge(r.get("level", "")),
                r.get("section") or "—",
                clipped(r.get("text", ""), _EXTRACT_TEXT_CHARS),
            ]
            for r in shown
        ]
        parts += [
            "",
            _table(["Id", "Level", "Section", "Text"], rows),
            *_rows_more(len(shown), len(reqs)),
        ]

    return "\n".join(parts)


def _format_extract_manifest(data: dict) -> str:
    total = data.get("total_requirements", 0)
    parts = _headed(f"## Generated Manifest ({total} requirements)", data)

    by_level = data.get("by_level", {})
    if by_level:
        level_parts = [f"{_badge(k)}: {v}" for k, v in sorted(by_level.items())]
        parts.append(" | ".join(level_parts))

    suggested = data.get("suggested_path")
    if suggested:
        parts.append(_kv("Suggested path", f"`{suggested}`"))

    yaml_content = data.get("yaml", "")
    if yaml_content:
        parts.append("")
        parts.append(_code_block(yaml_content, "yaml"))

    metadata = data.get("metadata")
    if metadata:
        parts.append("")
        parts.append(_section("Metadata"))
        for k, v in metadata.items():
            parts.append(f"- {_kv(k, v)}")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# ivy_manifest
# ---------------------------------------------------------------------------


def _format_ivy_manifest(data: dict) -> str:
    """Dispatcher by mode (detected from response shape)."""
    from ivy_lsp.mcp.tools.formatters.primitives import _code_block

    if "reports" in data:
        # staleness or refresh -- differentiate by report fields
        reports = data["reports"]
        if reports and "is_stale" in reports[0]:
            return _format_manifest_staleness(data)
        return _format_manifest_staleness(data)  # both use same format
    if "results" in data:
        return _format_manifest_validate(data)
    if "manifests" in data:
        return _format_manifest_info(data)
    # refresh mode
    if "new_requirements_found" in data:
        return _format_manifest_refresh(data)
    # generic fallback -- import here to avoid circular import at module level
    import json

    cleaned = {k: v for k, v in data.items() if not k.startswith("_")}
    return _code_block(json.dumps(cleaned, indent=2), "json")


def _format_manifest_info(data: dict) -> str:
    manifests = data.get("manifests", [])
    parts = [f"## Manifest Info ({data.get('total_manifests', len(manifests))})"]
    parts += _warning_lines(data)

    if manifests:
        rows = []
        for m in manifests:
            rows.append(
                [
                    f"`{m.get('path', '')}`",
                    m.get("protocol", ""),
                    str(m.get("requirements", 0)),
                    "Yes" if m.get("has_metadata") else "No",
                ]
            )
        table = _table(["Path", "Protocol", "Requirements", "Metadata"], rows)
        parts += ["", table] if len(parts) > 1 else [table]

    without = data.get("protocols_without_manifests", [])
    if without:
        parts.append("")
        parts.append(_section("Protocols Without Manifests"))
        parts.append(_bullet_list(without))

    return "\n".join(parts)


def _format_manifest_validate(data: dict) -> str:
    results = data.get("results", [])
    all_valid = data.get("all_valid", False)
    status = "All valid" if all_valid else "Issues found"
    if not results:
        status = "Nothing checked"
    parts = [f"## Manifest Validation: {status}"]
    parts += _warning_lines(data)

    rows = [
        [
            "valid" if r.get("valid", False) else "invalid",
            _code_cell(r.get("path", "?")),
            # Information never decides validity: it is marked apart from a warning.
            "; ".join(
                [*r.get("warnings", []), *(f"(info) {i}" for i in r.get("info", []))]
            )
            or "—",
        ]
        for r in results
    ]
    if rows:
        parts += ["", _table(["Status", "Path", "Notes"], rows)]

    return "\n".join(parts)


def _format_manifest_staleness(data: dict) -> str:
    reports = data.get("reports", [])
    parts = ["## Manifest Staleness"]
    parts += _warning_lines(data)

    rows = []
    for r in reports:
        stale = r.get("is_stale", False)
        notes = [*r.get("reasons", []), *r.get("info", [])]
        if r.get("obsoleted_by"):
            notes.append(f"Obsoleted by: {r['obsoleted_by']}")
        if r.get("updated_by"):
            notes.append(f"Updated by: {', '.join(r['updated_by'])}")
        rows.append(
            [
                r.get("status", "stale" if stale else "fresh"),
                _code_cell(r.get("path", "?")),
                "; ".join(notes) or "—",
            ]
        )
    if rows:
        parts += ["", _table(["Status", "Path", "Notes"], rows)]

    return "\n".join(parts)


def _format_manifest_refresh(data: dict) -> str:
    parts = _headed("## Manifest Refresh", data)
    parts.append(_kv("RFC source", data.get("rfc_source", "?")))
    parts.append(_kv("New requirements found", data.get("new_requirements_found", 0)))
    parts.append(_kv("Current manifest IDs", data.get("current_manifest_ids", 0)))

    by_level = data.get("by_level", {})
    if by_level:
        level_parts = [f"{_badge(k)}: {v}" for k, v in sorted(by_level.items())]
        parts.append(" | ".join(level_parts))

    if data.get("source_hash"):
        parts.append(_kv("Source hash", f"`{data['source_hash']}`"))

    return "\n".join(parts)
