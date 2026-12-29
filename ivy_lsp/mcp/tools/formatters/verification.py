"""Formatters for verification-related MCP tools.

Covers: ivy_verify, ivy_compile, ivy_model_info, ivy_diagnostics,
ivy_verification_dashboard.
"""

from __future__ import annotations

from ivy_lsp.mcp.tools.formatters.primitives import (
    _bullet_list,
    _code_block,
    _headed,
    _kv,
    _location,
    _section,
    _table,
    diag_table,
    ended_early_lines,
)


def _diagnostics_heading(title: str, diags: list[dict]) -> str:
    """A diagnostics section's heading: its distinct rows, and its occurrences.

    The occurrences are named only when there are more of them than rows.

    A row the shaping step collapsed counts its occurrences (``count``); the
    reply header's evidence counts occurrences too, so the heading says both
    when they differ.
    """
    occurrences = sum(int(d.get("count", 1)) for d in diags)
    if occurrences == len(diags):
        return _section(f"{title} ({len(diags)})")
    return _section(f"{title} ({len(diags)} distinct, {occurrences} in all)")


def _runs_table(runs: list[dict]) -> str:
    """A fan-out's runs, one row each: the isolate or action, outcome and detail."""
    unit = "Action" if any("action" in run for run in runs) else "Isolate"
    rows = [
        [
            run.get("action") or run.get("isolate") or "?",
            run.get("status") or "?",
            run.get("detail") or "—",
        ]
        for run in runs
    ]
    return _table([unit, "Outcome", "Detail"], rows)


def _failed_checks_table(check_results: dict) -> str:
    """Each failed check, one row: its isolate, its action context, where, what kind."""
    rows = [
        [
            group.get("isolate", "?"),
            group.get("action_context") or "(top-level)",
            _location(chk.get("file"), chk.get("line")),
            chk.get("type", "?"),
        ]
        for group in check_results.get("failed_checks", [])
        for chk in group.get("checks", [])
    ]
    return _table(["Isolate", "Context", "Location", "Type"], rows)


def _format_ivy_verify(data: dict) -> str:
    # The status is derived once, in ivy_lsp.mcp.outcome, and only rendered
    # here. The old timed_out-vs-aborted asymmetry is now a derivation in
    # compute_verify_outcome: a timeout with nothing evaluated is INCOMPLETE,
    # while an aborted run carrying a counterexample is FAIL, because
    # refuted >= 1 is evidence that checking happened. Do not reintroduce a
    # local predicate here -- two copies of this rule already drifted once, and
    # the markdown path is not the one Claude Code reads.
    status = (data.get("outcome") or {}).get("status")
    # The heading names the tool for a reader with no tool name; the status,
    # duration and isolate are the reply header's.
    parts = _headed(f"## Verification: {status}", data)

    if data.get("cached"):
        parts.append("*(cached result)*")

    full_output = data.get("full_output")
    if full_output:
        parts.append(_kv("Full output", full_output))

    runs = data.get("runs")
    if runs:
        parts += ["", _section("Runs"), _runs_table(runs)]

    diags = data.get("diagnostics", [])
    if diags:
        parts += [
            "",
            _diagnostics_heading("Diagnostics", diags),
            *diag_table(diags, 30),
        ]

    # Present only when no other field states it: the shaping step drops it
    # otherwise.
    err_summary = data.get("error_summary")
    if err_summary:
        parts.append("")
        parts.append(_section("Error Summary"))
        parts.append(err_summary)

    # The reply header's Failed checks line counts them; the table places them.
    check_results = data.get("check_results")
    if check_results and check_results.get("failed", 0) > 0:
        parts += ["", _section("Failed Checks"), _failed_checks_table(check_results)]

    cex_trace = data.get("counterexample_trace")
    if cex_trace:
        parts.append("")
        parts.append(_section("Counterexample"))
        parts.append(_code_block(cex_trace))

    return "\n".join(parts)


def _format_ivy_compile(data: dict) -> str:
    # The outcome's own word, as in ivy_verify's heading.
    status = (data.get("outcome") or {}).get("status")
    # The duration and the target are the reply header's.
    parts = _headed(f"## Compilation: {status}", data)

    diags = data.get("diagnostics", [])
    if diags:
        parts += [
            "",
            _diagnostics_heading("Diagnostics", diags),
            *diag_table(diags, 30),
        ]

    err_summary = data.get("error_summary")
    if err_summary:
        parts.append("")
        parts.append(_section("Error Summary"))
        parts.append(err_summary)

    return "\n".join(parts)


def _format_ivy_model_info(data: dict) -> str:
    # The file is the reply header's.
    parts = _headed("## Model Info", data)
    if data.get("type"):
        parts.append(_kv("Type", data["type"]))
    if data.get("redirect"):
        parts.append(_kv("Redirect", data["redirect"]))
    if data.get("redirected_to"):
        ran_on, asked = data["redirected_to"], data["redirected_from"]
        parts.append(
            _kv(
                "Redirected",
                f"ran on `{ran_on}`, which includes the file asked for, `{asked}`",
            )
        )
    # The redirect was looked up in what the deep index had read by its end.
    parts += ended_early_lines(data)

    content = data.get("content") or data.get("raw_output") or data.get("output")
    if content:
        parts.append("")
        parts.append(_code_block(str(content), "ivy"))

    return "\n".join(parts)


def _format_ivy_diagnostics(data: dict) -> str:
    mode = data.get("mode", "full")
    diags = data.get("diagnostics", [])
    # The file is the reply header's.
    parts = _headed(f"## Diagnostics ({mode} mode)", data)

    # The severity totals, once: the Issues heading does not count them again.
    counts = []
    for sev in ("error", "warning", "info", "hint"):
        c = data.get(f"{sev}_count", 0)
        if c:
            counts.append(f"{c} {sev}{'s' if c != 1 else ''}")
    unchecked = data.get("includes_unchecked")
    if counts:
        parts.append(_kv("Found", ", ".join(counts)))
    elif not diags and unchecked is None:
        parts.append("No issues found.")
    if unchecked is not None:
        # An INCOMPLETE result is not a clean pass: the include check never ran.
        parts.append(
            f"**INCOMPLETE:** include check skipped (no include resolver in "
            f"this process); {unchecked} includes unchecked"
        )
    parts += ended_early_lines(data)

    # By-source breakdown
    by_source = data.get("by_source", {})
    if by_source:
        parts.append("")
        parts.append(_section("By Source"))
        rows = [[src, str(cnt)] for src, cnt in sorted(by_source.items())]
        parts.append(_table(["Source", "Count"], rows))

    if diags:
        # The reply header names the file; a row in it shows its line alone.
        parts += ["", _section("Issues"), *diag_table(diags, 40, data.get("file"))]

    layer_errors = data.get("layer_errors", [])
    if layer_errors:
        parts.append("")
        parts.append(_section("Layer Errors"))
        for le in layer_errors:
            parts.append(f"- **{le.get('layer', '?')}**: {le.get('error', '')}")

    if data.get("partial"):
        parts.append("\n> *Partial results* -- some layers failed")

    return "\n".join(parts)


def _format_ivy_verification_dashboard(data: dict) -> str:
    total = data.get("total_files", 0)
    verified = data.get("verified", 0)
    failed = data.get("failed", 0)
    pending = data.get("pending", 0)
    parts = _headed("## Verification Dashboard", data)
    parts.append(_kv("Total files", total))
    parts.append(_kv("Verified", verified))
    parts.append(_kv("Failed", failed))
    parts.append(_kv("Pending", pending))
    parts.append(
        _kv("Cache", f"{data.get('cache_size', 0)}/{data.get('cache_max', 0)}")
    )

    verified_files = data.get("verified_files", [])
    if verified_files:
        parts.append("")
        parts.append(_section("Verified Files"))
        parts.append(_bullet_list(verified_files))

    failed_files = data.get("failed_files", [])
    if failed_files:
        parts.append("")
        parts.append(_section("Failed Files"))
        parts.append(_bullet_list(failed_files))

    return "\n".join(parts)
