"""Diagnostic and verification dashboard MCP tools."""

from __future__ import annotations

import asyncio
import os
from typing import Annotated, Any, Literal, get_args

from lsprotocol import types as lsp
from pydantic import Field

from ivy_lsp.core.diagnostics.rich_diagnostic import IvyDiagnostic
from ivy_lsp.core.patterns import ACTION_RE, EXPORT_RE, MONITOR_RE
from ivy_lsp.infra.observability import ToolTraceContext, get_logger
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import (
    file_not_found,
    inject_dispatch_key,
    invalid_argument,
    safe_tool,
)
from ivy_lsp.mcp.tools._helpers import (
    deep_index_ended_early,
    get_model_if_ready,
    graph_still_building,
    mark_includes_unchecked,
    no_workspace_file_cause,
    orphan_basis_for,
    read_req_graph,
    req_graph_state,
    validated_path_or_error,
    workspace_members,
)

logger = get_logger(__name__)

#: Full mode's layers, in the order they run.
LAYERS = ("structural", "lexer", "semantic", "coverage", "pattern")

#: Semantic-model states a retry can wait out, as ``graph_still_building`` reads
#: the requirement graph's: the model is on its way, not failed.
_MODEL_BUILDING_STATES = frozenset({"not_built", "not_started", "queued", "building"})


def _analysis_pending(record: dict) -> bool:
    """Whether a workspace file's missing analysis is one a retry can wait out.

    Only a file the server has simply not reached yet: not one its analysis pass,
    turned off, will never reach, not one outside the active workspace, and not
    one whose analysis failed. The same branches, in the same order, as
    :func:`_not_analysed_error`'s text.
    """
    return not (record.get("pass_off") or record.get("outside") or record.get("failed"))


def layers_outcome(
    relative_path: str,
    diagnostics: list[dict[str, Any]],
    ran: list[str],
    refuted: list[str],
    not_run: list[tuple[str, bool, str]],
    includes_note: str | None,
) -> dict:
    """The outcome of a structural or full run, in the order a partial run is read.

    An error diagnostic reads FAIL ``diagnostic_error``, whatever else did not
    run. Otherwise a run whose include check was skipped reads INCOMPLETE
    ``resolver_unavailable``; a run with a layer that ran reads PASS; and a run
    where no layer ran reads INCOMPLETE ``still_computing`` when each cause is
    something still building, else ERROR ``internal_error``. Each lists the layers
    that did not run as unevaluated; ``resolver_unavailable`` and PASS name them in
    their detail too.

    Args:
        relative_path: The file, as the call named it.
        diagnostics: The diagnostics returned, errors among them.
        ran: The layers that ran, in run order.
        refuted: The layers among them that produced an error diagnostic.
        not_run: ``(layer, building, message)`` for each requested layer that did
            not run, in run order; *building* says a retry can wait it out.
        includes_note: The note of :func:`mark_includes_unchecked` when the
            structural layer ran with no include resolver, else None. That layer
            then counts as evaluated and never as discharged.

    Returns:
        A validated outcome envelope.
    """
    unevaluated = [layer for layer, _building, _message in not_run]
    errors = [d for d in diagnostics if d.get("severity") == "error"]
    unchecked = includes_note is not None and "structural" not in refuted
    ev = _outcome.evidence(
        "checks",
        evaluated=len(ran),
        discharged=len(ran) - len(refuted) - unchecked,
        refuted=len(refuted),
        subjects=[relative_path],
        unevaluated=unevaluated,
    )
    not_run_named = "; not run: " + ", ".join(unevaluated) if unevaluated else ""
    if errors:
        out = _outcome.make(
            "ivy_diagnostics",
            _outcome.FAIL,
            reason="diagnostic_error",
            detail=(
                f"{len(errors)} error diagnostic(s) in {relative_path}: "
                f"{errors[0].get('message', '')}"
            ),
            evidence_=ev,
        )
    elif includes_note is not None:
        out = _outcome.make(
            "ivy_diagnostics",
            _outcome.INCOMPLETE,
            reason="resolver_unavailable",
            detail=includes_note + not_run_named,
            evidence_=ev,
        )
    elif ran:
        out = _outcome.make(
            "ivy_diagnostics",
            _outcome.PASS,
            detail=f"{len(ran)} layer(s) ran with no error diagnostic{not_run_named}",
            evidence_=ev,
        )
    elif not_run and all(building for _layer, building, _message in not_run):
        out = _outcome.make(
            "ivy_diagnostics",
            _outcome.INCOMPLETE,
            reason="still_computing",
            detail=not_run[0][2],
            evidence_=ev,
        )
    else:
        first = next(
            (message for _layer, building, message in not_run if not building),
            "no diagnostic layer ran",
        )
        out = _outcome.make(
            "ivy_diagnostics",
            _outcome.ERROR,
            reason="internal_error",
            detail=first,
            evidence_=ev,
        )
    out["partial"] = _outcome.is_partial(out["reason"])
    _outcome.validate(out)
    return out


def _deep_index_pending(ctx: Any, graph: Any, abs_path: str) -> int:
    """How many files the open deep index has still to re-read that hold *abs_path*.

    A file's coverage hints read the requirement graph, whose rows a test's
    scope gathers, so they can change when the deep index re-reads a test whose
    scope holds the file, or the file itself when it has a test scope.

    Args:
        ctx: Workspace context exposing ``get_deep_index_window()``.
        graph: The requirement graph the hints were read from.
        abs_path: The file asked about.

    Returns:
        The count of the open run's files, among those tests and the file
        itself, whose full parse has not been attempted; 0 when no run is open.
    """
    window = ctx.get_deep_index_window()
    if window is None or not window.open:
        return 0
    get_tests_for_file = getattr(graph, "get_tests_for_file", None)
    holders: set[str] = (
        set(get_tests_for_file(abs_path)) if get_tests_for_file is not None else set()
    )
    get_test_scope = getattr(graph, "get_test_scope", None)
    if get_test_scope is not None and get_test_scope(abs_path) is not None:
        holders.add(abs_path)
    return len((holders & window.files) - window.attempted)


def _no_workspace_file_error(relative_path: str, cause: str) -> str:
    """The semantic layer's error for an ``.ivy`` file that is no workspace file.

    Only for such a file with no rows: no pass analyses it, so a tag check
    would find nothing and pass. A file an open analysed has rows, and keeps
    its check.

    Args:
        relative_path: The file as the call named it.
        cause: Why it is no workspace file (``no_workspace_file_cause``).

    Returns:
        The error text.
    """
    return (
        f"{relative_path} is no workspace file ({cause}), so no analysis pass "
        "covers it and its RFC tags were not checked; a Language Server analyses "
        "it when it is opened"
    )


def _not_analysed_error(relative_path: str, record: dict) -> str:
    """The semantic layer's error for a workspace file the server has not analysed.

    Where no analysis pass will reach the file, it says why and promises only
    what will work; otherwise it promises the analysis that is coming.

    Args:
        relative_path: The file as the call named it.
        record: The tool context's analysis record for that one file.

    Returns:
        The error text.
    """
    if record.get("pass_off"):
        return (
            f"{relative_path} is not analysed, and this server's analysis pass is "
            "turned off (IVY_LSP_BULK_ANALYSIS=0), so its RFC tags were not "
            "checked; the server analyses it when it is opened"
        )
    if record.get("outside"):
        group = record.get("workspace")
        where = f"the active workspace '{group}'" if group else "the active workspace"
        return (
            f"{relative_path} lies outside {where}, which no analysis pass covers, "
            "so its RFC tags were not checked; the server analyses it when it is "
            "opened, or at a start with a workspace that covers it"
        )
    failed = record.get("failed")
    if failed:
        (cause,) = failed.values()
        return (
            f"{relative_path} failed its analysis ({cause}), so its RFC tags were "
            "not checked; the next start fails the same way unless the file changes"
        )
    return (
        f"{relative_path} is not analysed yet, so its RFC tags were not checked; "
        "retry once the server has analysed it (when the file is opened, in its "
        "background analysis, or at its next start)"
    )


_TOOL = "ivy_diagnostics"

#: The severities a diagnostic carries, each with its rank, highest first.
_SEVERITY_RANK = {"error": 4, "warning": 3, "info": 2, "hint": 1}


def _at_least(
    diagnostics: list[dict[str, Any]], min_severity: str | None
) -> list[dict[str, Any]]:
    """The *diagnostics* of *min_severity* or higher, or all when none is given."""
    if not min_severity:
        return diagnostics
    least = _SEVERITY_RANK[min_severity]
    return [
        d
        for d in diagnostics
        if _SEVERITY_RANK.get(d.get("severity", "hint"), 0) >= least
    ]


_DiagnosticsMode = Literal["structural", "full", "collisions", "dashboard"]


def register_diagnostic_tools(mcp, ctx, get_cache_summary_fn) -> None:
    """Register diagnostic and verification dashboard MCP tools.

    Args:
        mcp: The MCP server instance.
        ctx: The workspace context.
        get_cache_summary_fn: Callable returning the verification cache summary dict.
    """

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_diagnostics(
        relative_path: Annotated[
            str,
            Field(
                description="The .ivy file, relative to the workspace root or to "
                'its protocol-testing/. Required by mode="structural" '
                'and mode="full"; the other two take no file.'
            ),
        ] = "",
        mode: Annotated[
            _DiagnosticsMode,
            Field(
                description='"full" (default): every layer on one file. '
                '"structural": the fast lint alone. "collisions": '
                'include names that several files share. "dashboard": '
                "the files ivy_verify passed or failed in the answering "
                "server since it started. That server keeps the last "
                "cache_max results. A run of one action counts for no "
                "file; a run of one isolate, also one of a fan-out, "
                "counts for its whole file, and the oldest result kept "
                "decides: a file can read verified though a later isolate "
                "failed or timed out. pending counts the files with no "
                "verdict. An edit does not void a verdict, and a check "
                "that timed out leaves none."
            ),
        ] = "full",
        layers: Annotated[
            list[str] | None,
            Field(
                description='The layers mode="full" runs (default all): '
                '"structural" (header, braces, includes, declarations), '
                '"lexer" (text the lexer rejects), "semantic" (RFC tags '
                'no requirement manifest lists), "coverage" (hints from '
                "the requirement graph, e.g. an action without a "
                'monitor), "pattern" (a test without _finalize, an '
                'exported action without a monitor). mode="structural" '
                "runs its own layer alone and refuses a list without "
                "it. In every mode an empty list or an unknown name is "
                "refused."
            ),
        ] = None,
        min_severity: Annotated[
            str | None,
            Field(
                description="Leave out findings below this severity, and out of the "
                'counts: "error", "warning", "info" or "hint", highest '
                "first (default: all are kept). Used by "
                'mode="structural" and mode="full"; another value is '
                "refused in every mode."
            ),
        ] = None,
    ) -> dict:
        """Reports errors and warnings in Ivy files without compiling or proving them.

        It also covers include-name collisions and what ivy_verify has checked.

        Use it to catch mistakes after each edit and before a commit, ahead of the \
slower ivy_compile and ivy_verify.

        Modes:
        - structural: fast lint of one file (ms, no subprocess). Choose it after each \
edit → {success, file, mode, diagnostics: [{file, line, severity, code, message, \
source}], diagnostic_count, error_count, warning_count, includes_unchecked?, note?}
        - full: up to 5 layers on one file (see layers). Choose it before a commit → \
{success, file, mode, diagnostics[], diagnostic_count, by_source, error_count, \
warning_count, hint_count, info_count, layer_errors: [{layer, error}], partial, \
deep_index_ended_early?, includes_unchecked?, note?}
        - collisions: include names that several files share. Choose it when an \
include leads to the wrong file → {total_collisions, by_severity: {error, warning, \
info}, collisions: [{basename, paths, layers, severity, classification}], error?}
        - dashboard: files ivy_verify passed or failed in this server since it \
started. Choose it to see what has been checked → {success, total_files, verified, \
failed, pending, cache_size, cache_max, verified_files[], failed_files[]}

        structural and full read FAIL diagnostic_error on an error-severity \
diagnostic, whatever else did not run; lesser ones stay findings on a PASS. full names \
each layer that did not run in the outcome's evidence.unevaluated. collisions reads \
FAIL diagnostic_error on a collision within one layer. With no include resolver the \
include check is skipped: INCOMPLETE resolver_unavailable.

        IMPORTANT: full mode's semantic and coverage layers read the semantic model \
and the requirement graph; structural mode works without them.

        To compile, use ivy_compile; to prove, ivy_verify; for one file's includes, \
ivy_analysis.
        """
        logger.debug(
            "[ivy_diagnostics] workspace=%s, args=%r",
            ctx.root,
            {
                "relative_path": relative_path,
                "mode": mode,
                "layers": layers,
                "min_severity": min_severity,
            },
        )

        _tc = ToolTraceContext(
            "ivy_diagnostics",
            {
                "relative_path": relative_path,
                "mode": mode,
                "layers": layers,
                "min_severity": min_severity,
            },
        )
        if mode not in get_args(_DiagnosticsMode):
            return _tc.finish(
                invalid_argument(
                    _TOOL,
                    f"Unknown mode '{mode}'. "
                    f"Valid modes: {list(get_args(_DiagnosticsMode))}",
                )
            )

        # Both are read before the mode, so a mode that has no use for one still
        # refuses a bad value. A list naming no layer the tool has would run
        # nothing and read as a clean file, so an unknown name, or no name at
        # all, is refused.
        if layers is not None:
            if not layers or any(layer not in LAYERS for layer in layers):
                return _tc.finish(
                    invalid_argument(
                        _TOOL,
                        f"layers must name one or more of {list(LAYERS)}; "
                        f"got {layers!r}",
                    )
                )
        if min_severity and min_severity not in _SEVERITY_RANK:
            return _tc.finish(
                invalid_argument(
                    _TOOL,
                    f"Invalid 'min_severity' {min_severity!r}. "
                    f"Valid: {', '.join(_SEVERITY_RANK)}.",
                )
            )

        if mode == "dashboard":
            result = await _verification_dashboard_impl(ctx, get_cache_summary_fn)
            return _tc.finish(inject_dispatch_key(result, "dashboard"))

        if mode == "collisions":
            from ivy_lsp.mcp.tools.analysis import _handle_collisions_mode

            result = await _handle_collisions_mode(ctx)
            return _tc.finish(inject_dispatch_key(result, "collisions"))

        if mode == "structural" and layers and "structural" not in layers:
            return _tc.finish(
                invalid_argument(
                    _TOOL,
                    f"Invalid 'layers' {layers!r}: mode='structural' runs the "
                    "structural layer alone. Name it, leave 'layers' out, or use "
                    "mode='full'.",
                )
            )

        abs_path, err = validated_path_or_error(ctx, relative_path, _TOOL)
        if err:
            return _tc.finish(err)
        assert abs_path is not None
        if not os.path.isfile(abs_path):
            return _tc.finish(file_not_found(_TOOL, f"File not found: {relative_path}"))

        with open(abs_path, encoding="utf-8", errors="replace") as f:
            source = f.read()

        # The one include chain: the resolver's own ``resolve``, or None when
        # this process has no resolver. Read once per call, not per mode.
        resolve_cb = ctx.make_resolve_callback()

        if mode == "structural":
            diagnostics = _at_least(
                ctx.check_structural_issues(source, abs_path, resolve_cb), min_severity
            )
            _struct_result: dict[str, Any] = {
                "success": True,
                "file": relative_path,
                "mode": "structural",
                "diagnostics": diagnostics,
                "diagnostic_count": len(diagnostics),
                "error_count": sum(1 for d in diagnostics if d["severity"] == "error"),
                "warning_count": sum(
                    1 for d in diagnostics if d["severity"] == "warning"
                ),
            }
            if resolve_cb is None:
                mark_includes_unchecked(_struct_result, source, "ivy_diagnostics")
            _struct_result["outcome"] = layers_outcome(
                relative_path,
                diagnostics,
                ran=["structural"],
                refuted=["structural"] if _struct_result["error_count"] else [],
                not_run=[
                    (layer, False, "structural mode does not run it")
                    for layer in LAYERS[1:]
                    if layer in (layers or ())
                ],
                includes_note=_struct_result.get("note"),
            )
            return _tc.finish(_struct_result)

        # Full mode: all 5 diagnostic layers
        all_diags: list[dict[str, Any]] = []
        layer_errors: list[dict[str, str]] = []
        # What each requested layer did. A layer that could not run says why
        # where it gives up, and whether a retry can wait it out; the reply's
        # outcome is read from this, never from the text of its layer error.
        not_run: list[tuple[str, bool, str]] = []
        errors_by_layer: dict[str, int] = {}

        def _did_not_run(layer: str, message: str, building: bool) -> None:
            layer_errors.append({"layer": layer, "error": message})
            if all(layer != seen for seen, _b, _m in not_run):
                not_run.append((layer, building, message))

        def _count_errors(layer: str, start: int) -> None:
            errors_by_layer[layer] = sum(
                1 for d in all_diags[start:] if d.get("severity") == "error"
            )

        # 1. Structural checks
        structural_ran = layers is None or "structural" in layers
        if structural_ran:
            _start = len(all_diags)
            all_diags.extend(ctx.check_structural_issues(source, abs_path, resolve_cb))
            _count_errors("structural", _start)

        # 2. Lexer errors via fallback scanner (no Z3 needed)
        if layers is None or "lexer" in layers:
            _start = len(all_diags)
            try:
                from ivy_lsp.core.parsing.fallback_scanner import fallback_scan

                loop = asyncio.get_running_loop()
                _symbols, error_info = await loop.run_in_executor(
                    ctx.tool_executor,
                    lambda: fallback_scan(source, abs_path),
                )
                if error_info is not None:
                    all_diags.append(
                        IvyDiagnostic(
                            code="ivy.syntax.lexerError",
                            message=(
                                f"Lexer error: {error_info.get('message', 'unknown')}"
                            ),
                            line=max(0, error_info.get("line", 1) - 1),
                            severity=lsp.DiagnosticSeverity.Error,
                            source="ivy-lsp",
                        ).to_mcp_dict()
                    )
            except Exception as exc:
                logger.warning("Fallback scan failed for %s: %s", relative_path, exc)
                _did_not_run("lexer", str(exc), building=False)
            _count_errors("lexer", _start)

        # 3. Semantic diagnostics (orphaned RFC tags)
        if layers is None or "semantic" in layers:
            _start = len(all_diags)
            try:
                # Check model status — avoid blocking on first-time build
                _model_status = ctx.get_model_status()
                if _model_status.get("state") == "ready":
                    model = await ctx.get_model()  # instant — already built
                elif hasattr(ctx, "get_model_or_none") and callable(
                    ctx.get_model_or_none
                ):
                    _result = ctx.get_model_or_none(timeout=5.0)
                    if asyncio.iscoroutine(_result):
                        model = await _result
                    else:
                        model = _result
                else:
                    model = None
                if model is None and _model_status.get("state") != "ready":
                    _did_not_run(
                        "semantic",
                        f"Model {_model_status.get('state', 'unavailable')} "
                        "(building in background; retry in 30s for full results)",
                        building=_model_status.get("state") in _MODEL_BUILDING_STATES,
                    )
                # A Language Server fills its model one analysed file at a
                # time; a workspace file it has not analysed has no rows yet,
                # so a tag scan over them would say nothing true. No pass
                # analyses a file outside the workspace. The record is read
                # first: the stdio MCP process's names nothing unanalysed, so
                # it never walks the workspace.
                record = (
                    ctx.read_analysis_record([abs_path], 1)
                    if model is not None
                    else None
                )
                if (
                    record is not None
                    and record["unanalysed"]
                    and workspace_members(ctx, [abs_path])
                ):
                    _did_not_run(
                        "semantic",
                        _not_analysed_error(relative_path, record),
                        building=_analysis_pending(record),
                    )
                elif (
                    model is not None
                    and abs_path.endswith(".ivy")
                    and not model.get_nodes_in_file(abs_path)
                    and not workspace_members(ctx, [abs_path])
                ):
                    _did_not_run(
                        "semantic",
                        _no_workspace_file_error(
                            relative_path, no_workspace_file_cause(ctx, abs_path)
                        ),
                        building=False,
                    )
                elif model is not None:
                    from ivy_lsp.core.semantic.nodes import (
                        RfcAnnotation,
                        RfcRequirement,
                    )
                    from ivy_lsp.core.semantic.rfc_annotations import is_tag_covered

                    rfc_reqs = model.get_nodes_by_type(  # type: ignore[union-attr]
                        RfcRequirement
                    )
                    annotations = [
                        n
                        for n in model.get_nodes_by_type(  # type: ignore[union-attr]
                            RfcAnnotation
                        )
                        if n.file == abs_path
                    ]
                    if rfc_reqs:
                        req_ids = {r.id for r in rfc_reqs}
                        for ann in annotations:
                            for tag in ann.tags:
                                if not is_tag_covered(tag, req_ids):
                                    all_diags.append(
                                        IvyDiagnostic(
                                            code="ivy.rfc.orphanedTag",
                                            message=(
                                                f"Orphaned RFC tag: [{tag}] does not "
                                                "match any loaded requirement manifest"
                                            ),
                                            line=ann.line,
                                            severity=lsp.DiagnosticSeverity.Warning,
                                            source="ivy-lsp-semantic",
                                        ).to_mcp_dict()
                                    )
            except Exception as exc:
                logger.warning(
                    "Semantic diagnostics failed for %s: %s", relative_path, exc
                )
                _did_not_run("semantic", str(exc), building=False)
            _count_errors("semantic", _start)

        # 4. Coverage hints
        coverage_ended_early: dict[str, int] | None = None
        if layers is None or "coverage" in layers:
            _start = len(all_diags)
            try:
                # Read on both sides of the graph: a Re-index can start in between.
                ended_before = deep_index_ended_early(ctx)
                graph, graph_status = await read_req_graph(ctx)
                if graph is None:
                    # Named as the semantic layer names a model not ready, so the
                    # reply reads partial rather than as a file with no hints.
                    advice = (
                        " Retry shortly." if graph_still_building(graph_status) else ""
                    )
                    _did_not_run(
                        "coverage",
                        f"Requirement graph {req_graph_state(graph_status)}; "
                        f"coverage hints were not computed.{advice}",
                        building=graph_still_building(graph_status),
                    )
                else:
                    from ivy_lsp.core.coverage_hints import compute_coverage_hints

                    # Orphans are judged against the model, waited for at most
                    # the bound a model read takes; none there judges none.
                    basis = orphan_basis_for(ctx, await get_model_if_ready(ctx))
                    for hint in compute_coverage_hints(graph, abs_path, basis=basis):
                        all_diags.append(hint.to_mcp_dict())
                    # The hints are kept while the deep index runs; they can
                    # still change once it re-reads the tests holding the file.
                    pending = _deep_index_pending(ctx, graph, abs_path)
                    if pending:
                        layer_errors.append(
                            {
                                "layer": "coverage",
                                "error": (
                                    f"The deep index has not re-read {pending} of "
                                    "the test entry points and verification "
                                    "harnesses whose test scope holds this file "
                                    "yet; its coverage hints can change once it "
                                    "has."
                                ),
                            }
                        )
                    coverage_ended_early = ended_before or deep_index_ended_early(ctx)
            except Exception as exc:
                logger.warning("Coverage hints failed for %s: %s", relative_path, exc)
                _did_not_run("coverage", str(exc), building=False)
            _count_errors("coverage", _start)

        # 5. Pattern diagnostics (regex-based).
        # Note: the "pattern" layer name is the delivery channel — a filter
        # the caller uses to opt in or out. The diagnostics emitted here
        # carry the registry's source on the wire (e.g. "ivy-semantic" for
        # ivy.action.missingFinalize / ivy.action.noMonitor), not "pattern".
        # Clients that group by_source see registered values; clients that
        # filter by `layers=["pattern"]` still get them.
        if layers is None or "pattern" in layers:
            _start = len(all_diags)
            try:
                basename = os.path.basename(abs_path)

                # Missing _finalize in test files
                if "test" in basename.lower() and "_finalize" not in source:
                    has_export = bool(EXPORT_RE.search(source))
                    if has_export:
                        all_diags.append(
                            IvyDiagnostic(
                                code="ivy.action.missingFinalize",
                                message=(
                                    "Test file has exports but no _finalize action. "
                                    "Consider adding 'export action _finalize' for "
                                    "end-of-test assertions."
                                ),
                                line=0,
                                severity=lsp.DiagnosticSeverity.Warning,
                                source="ivy-semantic",
                            ).to_mcp_dict()
                        )

                # Exported actions without monitors.
                #
                # Uses the permissive EXPORT_RE. This check previously required
                # the literal `export action` spelling, so it was blind to the
                # bare `export X` form that most real models use -- which is why
                # this tool and the LSP's own noMonitor check disagreed by an
                # order of magnitude.
                #
                # It does NOT follow that this reports materially more findings.
                # Measured 2026-09-10 across all 675 corpus files, counting
                # emitted diagnostics rather than the size of the export set:
                # **zero, before and after** -- and that zero is CORRECT.
                #
                # This block is the MCP mirror of the coarse regex FALLBACK in
                # `lsp/diagnostics/compute.py`, which is the fourth of four
                # `ivy.action.noMonitor` producers; the other three are
                # graph-driven and all of them scope to actions declared in the
                # file being checked. Within that scope the corpus holds only 2
                # candidates and both are monitored, so there is no missed
                # finding. The 1,543 exports the same-file guard drops are
                # RE-EXPORTS of included actions, out of scope for the whole
                # family by design -- ruled "keep same-file scope" 2026-09-10.
                #
                # The two surfaces share this rule and must change together, or
                # the divergence ticket 02's F1 closed re-opens. Read the full
                # note at the guard in `compute.py`.
                #
                # One pass builds name -> line, replacing a per-name re.search
                # inside the loop. Source order also makes the diagnostic order
                # deterministic, where iterating a set did not.
                exports: dict[str, int] = {}
                for _m in EXPORT_RE.finditer(source):
                    exports.setdefault(
                        _m.group(1), source[: _m.start()].count("\n") + 1
                    )
                monitored = set(MONITOR_RE.findall(source))
                defined_actions = set(ACTION_RE.findall(source))
                for exp_action, line_num in exports.items():
                    if exp_action not in monitored and exp_action != "_finalize":
                        if exp_action in defined_actions:
                            all_diags.append(
                                IvyDiagnostic(
                                    code="ivy.action.noMonitor",
                                    message=(
                                        f"Exported action '{exp_action}' has no "
                                        "before, after or around monitor in this file."
                                    ),
                                    line=max(0, line_num - 1),
                                    severity=lsp.DiagnosticSeverity.Hint,
                                    source="ivy-semantic",
                                ).to_mcp_dict()
                            )
            except Exception as exc:
                logger.warning(
                    "Pattern diagnostics failed for %s: %s", relative_path, exc
                )
                _did_not_run("pattern", str(exc), building=False)
            _count_errors("pattern", _start)

        # P1: Ensure each diagnostic has the file field for multi-file processing
        for d in all_diags:
            if "file" not in d:
                d["file"] = relative_path

        # Apply severity filter
        all_diags = _at_least(all_diags, min_severity)

        # Build source-breakdown summary
        by_source: dict[str, int] = {}
        for d in all_diags:
            src = d.get("source", "unknown")
            by_source[src] = by_source.get(src, 0) + 1

        _diag_result: dict[str, Any] = {
            "success": True,
            "file": relative_path,
            "mode": mode,
            "diagnostics": all_diags,
            "diagnostic_count": len(all_diags),
            "by_source": by_source,
            "error_count": sum(1 for d in all_diags if d.get("severity") == "error"),
            "warning_count": sum(
                1 for d in all_diags if d.get("severity") == "warning"
            ),
            "hint_count": sum(1 for d in all_diags if d.get("severity") == "hint"),
            "info_count": sum(1 for d in all_diags if d.get("severity") == "info"),
            "layer_errors": layer_errors,
            "partial": bool(layer_errors),
        }
        if coverage_ended_early is not None:
            _diag_result["deep_index_ended_early"] = coverage_ended_early
        if structural_ran and resolve_cb is None:
            mark_includes_unchecked(_diag_result, source, "ivy_diagnostics")
        _skipped = {layer for layer, _building, _message in not_run}
        _ran = [
            layer
            for layer in LAYERS
            if (layers is None or layer in layers) and layer not in _skipped
        ]
        _diag_result["outcome"] = layers_outcome(
            relative_path,
            all_diags,
            ran=_ran,
            refuted=[layer for layer in _ran if errors_by_layer.get(layer)],
            not_run=not_run,
            includes_note=_diag_result.get("note"),
        )

        return _tc.finish(_diag_result)

    async def _verification_dashboard_impl(ctx, get_cache_summary_fn) -> dict:
        """Build verification dashboard result dict."""
        ivy_files = ctx.find_ivy_files(ctx.root)
        cache = get_cache_summary_fn()
        verified_set = set(cache["verified_files"])
        failed_set = set(cache["failed_files"])
        # The cache holds absolute paths, the file list may count from the root.
        checked = {os.path.realpath(f) for f in verified_set | failed_set}
        pending = [
            f
            for f in ivy_files
            if os.path.realpath(os.path.join(ctx.root, f)) not in checked
        ]
        return {
            "success": True,
            "total_files": len(ivy_files),
            "verified": len(verified_set),
            "failed": len(failed_set),
            "pending": len(pending),
            "cache_size": cache["cache_size"],
            "cache_max": cache["cache_max"],
            "verified_files": sorted(verified_set),
            "failed_files": sorted(failed_set),
        }
