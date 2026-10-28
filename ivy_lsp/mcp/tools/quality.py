"""Quality tools: ivy_quality."""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

from ivy_lsp.core.patterns import EXPORT_RE, MONITOR_RE
from ivy_lsp.core.semantic.rfc_annotations import parse_file_rfc_annotations
from ivy_lsp.infra.observability import ToolTraceContext
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import error_response, safe_tool
from ivy_lsp.mcp.tools._helpers import (
    build_viz_params,
    protocol_files_or_no_match,
    requirements_manifest_reading,
    show_entry_line_one_based,
    validated_identifier_or_error,
)

logger = logging.getLogger(__name__)

#: The gate's levels, each running the checks of the one before it and more.
GATE_LEVELS = ("minimal", "standard", "comprehensive")


def gate_outcome(result: dict[str, Any]) -> dict:
    """The quality gate's outcome: FAIL ``gate_failed`` when a check did not pass.

    The evidence counts the checks the level ran, so a PASS names how many it
    evaluated and a FAIL names each check that did not pass, in run order.

    Args:
        result: The gate's reply, with ``protocol``, ``gate_level``, ``passed``,
            ``checks_passed``, ``checks_total`` and ``checks``.

    Returns:
        A validated outcome envelope.
    """
    total = result["checks_total"]
    failed = [c["check"] for c in result["checks"] if not c["passed"]]
    level = result["gate_level"]
    ev = _outcome.evidence(
        "checks",
        evaluated=total,
        discharged=result["checks_passed"],
        refuted=len(failed),
        subjects=[result["protocol"]],
    )
    if not result["passed"]:
        out = _outcome.make(
            "ivy_quality",
            _outcome.FAIL,
            reason="gate_failed",
            detail=(
                f"{len(failed)} of {total} gate check(s) failed at level {level}: "
                + ", ".join(failed)
            ),
            evidence_=ev,
        )
    else:
        out = _outcome.make(
            "ivy_quality",
            _outcome.PASS,
            detail=f"all {total} gate check(s) passed at level {level}",
            evidence_=ev,
        )
    _outcome.validate(out)
    return out


def register_quality_tools(mcp: Any, ctx: Any) -> None:
    """Register quality-related MCP tools."""
    # ------------------------------------------------------------------
    # Private helpers (former standalone tool bodies)
    # ------------------------------------------------------------------

    async def _ivy_smart_suggestions(
        file_path: str | None = None,
        line: int | None = None,
        protocol: str | None = None,
        max_items: int = 50,
    ) -> dict:
        """Get context-aware suggestions for improving the Ivy specification."""
        from ivy_lsp.lsp.viz_suggestions import handle_smart_suggestions

        params, err = build_viz_params(
            ctx, file_path=file_path, protocol=protocol, tool="ivy_quality"
        )
        if err:
            return err
        server_proxy = await ctx.make_viz_server_proxy()
        # The tool takes a 1-based line (0 or less = none); the handler also
        # serves the Language Server's 0-based request, so it gets line - 1,
        # and the echoed context shows the caller's own value back.
        one_based = line if line is not None and line >= 1 else 0
        if one_based:
            params["line"] = one_based - 1
        result = handle_smart_suggestions(server_proxy, params)
        if isinstance(result.get("context"), dict):
            result["context"]["line"] = one_based
        # Each suggestion's line too: a pattern hint, about the whole file, and a
        # state variable with no symbol have no location and show 0.
        for suggestion in result.get("suggestions", []):
            if "line" in suggestion:
                show_entry_line_one_based(suggestion)
            else:
                suggestion["line"] = 0

        # Apply output size limit
        suggestions = result.get("suggestions", [])
        if max_items > 0 and len(suggestions) > max_items:
            result["total"] = len(suggestions)
            result["suggestions"] = suggestions[:max_items]
            result["truncated"] = True
        return result

    async def _ivy_quality_gate(
        protocol: str,
        gate_level: str = "minimal",
    ) -> dict:
        """Validate a protocol model against quality gates."""
        if gate_level not in GATE_LEVELS:
            return error_response(
                f"Unknown gate_level '{gate_level}'. "
                f"Valid levels: {list(GATE_LEVELS)}"
            )
        refusal = validated_identifier_or_error("protocol", protocol)
        if refusal is not None:
            return refusal
        prot_dir = os.path.join(ctx.root, "protocol-testing", protocol)
        if not os.path.isdir(prot_dir):
            return error_response(
                f"Protocol directory not found: protocol-testing/{protocol}"
            )

        prot_files, no_match = protocol_files_or_no_match(ctx, "ivy_quality", protocol)
        if no_match is not None:
            return no_match

        checks: list[dict[str, Any]] = []
        skipped_files: list[str] = []
        all_passed = True

        # --- MINIMAL checks ---
        # 1. Lang header
        files_without_header = []
        for f in prot_files:
            abs_f = os.path.join(ctx.root, f)
            try:
                with open(abs_f, encoding="utf-8", errors="replace") as fh:
                    first_line = fh.readline()
                if not first_line.startswith("#lang"):
                    files_without_header.append(f)
            except OSError as exc:
                logger.warning("Skipping unreadable file %s: %s", f, exc)
                skipped_files.append(f)
                continue
        passed = len(files_without_header) == 0
        if not passed:
            all_passed = False
        checks.append(
            {
                "check": "lang_header",
                "level": "minimal",
                "passed": passed,
                "detail": (
                    f"{len(files_without_header)} files missing #lang header"
                    if not passed
                    else "All files have #lang header"
                ),
            }
        )

        # 2. Includes resolve
        from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

        # Lexer tier only, so an include list never takes the parser lock
        # (32 r4, 68 Q5).
        _inc_extractor = TieredExtractor(parser_timeout=0.0, skip_tier1=True)
        basenames = {os.path.splitext(os.path.basename(f))[0] for f in prot_files}
        unresolved = []
        for f in prot_files:
            abs_f = os.path.join(ctx.root, f)
            try:
                with open(abs_f, encoding="utf-8", errors="replace") as fh:
                    source = fh.read()
                for inc in _inc_extractor.extract(source, abs_f).includes:
                    if inc not in basenames and inc not in ctx.stdlib_modules:
                        unresolved.append({"file": f, "include": inc})
            except OSError as exc:
                logger.warning("Skipping unreadable file %s: %s", f, exc)
                skipped_files.append(f)
                continue
        passed = len(unresolved) == 0
        if not passed:
            all_passed = False
        checks.append(
            {
                "check": "includes_resolve",
                "level": "minimal",
                "passed": passed,
                "detail": (
                    f"{len(unresolved)} unresolved includes"
                    if not passed
                    else "All includes resolve"
                ),
                "unresolved": unresolved[:10] if not passed else [],
            }
        )

        # 3. File count sanity
        passed = len(prot_files) >= 3
        if not passed:
            all_passed = False
        checks.append(
            {
                "check": "minimum_files",
                "level": "minimal",
                "passed": passed,
                "detail": f"{len(prot_files)} .ivy files found",
            }
        )

        if gate_level in ("standard", "comprehensive"):
            # --- STANDARD checks ---
            # 4. Test specs exist
            test_files = [f for f in prot_files if "_test" in os.path.basename(f)]
            passed = len(test_files) > 0
            if not passed:
                all_passed = False
            checks.append(
                {
                    "check": "test_specs_exist",
                    "level": "standard",
                    "passed": passed,
                    "detail": f"{len(test_files)} test spec files found",
                }
            )

            # 5. Behavior/monitor files exist
            # Note: the MONITOR_RE / EXPORT_RE counting below
            # intentionally uses regex for quality-gate counting — not symbol
            # extraction. See ivy_lsp.core.parsing.tiered_extractor for the symbol
            # extraction cascade. The patterns themselves come from
            # ivy_lsp.core.patterns rather than being compiled here.
            behavior_files = [
                f for f in prot_files if "_behavior" in os.path.basename(f)
            ]
            monitor_count = 0
            for f in prot_files:
                abs_f = os.path.join(ctx.root, f)
                try:
                    with open(abs_f, encoding="utf-8", errors="replace") as fh:
                        monitor_count += len(MONITOR_RE.findall(fh.read()))
                except OSError as exc:
                    logger.warning("Skipping unreadable file %s: %s", f, exc)
                    skipped_files.append(f)
                    continue
            passed = monitor_count > 0
            if not passed:
                all_passed = False
            checks.append(
                {
                    "check": "monitors_exist",
                    "level": "standard",
                    "passed": passed,
                    "detail": (
                        f"{monitor_count} monitor clauses across "
                        f"{len(behavior_files)} behavior files"
                    ),
                }
            )

            # 6. Export actions exist (for test generation)
            export_count = 0
            for f in prot_files:
                abs_f = os.path.join(ctx.root, f)
                try:
                    with open(abs_f, encoding="utf-8", errors="replace") as fh:
                        export_count += len(EXPORT_RE.findall(fh.read()))
                except OSError as exc:
                    logger.warning("Skipping unreadable file %s: %s", f, exc)
                    skipped_files.append(f)
                    continue
            passed = export_count > 0
            if not passed:
                all_passed = False
            checks.append(
                {
                    "check": "exports_exist",
                    "level": "standard",
                    "passed": passed,
                    "detail": f"{export_count} exported actions found",
                }
            )

        if gate_level == "comprehensive":
            # --- COMPREHENSIVE checks ---
            # 7. Manifest exists
            # A requirements manifest of the protocol lists a requirement, read
            # as coverage reads it (prot_files holds only the .ivy files).
            has_manifest, manifest_detail = requirements_manifest_reading(
                ctx.root, protocol
            )
            if not has_manifest:
                all_passed = False
            checks.append(
                {
                    "check": "manifest_exists",
                    "level": "comprehensive",
                    "passed": has_manifest,
                    "detail": manifest_detail,
                }
            )

            # 8. RFC tags present
            # Counts the RFC tags the coverage stores read, through
            # parse_file_rfc_annotations: a local requirement label, and the tag
            # of a commented-out assertion, count for nothing.
            tag_count = 0
            for f in prot_files:
                abs_f = os.path.join(ctx.root, f)
                try:
                    with open(abs_f, encoding="utf-8", errors="replace") as fh:
                        annotations = parse_file_rfc_annotations(fh.read(), abs_f)
                    tag_count += sum(len(a.tags) for a in annotations)
                except OSError as exc:
                    logger.warning("Skipping unreadable file %s: %s", f, exc)
                    skipped_files.append(f)
                    continue
            passed = tag_count > 0
            if not passed:
                all_passed = False
            checks.append(
                {
                    "check": "annotations_exist",
                    "level": "comprehensive",
                    "passed": passed,
                    "detail": f"{tag_count} RFC tags found",
                }
            )

        passed_count = sum(1 for c in checks if c["passed"])
        result: dict[str, Any] = {
            "protocol": protocol,
            "gate_level": gate_level,
            "passed": all_passed,
            "checks_passed": passed_count,
            "checks_total": len(checks),
            "checks": checks,
        }
        if skipped_files:
            # Deduplicate (a file may be skipped in multiple checks)
            unique_skipped = sorted(set(skipped_files))
            result["skipped_files"] = unique_skipped
            result["skipped_file_count"] = len(unique_skipped)
        result["outcome"] = gate_outcome(result)
        return result

    # ------------------------------------------------------------------
    # Public MCP tool
    # ------------------------------------------------------------------

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_quality(
        mode: Literal["suggestions", "gate"] = "suggestions",
        relative_path: str | None = None,
        line: int | None = None,
        protocol: str | None = None,
        gate_level: str = "minimal",
        max_items: int = 50,
    ) -> dict:
        """Analyzes Ivy specification quality: context-aware suggestions and gate validation.

        Modes (every reply also carries outcome):
        - suggestions: improvements read from the requirement graph, for a file, a protocol or the whole model -> {suggestions: [{type, name, protocol, file, line, reason, priority} | {type, message, line, priority}], context: {file, line, action}, total?, truncated?}
        - gate: pass/fail checks on a protocol's files -> {protocol, gate_level, passed, checks_passed, checks_total, checks: [{check, level, passed, detail, unresolved?}], skipped_files?, skipped_file_count?}

        A suggestion's type is uncovered_action (an action no monitor constrains), unguarded_state (a state variable no requirement reads) or pattern_hint (advice read from the file's name, carrying message where the others carry name and reason); its line counts from 1, and is 0 when it has no location, as for a pattern_hint; priority is high, medium or low. An empty suggestions list with context: null means the requirement graph is not built yet or its build failed, so it proves nothing.

        Use suggestions during editing. Use gate before committing or in CI. A failed check reads FAIL gate_failed; an unknown gate_level is refused.

        Args:
            mode: Quality analysis mode ("suggestions" or "gate").
            relative_path: File to analyze. Used by mode="suggestions".
            line: Optional 1-based line for cursor-local suggestions.
                Used by mode="suggestions".
            protocol: Protocol name (e.g., "quic", "bgp"). Required for
                mode="gate", optional for mode="suggestions".
            gate_level: Gate level: "minimal", "standard", or
                "comprehensive". Used by mode="gate".
            max_items: Maximum number of items to return in the response
                (default: 50). When the result is truncated, the response
                includes ``"truncated": true`` and ``"total": N``.
                Set to 0 for unlimited.
        """
        logger.debug(
            "[ivy_quality] workspace=%s, args=%r",
            ctx.root,
            {
                "mode": mode,
                "relative_path": relative_path,
                "protocol": protocol,
                "gate_level": gate_level,
            },
        )
        _tc = ToolTraceContext(
            "ivy_quality",
            {"mode": mode, "relative_path": relative_path, "protocol": protocol},
        )
        _valid_modes = {"suggestions", "gate"}
        if mode not in _valid_modes:
            return _tc.finish(
                error_response(
                    f"Unknown mode '{mode}'. Valid modes: {sorted(_valid_modes)}"
                )
            )
        if mode == "gate":
            if not protocol:
                return _tc.finish(
                    error_response("protocol is required for mode='gate'")
                )
            return _tc.finish(await _ivy_quality_gate(protocol, gate_level))
        else:  # default: suggestions
            return _tc.finish(
                await _ivy_smart_suggestions(relative_path, line, protocol, max_items)
            )
