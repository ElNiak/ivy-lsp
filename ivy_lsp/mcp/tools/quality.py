"""Quality tools: ivy_quality."""

from __future__ import annotations

import os
from typing import Annotated, Any, Literal, get_args

from pydantic import Field

from ivy_lsp.core.patterns import EXPORT_RE, MONITOR_RE
from ivy_lsp.core.semantic.rfc_annotations import parse_file_rfc_annotations
from ivy_lsp.core.workspace.detection import detect_ivy_workspace
from ivy_lsp.infra.observability import ToolTraceContext, get_logger
from ivy_lsp.infra.utils.folder_exclusion import is_excluded_path
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import invalid_argument, safe_tool, whole_result
from ivy_lsp.mcp.tools._helpers import (
    build_viz_params,
    existing_protocol_dir_or_error,
    files_honouring_exclude_paths,
    folder_not_searched,
    listed_protocol,
    name_files_from_root,
    outside_the_active_workspace,
    protocol_files_or_no_match,
    requirements_manifest_reading,
    show_entry_line_one_based,
    unnarrowed,
    validated_identifier_or_error,
)

logger = get_logger(__name__)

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


def _names_in_reach(ctx: Any, protocol: str) -> set[str]:
    """Name the modules that a protocol's includes can reach, its own first of all.

    For a server that has no staged include resolver to ask. They are the protocol's
    own files and those of the layers its own are built on. A name that only another
    protocol's file has is not among them. A layer whose include path lies above the
    protocol's folder is not taken for one of its own, so the files that only such a
    layer reaches are missing here.

    Args:
        ctx: The tool context.
        protocol: The protocol's folder name.

    Returns:
        The names, as an include writes them, without the library's.
    """
    own = os.path.join("protocol-testing", protocol)
    folders = [own]
    root = os.path.realpath(ctx.root)
    try:
        config = detect_ivy_workspace(ctx.root)
        layers = {layer.id: layer for layer in config.workspace_layers}
    except Exception:
        logger.warning(
            "The workspace's layers cannot be read; the includes of %s are looked up "
            "among its own files",
            own,
            exc_info=True,
        )
    else:
        places = {
            name: [
                os.path.relpath(os.path.join(config.workspace_root, path), root)
                for path in layer.include_paths
            ]
            for name, layer in layers.items()
        }
        pending = [
            name
            for name, held in places.items()
            if any(is_excluded_path(place, [own]) for place in held)
        ]
        reached: set[str] = set()
        while pending:
            name = pending.pop()
            if name in layers and name not in reached:
                reached.add(name)
                folders += places[name]
                pending += layers[name].depends_on
    return {
        os.path.splitext(os.path.basename(f))[0]
        for f in files_honouring_exclude_paths(unnarrowed(ctx))
        if is_excluded_path(f, folders)
    }


_QualityMode = Literal["suggestions", "gate"]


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
        name_files_from_root(
            [*result.get("suggestions", []), result.get("context") or {}],
            server_proxy.workspace_root,
        )

        # Apply output size limit
        suggestions = result.get("suggestions", [])
        if max_items > 0 and len(suggestions) > max_items:
            whole_result.remember_uncut(result, "suggestions", suggestions)
            result["total"] = len(suggestions)
            result["suggestions"] = suggestions[:max_items]
            result["truncated"] = True
        if protocol:
            left_out = folder_not_searched(ctx, f"protocol-testing/{protocol}")
            if left_out is not None:
                result["warnings"] = [left_out]
        return result

    async def _ivy_quality_gate(
        protocol: str,
        gate_level: str = "minimal",
    ) -> dict:
        """Validate a protocol model against quality gates."""
        if gate_level not in GATE_LEVELS:
            return invalid_argument(
                "ivy_quality",
                f"Unknown gate_level '{gate_level}'. "
                f"Valid levels: {list(GATE_LEVELS)}",
            )
        refusal = validated_identifier_or_error("protocol", protocol, "ivy_quality")
        if refusal is not None:
            return refusal
        prot_dir = os.path.join(ctx.root, "protocol-testing", protocol)
        if not os.path.isdir(prot_dir):
            return invalid_argument(
                "ivy_quality",
                f"Protocol directory not found: protocol-testing/{protocol}. "
                "'protocol' takes the name of a folder there.",
            )
        protocol = listed_protocol(ctx.root, protocol)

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
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

        # Lexer tier only, so an include list never takes the parser lock
        # (32 r4, 68 Q5).
        _inc_extractor = TieredExtractor(parser_timeout=0.0, skip_tier1=True)
        # The library is the one the server's include resolver reads, so the
        # workspace's own folder when it sets one. A server with no resolver reads
        # the installed Ivy's. Names are compared as written, so a disk that ignores
        # case gives the same answer as one that does not.
        resolver = ctx.include_resolver
        library = (resolver or IncludeResolver(ctx.root)).stdlib_modules()
        # Which file a name means depends on the file that includes it, so the
        # resolver is asked: the name of a file that this protocol lost may still be
        # that of an unrelated protocol's. An include may also lead to a file that
        # the active workspace leaves out.
        staged = resolver is not None and bool(
            resolver.partition_staging if resolver.has_layers else resolver.staging_dir
        )
        names = (
            {
                os.path.splitext(os.path.basename(f))[0]
                for f in files_honouring_exclude_paths(unnarrowed(ctx))
            }
            if staged
            else _names_in_reach(ctx, protocol)
        )

        def resolves(module: str, includer: str) -> bool:
            if module in library:
                return True
            return module in names and (
                not staged or resolver.resolve(module, includer) is not None
            )

        unresolved = []
        for f in prot_files:
            abs_f = os.path.join(ctx.root, f)
            try:
                with open(abs_f, encoding="utf-8", errors="replace") as fh:
                    source = fh.read()
                for inc in _inc_extractor.extract(source, abs_f).includes:
                    if not resolves(inc, abs_f):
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
                "unresolved": unresolved if not passed else [],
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
            manifests = requirements_manifest_reading(ctx, protocol)
            if not manifests.lists_one:
                all_passed = False
            checks.append(
                {
                    "check": "manifest_exists",
                    "level": "comprehensive",
                    "passed": manifests.lists_one,
                    "detail": manifests.detail,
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

        # A check shows its first unresolved includes and names their total;
        # the uncut checks are remembered for the reply's whole result.
        whole_checks = [dict(c) for c in checks]
        cut_checks = False
        for check in checks:
            items = check.get("unresolved") or []
            if len(items) > 10:
                check["unresolved_total"] = len(items)
                check["unresolved"] = items[:10]
                cut_checks = True
        passed_count = sum(1 for c in checks if c["passed"])
        result: dict[str, Any] = {
            "protocol": protocol,
            "gate_level": gate_level,
            "passed": all_passed,
            "checks_passed": passed_count,
            "checks_total": len(checks),
            "checks": checks,
        }
        if cut_checks:
            whole_result.remember_uncut(result, "checks", whole_checks)
        if skipped_files:
            # Deduplicate (a file may be skipped in multiple checks)
            unique_skipped = sorted(set(skipped_files))
            result["skipped_files"] = unique_skipped
            result["skipped_file_count"] = len(unique_skipped)
        unread = outside_the_active_workspace(
            ctx, os.path.join("protocol-testing", protocol), prot_files
        )
        if unread is not None:
            result["warnings"] = [unread]
        result["outcome"] = gate_outcome(result)
        return result

    # ------------------------------------------------------------------
    # Public MCP tool
    # ------------------------------------------------------------------

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_quality(
        mode: Annotated[
            _QualityMode,
            Field(
                description='"suggestions" (default): what could be improved. '
                '"gate": pass/fail checks on one protocol, which needs '
                "protocol."
            ),
        ] = "suggestions",
        relative_path: Annotated[
            str | None,
            Field(
                description="One .ivy file, relative to the workspace root or to "
                "its protocol-testing/: only suggestions located in it, "
                "plus the advice its name gives. Omitted, the whole "
                'model. Used by mode="suggestions".'
            ),
        ] = None,
        line: Annotated[
            int | None,
            Field(
                description="A line of that file, counted from 1: its suggestions "
                "come nearest first, and none is left out for its "
                "distance. Needs relative_path. Used by "
                'mode="suggestions".'
            ),
        ] = None,
        protocol: Annotated[
            str | None,
            Field(
                description="The name of a folder under protocol-testing/ (e.g. "
                '"quic", "bgp"). Required for mode="gate". Optional for '
                'mode="suggestions", where it narrows uncovered_action '
                "only: unguarded_state still covers every protocol."
            ),
        ] = None,
        gate_level: Annotated[
            str,
            Field(
                description='"minimal" (default): every file starts with #lang, '
                "every include resolves, at least 3 .ivy files. "
                '"standard" adds a test file (_test in its name), a '
                'monitor and an exported action. "comprehensive" adds a '
                "requirement manifest and RFC tags. Used by "
                'mode="gate", which refuses another value.'
            ),
        ] = "minimal",
        max_items: Annotated[
            int,
            Field(
                description="Most suggestions to return (default 50); 0 means "
                "unlimited. A cut reply carries truncated: true and "
                'total, the number found. Used by mode="suggestions".'
            ),
        ] = 50,
    ) -> dict:
        """Suggests improvements to an Ivy spec.

        It can also check a protocol's files against a quality gate.

        Use it to find what a model still lacks while you write it, or to check a \
protocol before a commit or in CI.

        Modes (every reply also carries outcome):
        - suggestions: improvements read from the requirement graph, for a file or the \
whole model. Choose it during editing -> {suggestions: [{type, name, protocol, file, \
line, reason, priority} | {type, message, line, priority}], context: {file, line, \
action}, total?, truncated?}
        - gate: pass/fail checks on a protocol's files (see gate_level). Choose it \
before committing or in CI -> {protocol, gate_level, passed, checks_passed, \
checks_total, checks: [{check, level, passed, detail, unresolved?}], skipped_files?, \
skipped_file_count?, warnings?}

        A suggestion's type is uncovered_action (an action no monitor constrains), \
unguarded_state (a state variable no requirement reads) or pattern_hint (advice read \
from the file's name, carrying message where the others carry name and reason); its \
line counts from 1, and is 0 when it has no location, as for a pattern_hint; priority \
is high, medium or low. An empty suggestions list with context: null means the \
requirement graph is not built yet or its build failed, so it proves nothing.

        A failed check reads FAIL gate_failed: the protocol misses the level, the tool \
worked.

        For the errors in each file before a commit, use ivy_diagnostics mode=full; \
for RFC requirements without a check, or the unguarded state variables of one test or \
protocol (there a property counts as a check too), ivy_coverage mode=gaps; for the \
parts of a pattern, ivy_patterns mode=validate.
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
        if mode not in get_args(_QualityMode):
            return _tc.finish(
                invalid_argument(
                    "ivy_quality",
                    f"Unknown mode '{mode}'. "
                    f"Valid modes: {sorted(get_args(_QualityMode))}",
                )
            )
        if mode == "gate":
            if not protocol:
                return _tc.finish(
                    invalid_argument(
                        "ivy_quality", "protocol is required for mode='gate'"
                    )
                )
            return _tc.finish(await _ivy_quality_gate(protocol, gate_level))
        else:  # default: suggestions
            if protocol:
                folder, refusal = existing_protocol_dir_or_error(
                    ctx.root, protocol, "ivy_quality"
                )
                if folder is None:
                    return _tc.finish(refusal)
                protocol = os.path.basename(folder)
            return _tc.finish(
                await _ivy_smart_suggestions(relative_path, line, protocol, max_items)
            )
