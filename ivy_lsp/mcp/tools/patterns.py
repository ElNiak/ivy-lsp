"""Pattern tools: ivy_patterns (unified pattern analysis, checking, and scaffolding)."""

from __future__ import annotations

import os
from typing import Any, Literal, get_args

from ivy_lsp.infra.observability import ToolTraceContext, get_logger
from ivy_lsp.mcp.tools import (
    inject_dispatch_key,
    invalid_argument,
    safe_tool,
    whole_result,
)
from ivy_lsp.mcp.tools._helpers import (
    listed_protocol,
    one_based_line,
    outside_the_active_workspace,
    protocol_files_or_no_match,
    requirements_manifest_reading,
    unnarrowed,
    validated_identifier_or_error,
)

logger = get_logger(__name__)

_TOOL = "ivy_patterns"

_PatternsMode = Literal["analyze", "validate", "compare", "check", "scaffold"]


def _show_pattern_lines_one_based(result: dict) -> dict:
    """Rewrite a pattern analysis's engine lines as the 1-based lines MCP shows.

    The pattern library keeps 0-based lines, and ``None`` where a pattern has
    no single line, which shows as 0. ``details`` is the library's own dict,
    so its includes are copied rather than rewritten in place. A comparison
    carries no line.
    """
    if result.get("mode") == "detect":
        for entry in result.get("patterns", []):
            entry["line"] = one_based_line(entry.get("line"))
            details = entry.get("details")
            if isinstance(details, dict) and "includes" in details:
                entry["details"] = {
                    **details,
                    "includes": [
                        {**inc, "line": one_based_line(inc.get("line"))}
                        for inc in details["includes"]
                    ],
                }
    elif result.get("mode") == "validate":
        for issue in result.get("issues", []):
            issue["line"] = one_based_line(issue.get("line"))
    return result


def register_pattern_tools(mcp: Any, ctx: Any) -> None:
    """Register pattern-related MCP tools."""

    async def _ivy_pattern_analysis(
        protocol: str,
        mode: str = "detect",
        pattern: str | None = None,
        reference_protocol: str | None = None,
    ) -> dict:
        """Analyze formal model patterns in a protocol specification."""
        from ivy_lsp.core.analysis.patterns import handle_pattern_analysis
        from ivy_lsp.lsp.index_builder import listed_protocol_dir

        params: dict[str, Any] = {"protocol": protocol, "mode": mode}
        if pattern:
            params["pattern"] = pattern
        if reference_protocol:
            params["reference_protocol"] = reference_protocol

        # A comparison names two protocols, and an active workspace is one's alone.
        searched = unnarrowed(ctx) if mode == "compare" else ctx
        left_out: list[str] = []

        def _files_of(protocol_dir: str) -> tuple[list[str], dict | None]:
            # An attack protocol's folder lies deeper than its bare name says, and
            # the files are listed under the folder's own letter case.
            place = os.path.relpath(
                listed_protocol_dir(protocol_dir),
                os.path.join(ctx.root, "protocol-testing"),
            )
            files, no_match = protocol_files_or_no_match(searched, _TOOL, place)
            if no_match is None and mode != "compare":
                folder = os.path.join("protocol-testing", place)
                unread = outside_the_active_workspace(ctx, folder, files)
                if unread is not None:
                    left_out.append(unread)
            return [os.path.join(ctx.root, f) for f in files], no_match

        result = _show_pattern_lines_one_based(
            handle_pattern_analysis(ctx.root, params, _files_of)
        )
        if left_out:
            result["warnings"] = left_out
        return result

    async def _ivy_scaffold_check(protocol: str) -> dict:
        """Check which layers/patterns are present or missing in a protocol model."""
        # Canonical layers with detection heuristics
        _LAYERS = [
            ("types", "{p}_types.ivy", "type "),
            ("codec", "{p}_codec.ivy", "interpret "),
            ("frame", "{p}_frame.ivy", "variant "),
            ("packet", "{p}_packet.ivy", "type.*quic_packet"),
            ("connection", "{p}_connection.ivy", "relation conn"),
            ("transport", "{p}_transport.ivy", "action "),
            ("security", "{p}_security.ivy", "action "),
            ("application", "{p}_application.ivy", "action app_"),
            ("shim", "{p}_shim*.ivy", "<<< impl"),
            ("test_specs", "{p}_*_test_*.ivy", "export "),
            ("entities", None, "instance "),
            ("behavior", "{p}_*_behavior.ivy", "before "),
            ("recovery", "*recovery*.ivy", None),
            ("extensions", "*ext*.ivy", None),
        ]

        prot_dir = os.path.join(ctx.root, "protocol-testing", protocol)
        if not os.path.isdir(prot_dir):
            return invalid_argument(
                _TOOL,
                f"Protocol directory not found: protocol-testing/{protocol}. "
                "'protocol' takes the name of a folder there.",
            )

        # Collect all .ivy files under this protocol
        prot_files, no_match = protocol_files_or_no_match(ctx, "ivy_patterns", protocol)
        if no_match is not None:
            return no_match

        layers_present = []
        # Each present layer names its first matching files and their total;
        # every one is remembered for the reply's whole result.
        layers_whole = []
        layers_missing = []
        suggestions = []

        for layer_name, file_pattern, content_marker in _LAYERS:
            found = False
            matched_files = []

            if file_pattern:
                import fnmatch

                pat = file_pattern.replace("{p}", protocol)
                for f in prot_files:
                    basename = os.path.basename(f)
                    if fnmatch.fnmatch(basename, pat):
                        found = True
                        matched_files.append(f)

            if not found and content_marker:
                for f in prot_files:
                    abs_f = os.path.join(ctx.root, f)
                    try:
                        with open(abs_f, encoding="utf-8", errors="replace") as fh:
                            if content_marker in fh.read(4096):
                                found = True
                                matched_files.append(f)
                                break
                    except OSError as exc:
                        logger.warning("Skipping unreadable file %s: %s", f, exc)
                        continue

            if found:
                entry: dict[str, Any] = {
                    "layer": layer_name,
                    "files": matched_files[:3],
                }
                if len(matched_files) > 3:
                    entry["files_total"] = len(matched_files)
                layers_present.append(entry)
                layers_whole.append({"layer": layer_name, "files": matched_files})
            else:
                layers_missing.append(layer_name)
                suggestions.append(
                    {
                        "layer": layer_name,
                        "priority": (
                            "high"
                            if layer_name
                            in (
                                "types",
                                "frame",
                                "packet",
                                "connection",
                            )
                            else "medium"
                        ),
                        "suggestion": (
                            f"Add {layer_name} layer: create "
                            f"{protocol}_{layer_name}.ivy in "
                            f"protocol-testing/{protocol}/{protocol}_stack/"
                        ),
                    }
                )

        total = len(_LAYERS)
        present = len(layers_present)
        score = round(present / total * 100) if total else 0

        # Check for manifest: one of the protocol's requirements manifests lists a
        # requirement, read as coverage and the quality gate read it (prot_files
        # holds only the .ivy files).
        manifests = requirements_manifest_reading(ctx, protocol)
        # A list may lie unread, in a closed folder or a broken manifest, beside
        # one that was read.
        if not manifests.lists_one or not manifests.whole:
            suggestion = f"{manifests.detail}."
            if manifests.whole:
                suggestion += (
                    " Use ivy_extract_requirements(mode='manifest') to create one "
                    "from RFC text."
                )
            suggestions.append(
                {
                    "layer": "traceability",
                    "priority": "medium",
                    "suggestion": suggestion,
                }
            )

        result: dict[str, Any] = {
            "protocol": protocol,
            "completeness_score": score,
            "total_layers": total,
            "present": present,
            "missing": len(layers_missing),
            "total_ivy_files": len(prot_files),
            "has_manifest": manifests.lists_one,
            "layers_present": layers_present,
            "layers_missing": layers_missing,
            "suggestions": suggestions,
        }
        if any("files_total" in entry for entry in layers_present):
            whole_result.remember_uncut(result, "layers_present", layers_whole)
        unread = outside_the_active_workspace(
            ctx, os.path.join("protocol-testing", protocol), prot_files
        )
        if unread is not None:
            result["warnings"] = [unread]
        return result

    async def _pattern_scaffold_impl(
        protocol: str,
        pattern: str,
        wire_format: str,
        role_type: str,
        variant_names: list[str] | None,
        roles: list[str] | None,
        _ctx: Any = ctx,
    ) -> dict:
        from ivy_lsp.core.analysis.patterns import handle_pattern_scaffold

        params: dict[str, Any] = {
            "protocol": protocol,
            "pattern": pattern,
            "wire_format": wire_format,
            "role_type": role_type,
        }
        if variant_names:
            params["variant_names"] = variant_names
        if roles:
            params["roles"] = roles
        return handle_pattern_scaffold(_ctx.root, params)

    # ------------------------------------------------------------------
    # Public MCP tools
    # ------------------------------------------------------------------

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_patterns(
        protocol: str,
        mode: _PatternsMode = "analyze",
        pattern: str | None = None,
        reference_protocol: str | None = None,
        wire_format: str = "binary",
        role_type: str = "asymmetric",
        variant_names: list[str] | None = None,
        roles: list[str] | None = None,
    ) -> dict:
        """Detects, validates, compares, and scaffolds Ivy protocol patterns.

        Modes (every reply also carries mode and outcome):
        - analyze: detect recurring patterns -> {success, protocol, summary, patterns: \
[{kind, name, file, line, details}], patterns_total?}
        - validate: four checks on the detected patterns -> {success, protocol, \
summary, issues: [{severity, pattern, message, file, line, related}], issue_count}
        - compare: two protocols' counts (needs reference_protocol) -> {success, \
protocol_a, protocol_b, patterns: {<kind>: {count_a, count_b, delta, present_in_a, \
present_in_b}}}
        - check: 14-layer completeness -> {protocol, completeness_score (0-100), \
total_layers, present, missing, total_ivy_files, has_manifest, layers_present: \
[{layer, files}], layers_missing, suggestions: [{layer, priority, suggestion}]}
        - scaffold: Ivy source from a pattern template -> {success, protocol, pattern, \
files: [{template, target, content, unfilled_placeholders: [{name, description}]}], \
dependencies, layer}

        summary counts the detected patterns by kind. A completed validate run is \
PASS; its issues carry the findings, by severity.

        Use check first to identify missing layers, then scaffold to generate stubs.

        Args:
            protocol: Protocol name (e.g., "quic", "bgp", "minip").
            mode: Analysis mode (default: "analyze").
            pattern: Specific pattern to analyze or scaffold (e.g., "serdes",
                "variants"). Required for mode="scaffold".
            reference_protocol: Protocol to compare against. Required for
                mode="compare".
            wire_format: Scaffold serdes: "binary" (default) or "json"; shim:
                "udp" or "tcp".
            role_type: Scaffold entity: "asymmetric" (default) or "symmetric".
            variant_names: Scaffold: only the first fills {variant_name};
                omitted, it stays unfilled.
            roles: Scaffold: only the first fills {role}; omitted, it stays
                unfilled.
        """
        logger.debug(
            "[ivy_patterns] workspace=%s, args=%r",
            ctx.root,
            {
                "protocol": protocol,
                "mode": mode,
                "pattern": pattern,
                "reference_protocol": reference_protocol,
            },
        )
        _tc = ToolTraceContext(
            "ivy_patterns", {"protocol": protocol, "mode": mode, "pattern": pattern}
        )
        if mode not in get_args(_PatternsMode):
            return _tc.finish(
                invalid_argument(
                    _TOOL,
                    f"Unknown mode '{mode}'. Valid: {sorted(get_args(_PatternsMode))}",
                )
            )
        # reference_protocol is optional: falsy means "not given", as downstream.
        refusal = validated_identifier_or_error("protocol", protocol, _TOOL) or (
            validated_identifier_or_error(
                "reference_protocol", reference_protocol, _TOOL
            )
            if reference_protocol
            else None
        )
        if refusal is not None:
            return _tc.finish(refusal)
        if mode != "scaffold":  # A scaffold is written for the name as given.
            protocol = listed_protocol(ctx.root, protocol)
            if reference_protocol:
                reference_protocol = listed_protocol(ctx.root, reference_protocol)
        from ivy_lsp.core.analysis.patterns import PatternArgumentError

        try:
            if mode == "scaffold":
                if not pattern:
                    raise PatternArgumentError(
                        "scaffold mode requires 'pattern' parameter "
                        "(e.g., 'serdes', 'variants', 'shim')"
                    )
                result = await _pattern_scaffold_impl(
                    protocol, pattern, wire_format, role_type, variant_names, roles
                )
            elif mode == "check":
                result = await _ivy_scaffold_check(protocol)
            else:
                # _ivy_pattern_analysis expects "detect" as the internal label
                # for pattern detection; surface it as "analyze" in the result.
                effective_mode = "detect" if mode == "analyze" else mode
                result = await _ivy_pattern_analysis(
                    protocol, effective_mode, pattern, reference_protocol
                )
        except PatternArgumentError as exc:
            result = {**invalid_argument(_TOOL, str(exc)), **exc.extra}
        return _tc.finish(inject_dispatch_key(result, mode))
