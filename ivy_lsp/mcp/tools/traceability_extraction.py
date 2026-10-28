"""Requirement extraction and manifest tool handlers.

Extracted from traceability.py to keep that module focused on coverage
analysis (ivy_coverage dispatcher and sub-functions).

Tools registered here:
- ivy_extract_requirements  – parse RFC text for MUST/SHOULD/MAY requirements
- ivy_manifest              – discover, validate, and refresh requirement manifests
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Literal

from ivy_lsp.core.rfc.analyzer import RfcAnalyzer
from ivy_lsp.core.rfc.parser import RfcSection, parse_rfc_text
from ivy_lsp.core.rfc.service import RfcOfflineError
from ivy_lsp.infra.observability import ToolTraceContext
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import error_response, safe_tool
from ivy_lsp.mcp.tools._helpers import (
    _typed,
    protocol_folder,
    rfc_offline_refusal,
    validated_identifier_or_error,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Extraction / manifest logic (no ctx dependency)
# ---------------------------------------------------------------------------

_LEVEL_NORMALIZATION = {
    "SHALL": "MUST",
    "REQUIRED": "MUST",
    "SHALL NOT": "MUST NOT",
    "RECOMMENDED": "SHOULD",
    "OPTIONAL": "MAY",
}


def _normalize_level(keyword: str) -> str:
    """Normalize an RFC 2119 keyword to its canonical requirement level."""
    return _LEVEL_NORMALIZATION.get(keyword, keyword)


def _sections_for_text(rfc_text: str, base_section: str) -> list[RfcSection]:
    """Resolve real RFC sections from *rfc_text*.

    Falls back to a single synthetic section (keyed on *base_section*) when
    no section headers can be detected -- e.g. a bare snippet with no
    "N.  Title" structure.
    """
    parsed = parse_rfc_text(rfc_text)
    if parsed.sections:
        return parsed.sections
    return [RfcSection(number=base_section, title="", start_line=0, text=rfc_text)]


def _extract_normative_requirements(
    rfc_text: str, rfc_lower: str, base_section: str = ""
) -> list[dict]:
    """Extract normative requirements with stable, per-section identity.

    Routes through :class:`RfcAnalyzer` (real section detection, line-join,
    and abbreviation-aware sentence splitting) instead of a flat regex over
    the whole text, so a requirement's ID reflects its true RFC section
    rather than the ordinal position of a regex match.

    Each result: ``{"id": "<section>[.<ordinal>]", "section": <real section>,
    "keyword": <raw RFC 2119 keyword>, "level": <normalized level>,
    "text": <sentence>}``. The first requirement in a section keeps the bare
    section id; subsequent requirements in that same section append an
    ordinal (``.2``, ``.3``, ...) -- this matches the convention already
    used by the hand-curated manifests (e.g. ``rfc4271:6.2`` and
    ``rfc4271:6.2.2`` both carry ``section: '6.2'``).
    """
    analyzer = RfcAnalyzer()
    results: list[dict] = []
    for section in _sections_for_text(rfc_text, base_section):
        statements = analyzer.extract_normative_statements(section, rfc=rfc_lower)
        for ordinal, stmt in enumerate(statements, start=1):
            sec = stmt.section
            if sec:
                req_id = sec if ordinal == 1 else f"{sec}.{ordinal}"
            else:
                req_id = str(ordinal)
            results.append(
                {
                    "id": req_id,
                    "section": sec,
                    "keyword": stmt.keyword,
                    "level": _normalize_level(stmt.keyword),
                    "text": stmt.text,
                }
            )
    return results


def _by_level_counts(results: list[dict]) -> dict[str, int]:
    return {
        level: sum(1 for r in results if r["level"] == level)
        for level in sorted({r["level"] for r in results})
    }


async def _ivy_extract_requirements_logic(
    rfc_text: str, rfc_name: str = "", base_section: str = ""
) -> dict:
    """Parse RFC text to extract MUST/SHOULD/MAY structured requirements."""
    rfc_lower = rfc_name.lower().replace(" ", "") if rfc_name else ""
    results = _extract_normative_requirements(rfc_text, rfc_lower, base_section)

    requirements = [
        {
            "id": f"{rfc_lower}:{r['id']}" if rfc_lower else r["id"],
            "keyword": r["keyword"],
            "text": r["text"],
            "section": r["section"],
            "level": r["level"],
        }
        for r in results
    ]

    return {
        "requirements": requirements,
        "count": len(requirements),
        "total": len(requirements),
        "by_level": _by_level_counts(results),
    }


async def _ivy_generate_manifest(
    rfc_name: str,
    rfc_text: str,
    protocol: str = "",
    base_section: str = "",
) -> dict:
    """Generate a YAML requirements manifest from RFC text."""
    rfc_lower = rfc_name.lower().replace(" ", "")
    results = _extract_normative_requirements(rfc_text, rfc_lower, base_section)

    manifest_lines = [
        f"rfc: {rfc_name}",
        f"title: '{protocol.upper()} protocol requirements'",
        "requirements:",
    ]
    for req in results:
        tag = f"{rfc_lower}:{req['id']}"
        escaped_text = req["text"].replace("'", "''")
        manifest_lines.append(f"  {tag}:")
        manifest_lines.append(f"    text: '{escaped_text}'")
        manifest_lines.append(f"    section: '{req['section']}'")
        manifest_lines.append(f"    level: {req['level']}")
        manifest_lines.append(f"    layer: ''")
        manifest_lines.append(f"    testable: true")

    yaml_content = "\n".join(manifest_lines) + "\n"
    # Write target is deliberately distinct from the hand-curated
    # `{rfc}_requirements.yaml` manifest path -- this generator output is
    # for human review, never an automatic overwrite of curated ground truth.
    suggested_path = ""
    if protocol:
        suggested_path = (
            f"protocol-testing/{protocol}/" f"{rfc_lower}_requirements.generated.yaml"
        )

    return {
        "yaml": yaml_content,
        "total_requirements": len(results),
        "suggested_path": suggested_path,
        "by_level": _by_level_counts(results),
    }


# ---------------------------------------------------------------------------
# ivy_manifest's outcomes
# ---------------------------------------------------------------------------

_MANIFEST_TOOL = "ivy_manifest"
_REFUTED = "refuted"
_DISCHARGED = "discharged"
_UNEVALUATED = "unevaluated"
_NO_OBLIGATIONS = _outcome.WITNESS_NO_OBLIGATIONS


@dataclass(frozen=True)
class _ManifestReading:
    """What one call read of one matched manifest, for the reply's outcome.

    Attributes:
        path: The manifest as its result or report names it.
        verdict: ``refuted`` (validate: a warning), ``discharged`` (validate:
            every applicable check ran and found nothing; staleness: measured),
            ``unevaluated`` (a check that could not run), or ``no_obligations``
            (staleness: the manifest records nothing to measure).
        cause: Why an unevaluated manifest went unchecked.
        stale: Staleness only: a measured manifest found stale.
    """

    path: str
    verdict: str
    cause: str = ""
    stale: bool = False


def _validated(out: dict) -> dict:
    out["partial"] = _outcome.is_partial(out["reason"])
    _outcome.validate(out)
    return out


def _no_manifest_outcome(root: str, protocol: str) -> dict:
    """VACUOUS for a call that matched no manifest.

    A filter that names no folder directly under ``protocol-testing/`` is an
    empty scope; a known protocol, or the whole workspace, with no manifest
    has no obligations.
    """
    if protocol and protocol_folder(root, protocol) is None:
        reason = "empty_scope"
        detail = f"No protocol folder protocol-testing/{protocol}/"
    else:
        reason = "no_obligations"
        detail = (
            f"No requirements manifest under protocol-testing/{protocol}/"
            if protocol
            else "No requirements manifest in the workspace"
        )
    return _validated(
        _outcome.make(
            _MANIFEST_TOOL,
            _outcome.VACUOUS,
            reason=reason,
            detail=detail,
            evidence_=_outcome.evidence("files"),
        )
    )


def _validate_outcome(
    readings: list[_ManifestReading], root: str, protocol: str
) -> dict:
    """Build ``ivy_manifest(mode="validate")``'s outcome, counting manifests.

    A manifest with a warning is refuted; one with no warning whose every
    applicable check ran (a document that is not an RFC has only its
    structure to check) is discharged; one with no warning whose text check
    could not run is unevaluated, never discharged.

    Args:
        readings: One reading per matched manifest, in the reply's order.
        root: The workspace root.
        protocol: The call's protocol filter, or "".

    Returns:
        A validated outcome: FAIL ``check_failed`` when a manifest was refuted,
        PASS when one was discharged, ERROR ``environment_missing`` when none
        could be checked, VACUOUS when none matched.
    """
    if not readings:
        return _no_manifest_outcome(root, protocol)
    refuted = [r.path for r in readings if r.verdict == _REFUTED]
    discharged = [r.path for r in readings if r.verdict == _DISCHARGED]
    unchecked = [r for r in readings if r.verdict == _UNEVALUATED]
    evaluated = [r.path for r in readings if r.verdict in (_REFUTED, _DISCHARGED)]
    evidence = _outcome.evidence(
        "files",
        evaluated=len(evaluated),
        discharged=len(discharged),
        refuted=len(refuted),
        subjects=evaluated,
        unevaluated=[r.path for r in unchecked],
    )
    if refuted:
        detail = f"{len(refuted)} of {len(evaluated)} manifest(s) not valid"
        if unchecked:
            detail += f"; {len(unchecked)} not checked"
        out = _outcome.make(
            _MANIFEST_TOOL,
            _outcome.FAIL,
            reason="check_failed",
            detail=detail,
            evidence_=evidence,
        )
    elif discharged:
        detail = f"{len(discharged)} manifest(s) valid"
        if unchecked:
            detail += f"; {len(unchecked)} not checked: " + "; ".join(
                f"{r.path} ({r.cause})" for r in unchecked
            )
        out = _outcome.make(
            _MANIFEST_TOOL, _outcome.PASS, detail=detail, evidence_=evidence
        )
    else:
        out = _outcome.make(
            _MANIFEST_TOOL,
            _outcome.ERROR,
            reason="environment_missing",
            detail=unchecked[0].cause,
            evidence_=evidence,
        )
    return _validated(out)


def _staleness_outcome(
    readings: list[_ManifestReading], root: str, protocol: str
) -> dict:
    """Build ``ivy_manifest(mode="staleness")``'s outcome: a report, never a FAIL.

    A manifest is measured when its content hash was compared, or the RFC
    Editor answered about its RFC; measured manifests are discharged whatever
    they say, the stale ones named in ``witness.stale``. A manifest that
    records nothing to measure is named in ``witness.no_obligations``; one
    whose measurement could not be made is unevaluated.

    Args:
        readings: One reading per matched manifest, in the reply's order.
        root: The workspace root.
        protocol: The call's protocol filter, or "".

    Returns:
        A validated outcome: PASS when a manifest was measured, VACUOUS
        ``no_obligations`` when none records anything to measure, ERROR
        ``environment_missing`` when nothing could be measured, VACUOUS when
        none matched.
    """
    if not readings:
        return _no_manifest_outcome(root, protocol)
    measured = [r for r in readings if r.verdict == _DISCHARGED]
    unmeasured = [r for r in readings if r.verdict == _UNEVALUATED]
    nothing = [r.path for r in readings if r.verdict == _NO_OBLIGATIONS]
    stale = [r.path for r in measured if r.stale]
    evidence = _outcome.evidence(
        "files",
        evaluated=len(measured),
        discharged=len(measured),
        subjects=[r.path for r in measured],
        unevaluated=[r.path for r in unmeasured],
        witness={"stale": stale, _NO_OBLIGATIONS: nothing},
    )
    if measured:
        detail = f"{len(measured)} manifest(s) measured, {len(stale)} stale"
        if unmeasured:
            detail += f"; {len(unmeasured)} not measured"
        out = _outcome.make(
            _MANIFEST_TOOL, _outcome.PASS, detail=detail, evidence_=evidence
        )
    elif not unmeasured:
        out = _outcome.make(
            _MANIFEST_TOOL,
            _outcome.VACUOUS,
            reason="no_obligations",
            detail=f"{len(nothing)} manifest(s) record nothing to measure",
            evidence_=evidence,
        )
    else:
        out = _outcome.make(
            _MANIFEST_TOOL,
            _outcome.ERROR,
            reason="environment_missing",
            detail=unmeasured[0].cause,
            evidence_=evidence,
        )
    return _validated(out)


# ---------------------------------------------------------------------------
# MCP tool registration
# ---------------------------------------------------------------------------


def register_extraction_tools(mcp: Any, ctx: Any) -> None:
    """Register ivy_extract_requirements and ivy_manifest on *mcp*."""

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_extract_requirements(
        rfc_text: str = "",
        mode: Literal["structured", "manifest"] = "structured",
        rfc_name: str = "",
        protocol: str = "",
        base_section: str = "",
        rfc_source: str = "",
        sections: str = "",
    ) -> dict:
        """Parses RFC text to extract MUST/SHOULD/MAY requirements.

        Modes:
        - structured: parsed requirement objects -> {requirements: [{id, keyword, text, section, level}], count, total, by_level}
        - manifest: YAML manifest ready for traceability tools -> {yaml: str, rfc_name, requirement_count}

        It writes nothing: save a manifest's YAML in the protocol directory for ivy_coverage to read it. Provide rfc_text directly or use rfc_source to fetch automatically.

        Args:
            rfc_text: Raw RFC text to parse for normative requirements.
                Can be empty when rfc_source is provided.
            mode: Output format.
                - "structured": Extracted requirements as JSON with id,
                  keyword, text, section, level, and by_level counts
                  (default).
                - "manifest": YAML requirements manifest ready for
                  traceability tools. Requires rfc_name.
            rfc_name: RFC identifier (e.g., "RFC9000"). Required for
                mode="manifest".
            protocol: Protocol name for layer inference (e.g., "quic").
                Used by mode="manifest" for suggested path.
            base_section: Default section prefix (e.g., "4"). Used by
                mode="manifest" for requirement IDs.
            rfc_source: RFC source to fetch text from. Accepts:
                - RFC number: "RFC9000" or "9000"
                - Internet draft: "draft-ietf-quic-transport-34"
                - Local file path: "/path/to/rfc.txt"
                - Direct URL: "https://example.com/rfc.txt"
                When provided, fetches text automatically (rfc_text ignored).
            sections: Comma-separated section numbers to extract from
                (e.g., "4,5,7.1"). Only used with rfc_source.
        """
        logger.debug(
            "[ivy_extract_requirements] workspace=%s, args=%r",
            ctx.root,
            {
                "mode": mode,
                "rfc_name": rfc_name,
                "protocol": protocol,
                "rfc_source": rfc_source,
                "sections": sections,
                "rfc_text_len": len(rfc_text),
            },
        )
        _tc = ToolTraceContext(
            "ivy_extract_requirements",
            {
                "mode": mode,
                "rfc_name": rfc_name,
                "rfc_source": rfc_source,
                "rfc_text_len": len(rfc_text),
            },
        )

        # protocol only feeds mode="manifest"'s suggested_path, but it is a path
        # component wherever it is given.
        if protocol:
            refusal = validated_identifier_or_error("protocol", protocol)
            if refusal is not None:
                return _tc.finish(refusal)

        fetch_result = None
        # If rfc_source is provided, fetch and optionally filter by section
        if rfc_source:
            if ctx.rfc_service is None:
                return _tc.finish(error_response("RFC service not initialized."))
            try:
                from ivy_lsp.core.rfc.parser import get_section_text

                fetch_result = await ctx.rfc_service.fetch_source(rfc_source)
                parsed = parse_rfc_text(fetch_result.text)

                # Auto-detect rfc_name if not provided
                if not rfc_name and parsed.rfc_number:
                    rfc_name = f"RFC{parsed.rfc_number}"

                # Filter by sections if specified
                if sections:
                    section_list = [s.strip() for s in sections.split(",") if s.strip()]
                    rfc_text = get_section_text(parsed, section_list)
                else:
                    rfc_text = fetch_result.text

            except RfcOfflineError as exc:
                return _tc.finish(rfc_offline_refusal(exc, "ivy_extract_requirements"))
            except Exception as exc:
                logger.warning(
                    "[ivy_extract_requirements] failed to fetch RFC %r: %s",
                    rfc_source,
                    exc,
                )
                return _tc.finish(error_response(f"Failed to fetch RFC: {exc}"))

        if not rfc_text:
            return _tc.finish(
                error_response("Either rfc_text or rfc_source must be provided")
            )

        if mode == "manifest":
            if not rfc_name:
                return _tc.finish(
                    error_response("rfc_name is required for mode='manifest'")
                )
            result_data = await _ivy_generate_manifest(
                rfc_name, rfc_text, protocol, base_section
            )
            # Add metadata if we fetched the source
            if fetch_result:
                import datetime

                result_data["metadata"] = {
                    "generated_at": datetime.datetime.now(
                        datetime.timezone.utc
                    ).isoformat(),
                    "generator_version": "ivy-lsp",
                    "source": fetch_result.source,
                    "content_hash": fetch_result.content_hash,
                }
            return _tc.finish(result_data)
        else:  # default: structured
            structured = await _ivy_extract_requirements_logic(
                rfc_text, rfc_name, base_section
            )
            return _tc.finish(structured)

    # --- ivy_manifest tool ---

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_manifest(
        mode: Literal["info", "validate", "staleness", "refresh"] = "info",
        protocol: str = "",
        rfc_source: str = "",
        check_online: bool = False,
    ) -> dict:
        """Manages and inspects requirement manifests for traceability.

        Modes:
        - info: manifest summary -> {manifests[], total_manifests,
          protocols_without_manifests[]}
        - validate: check each manifest's structure, and each requirement's text
          against its RFC section's text -> {results[{path, valid, warnings[],
          info[]}], all_valid}
        - staleness: check if manifests are outdated -> {reports[{path, is_stale,
          reasons[], info[], content_hash_match, obsoleted_by, updated_by}]}; a
          manifest with no metadata reads {path, status: "no_metadata", info[]}
        - refresh: re-extract requirements from RFC source -> {rfc_source,
          new_requirements_found, current_manifest_ids, by_level, source_hash}

        Use info to check manifest state before running ivy_coverage.

        Args:
            mode: Operation mode ("info", "validate", "staleness", or "refresh").
            protocol: Protocol name to filter (e.g. "quic").
            rfc_source: RFC source for refresh mode.
            check_online: Whether to check RFC editor API for
                staleness (obsolescence, updates, errata).
        """
        logger.debug(
            "[ivy_manifest] workspace=%s, args=%r",
            ctx.root,
            {"mode": mode, "protocol": protocol, "rfc_source": rfc_source},
        )
        _tc = ToolTraceContext(
            "ivy_manifest",
            {"mode": mode, "protocol": protocol, "rfc_source": rfc_source},
        )

        from ivy_lsp.core.semantic.rfc_annotations import (
            find_manifests,
            load_manifest_with_metadata,
            validate_manifest,
        )

        workspace_root = ctx.root
        all_manifests = find_manifests(workspace_root)

        # Filter by protocol if specified
        if protocol:
            prot_filter = f"protocol-testing/{protocol}/"
            all_manifests = [m for m in all_manifests if prot_filter in m]

        if mode == "info":
            summaries = []
            for mpath in all_manifests:
                result = load_manifest_with_metadata(mpath)
                # Infer protocol from path
                rel = (
                    os.path.relpath(mpath, workspace_root) if workspace_root else mpath
                )
                prot = ""
                if "protocol-testing/" in rel:
                    parts = rel.split("protocol-testing/")[1].split("/")
                    if parts:
                        prot = parts[0]
                summaries.append(
                    {
                        "path": rel,
                        "protocol": prot,
                        "requirements": len(result.requirements),
                        "has_metadata": result.metadata is not None,
                        "warnings": len(result.warnings),
                    }
                )

            # Detect protocols without manifests
            pt_dir = os.path.join(workspace_root, "protocol-testing")
            protocols_with_manifests = {
                s["protocol"] for s in summaries if s["protocol"]
            }
            protocols_without = []
            if os.path.isdir(pt_dir):
                for entry in os.listdir(pt_dir):
                    if os.path.isdir(os.path.join(pt_dir, entry)):
                        if entry not in protocols_with_manifests:
                            protocols_without.append(entry)

            return _tc.finish(
                {
                    "manifests": summaries,
                    "total_manifests": len(summaries),
                    "protocols_without_manifests": protocols_without,
                }
            )

        elif mode == "validate":
            import yaml

            from ivy_lsp.core.rfc.manifest_texts import check_requirement_texts

            results = []
            readings: list[_ManifestReading] = []
            for mpath in all_manifests:
                try:
                    with open(mpath, encoding="utf-8") as f:
                        data = yaml.safe_load(f)
                except Exception as exc:
                    # The type only: a YAML problem mark quotes the file.
                    logger.warning(
                        "[ivy_manifest] validate: failed to load %s (%s)",
                        mpath,
                        type(exc).__name__,
                    )
                    results.append(
                        {
                            "path": mpath,
                            "warnings": [f"Failed to load: {exc}"],
                            "info": [],
                            "valid": False,
                        }
                    )
                    readings.append(_ManifestReading(mpath, _REFUTED))
                    continue

                info: list[str] = []
                not_run = ""
                if isinstance(data, dict):
                    warnings = validate_manifest(data)
                    # The texts are read against their RFC here, never in
                    # validate_manifest(), which every manifest load calls.
                    reqs = data.get("requirements")
                    meta = data.get("metadata")
                    if data.get("rfc") and isinstance(reqs, dict):
                        recorded = (
                            str(meta.get("content_hash") or "")
                            if isinstance(meta, dict)
                            else ""
                        )
                        texts = await check_requirement_texts(
                            str(data["rfc"]),
                            reqs,
                            recorded,
                            rfc_service=ctx.rfc_service,
                        )
                        warnings = warnings + texts.warnings
                        info = texts.info
                        not_run = texts.not_run
                else:
                    warnings = ["Not a mapping"]
                rel = (
                    os.path.relpath(mpath, workspace_root) if workspace_root else mpath
                )
                results.append(
                    {
                        "path": rel,
                        "warnings": warnings,
                        "info": info,
                        "valid": len(warnings) == 0,
                    }
                )
                if warnings:
                    readings.append(_ManifestReading(rel, _REFUTED))
                elif not_run:
                    readings.append(_ManifestReading(rel, _UNEVALUATED, not_run))
                else:
                    readings.append(_ManifestReading(rel, _DISCHARGED))

            return _tc.finish(
                {
                    "results": results,
                    "total_manifests": len(results),
                    "all_valid": all(r.get("valid", False) for r in results),
                    "outcome": _validate_outcome(readings, workspace_root, protocol),
                }
            )

        elif mode == "staleness":
            from ivy_lsp.core.rfc.fetcher import rfc_number
            from ivy_lsp.core.rfc.staleness import check_staleness

            if ctx.rfc_service is None:
                return _tc.finish(
                    _typed(
                        error_response("RFC service not initialized."),
                        _MANIFEST_TOOL,
                        _outcome.ERROR,
                        "environment_missing",
                    )
                )

            reports = []
            stale_readings: list[_ManifestReading] = []
            for mpath in all_manifests:
                result = load_manifest_with_metadata(mpath)
                rel = (
                    os.path.relpath(mpath, workspace_root) if workspace_root else mpath
                )

                if result.metadata is None:
                    reports.append(
                        {
                            "path": rel,
                            "status": "no_metadata",
                            "info": ["No metadata section; cannot check staleness."],
                        }
                    )
                    stale_readings.append(_ManifestReading(rel, _NO_OBLIGATIONS))
                    continue

                meta = result.metadata
                rfc_num = ""
                rfc_field = ""
                # Try to extract RFC number from the rfc field
                for rpath in all_manifests:
                    if rpath == mpath:
                        try:
                            with open(rpath, encoding="utf-8") as f:
                                import yaml

                                rdata = yaml.safe_load(f)
                            rfc_field = (
                                str(rdata.get("rfc", ""))
                                if isinstance(rdata, dict)
                                else ""
                            )
                        except Exception as exc:
                            # Keep the fallback (no rfc field read); say why.
                            logger.warning(
                                "[ivy_manifest] staleness: could not read the rfc "
                                "field of %s (%s)",
                                rpath,
                                type(exc).__name__,
                            )
                        break

                # A document that is not an RFC gets no RFC Editor query.
                rfc_num = rfc_number(rfc_field) or ""

                report = await check_staleness(
                    manifest_source=meta.source,
                    manifest_hash=meta.content_hash,
                    rfc_number=rfc_num,
                    check_online=check_online,
                    rfc_service=ctx.rfc_service,
                )
                reports.append(
                    {
                        "path": rel,
                        "is_stale": report.is_stale,
                        "reasons": report.reasons,
                        "info": report.info,
                        "content_hash_match": report.content_hash_match,
                        "obsoleted_by": report.obsoleted_by,
                        "updated_by": report.updated_by,
                    }
                )
                # Something to measure: a recorded source and hash to compare,
                # or an RFC the RFC Editor was asked about.
                checkable = bool(meta.source and meta.content_hash) or bool(
                    check_online and rfc_num
                )
                if not checkable:
                    stale_readings.append(_ManifestReading(rel, _NO_OBLIGATIONS))
                elif report.content_hash_match is not None or report.record_answered:
                    stale_readings.append(
                        _ManifestReading(rel, _DISCHARGED, stale=report.is_stale)
                    )
                else:
                    cause = (
                        report.info[0]
                        if report.info
                        else f"The RFC Editor did not answer about RFC{rfc_num}"
                    )
                    stale_readings.append(_ManifestReading(rel, _UNEVALUATED, cause))

            return _tc.finish(
                {
                    "reports": reports,
                    "outcome": _staleness_outcome(
                        stale_readings, workspace_root, protocol
                    ),
                }
            )

        elif mode == "refresh":
            if not rfc_source:
                return _tc.finish(
                    error_response("rfc_source is required for mode='refresh'")
                )

            if ctx.rfc_service is None:
                return _tc.finish(error_response("RFC service not initialized."))

            # Fetch and extract new requirements
            try:
                fetch_result = await ctx.rfc_service.fetch_source(rfc_source)

                # Extract requirements from fetched text
                new_reqs = await _ivy_extract_requirements_logic(fetch_result.text)
            except RfcOfflineError as exc:
                return _tc.finish(rfc_offline_refusal(exc, "ivy_manifest"))
            except Exception as exc:
                logger.warning(
                    "[ivy_manifest] failed to fetch/parse %r: %s", rfc_source, exc
                )
                return _tc.finish(error_response(f"Failed to fetch/parse: {exc}"))

            # Load current manifest requirements
            current_ids: set[str] = set()
            for mpath in all_manifests:
                result = load_manifest_with_metadata(mpath)
                current_ids.update(result.requirements.keys())

            return _tc.finish(
                {
                    "rfc_source": rfc_source,
                    "new_requirements_found": new_reqs.get("total", 0),
                    "current_manifest_ids": len(current_ids),
                    "by_level": new_reqs.get("by_level", {}),
                    "source_hash": (fetch_result.content_hash if fetch_result else ""),
                }
            )

        return _tc.finish(error_response(f"Unknown mode '{mode}'"))
