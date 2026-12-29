"""Requirement extraction and manifest tool handlers.

Extracted from traceability.py to keep that module focused on coverage
analysis (ivy_coverage dispatcher and sub-functions).

Tools registered here:
- ivy_extract_requirements  – parse RFC text for MUST/SHOULD/MAY requirements
- ivy_manifest              – discover, validate, and refresh requirement manifests
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal, get_args

from ivy_lsp.core.rfc.analyzer import RfcAnalyzer
from ivy_lsp.core.rfc.parser import RfcSection
from ivy_lsp.core.rfc.service import RfcOfflineError, RfcService
from ivy_lsp.core.semantic.rfc_annotations import ManifestLoadResult, canonical_level
from ivy_lsp.infra.observability import ToolTraceContext, get_logger
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import error_response, invalid_argument, safe_tool
from ivy_lsp.mcp.tools._helpers import (
    _typed,
    excluded_folders,
    folder_not_searched,
    found_manifests,
    listed_protocol,
    manifest_fault,
    protocol_folder,
    rfc_fetch_refusal,
    rfc_offline_refusal,
    unread_folder_notes,
    validated_identifier_or_error,
    why_unread,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Extraction / manifest logic (no ctx dependency)
# ---------------------------------------------------------------------------


def _sections_for_text(rfc_text: str, base_section: str) -> list[RfcSection]:
    """Resolve real RFC sections from *rfc_text*.

    Falls back to a single synthetic section (keyed on *base_section*) when
    no section headers can be detected -- e.g. a bare snippet with no
    "N.  Title" structure.
    """
    parsed = RfcService.parse_text(rfc_text)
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
                    "level": canonical_level(stmt.keyword),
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
        manifest_lines.append("    layer: ''")
        manifest_lines.append("    testable: true")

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
_EXTRACT_TOOL = "ivy_extract_requirements"

#: What ``rfc_source`` takes, as a refusal says it.
_SOURCE_TAKES = "an RFC number, a draft's name, a URL or a local file path"
_REFUTED = "refuted"
_DISCHARGED = "discharged"
_UNEVALUATED = "unevaluated"
_NO_OBLIGATIONS = _outcome.WITNESS_NO_OBLIGATIONS


@dataclass(frozen=True)
class _ManifestReading:
    """What one call read of a matched manifest or a closed folder, for its outcome.

    Attributes:
        path: The manifest as its result or report names it, or the folder.
        verdict: ``refuted`` (validate: a warning), ``discharged`` (validate:
            every applicable check ran and found nothing; staleness: measured),
            ``unevaluated`` (a check that could not run; staleness: also a
            manifest that could not be read or holds no mapping), or
            ``no_obligations`` (staleness: the manifest records nothing to
            measure). A folder that could not be searched is ``unevaluated``.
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


def _no_manifest_outcome(ctx: Any, protocol: str) -> dict:
    """VACUOUS for a call that matched no manifest.

    A filter that names no folder directly under ``protocol-testing/`` is an
    empty scope; a known protocol, or the whole workspace, with no manifest
    has no obligations. A protocol whose folder is not searched is said to be so.
    """
    left_out = protocol and folder_not_searched(ctx, f"protocol-testing/{protocol}")
    if protocol and protocol_folder(ctx.root, protocol) is None:
        reason = "empty_scope"
        detail = f"No protocol folder protocol-testing/{protocol}/"
    elif left_out:
        reason = "no_obligations"
        detail = f"No requirements manifest is read: {left_out}"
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
    readings: list[_ManifestReading], ctx: Any, protocol: str
) -> dict:
    """Build ``ivy_manifest(mode="validate")``'s outcome, counting manifests.

    A manifest with a warning is refuted; one with no warning whose every
    applicable check ran (a document that is not an RFC has only its
    structure to check) is discharged; one with no warning whose text check
    could not run is unevaluated, never discharged.

    Args:
        readings: One reading per matched manifest, in the reply's order, then
            one per folder that could not be searched.
        ctx: The tool context.
        protocol: The call's protocol filter, or "".

    Returns:
        A validated outcome: FAIL ``check_failed`` when a manifest was refuted,
        PASS when one was discharged, ERROR ``environment_missing`` when none
        could be checked, VACUOUS when there is no reading.
    """
    if not readings:
        return _no_manifest_outcome(ctx, protocol)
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


def _load_failure(exc: Exception) -> str:
    """Why a manifest file could not be loaded."""
    return f"Failed to load: {why_unread(exc)}"


def _concerns(folder: str, root: str, protocol: str) -> bool:
    """Whether *folder* is in *protocol*'s folder, or the way to it."""
    own = f"protocol-testing/{protocol}/"
    path = os.path.join(folder, "")
    return own in path or os.path.join(root, own).startswith(path)


def _not_searched(unread: list[OSError], root: str) -> list[_ManifestReading]:
    """Read each folder that could not be searched as one unevaluated subject."""
    return [
        _ManifestReading(
            os.path.relpath(exc.filename, root),
            _UNEVALUATED,
            unread_folder_notes([exc])[0],
        )
        for exc in unread
    ]


def _load_errors(loaded: ManifestLoadResult) -> list[str]:
    """Why nothing could be read from a manifest, as a list of one; else empty.

    The file could not be read, or it holds no mapping of requirements.
    """
    fault = manifest_fault(loaded)
    return [] if fault is None else [fault]


def _staleness_outcome(
    readings: list[_ManifestReading], ctx: Any, protocol: str
) -> dict:
    """Build ``ivy_manifest(mode="staleness")``'s outcome: a report, never a FAIL.

    A manifest is measured when its content hash was compared, or the RFC
    Editor answered about its RFC; measured manifests are discharged whatever
    they say, the stale ones named in ``witness.stale``. A manifest that
    records nothing to measure is named in ``witness.no_obligations``; one
    that could not be read, holds no mapping, or whose measurement could not be
    made, is unevaluated.

    Args:
        readings: One reading per matched manifest, in the reply's order, then
            one per folder that could not be searched.
        ctx: The tool context.
        protocol: The call's protocol filter, or "".

    Returns:
        A validated outcome: PASS when a manifest was measured, VACUOUS
        ``no_obligations`` when none records anything to measure, ERROR
        ``environment_missing`` when nothing could be measured, VACUOUS when
        there is no reading.
    """
    if not readings:
        return _no_manifest_outcome(ctx, protocol)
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


_ManifestMode = Literal["info", "validate", "staleness", "refresh"]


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
        - structured: parsed requirement objects -> {requirements: [{id, keyword, \
text, section, level}], count, total, by_level}
        - manifest: YAML manifest ready for traceability tools -> {yaml: str, \
rfc_name, requirement_count}

        It writes nothing: save a manifest's YAML in the protocol directory for \
ivy_coverage to read it. Provide rfc_text directly or use rfc_source to fetch \
automatically.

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
            refusal = validated_identifier_or_error("protocol", protocol, _EXTRACT_TOOL)
            if refusal is not None:
                return _tc.finish(refusal)

        fetch_result = None
        # If rfc_source is provided, fetch and optionally filter by section
        if rfc_source:
            if ctx.rfc_service is None:
                return _tc.finish(error_response("RFC service not initialized."))
            try:
                fetch_result = await ctx.rfc_service.fetch_source(rfc_source)
                parsed = RfcService.parse_text(fetch_result.text)

                # Auto-detect rfc_name if not provided
                if not rfc_name and parsed.rfc_number:
                    rfc_name = f"RFC{parsed.rfc_number}"

                # Filter by sections if specified
                if sections:
                    section_list = [s.strip() for s in sections.split(",") if s.strip()]
                    rfc_text = RfcService.section_text(parsed, section_list)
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
                return _tc.finish(
                    rfc_fetch_refusal(
                        exc,
                        _EXTRACT_TOOL,
                        f"Failed to fetch RFC: {exc}",
                        "rfc_source",
                        _SOURCE_TAKES,
                    )
                )

        if not rfc_text:
            if fetch_result is not None and sections:
                return _tc.finish(
                    invalid_argument(
                        _EXTRACT_TOOL,
                        f"Invalid 'sections' {sections!r}: {rfc_source} has none of "
                        "them. It takes comma-separated section numbers, such as "
                        "'4,5,7.1'.",
                    )
                )
            return _tc.finish(
                invalid_argument(
                    _EXTRACT_TOOL, "Either rfc_text or rfc_source must be provided"
                )
            )

        if mode == "manifest":
            if not rfc_name:
                return _tc.finish(
                    invalid_argument(
                        _EXTRACT_TOOL, "rfc_name is required for mode='manifest'"
                    )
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
        mode: _ManifestMode = "info",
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
          manifest with no metadata reads {path, status: "no_metadata", info[]},
          one that cannot be read or holds no mapping the same, "unreadable"
        - refresh: re-extract requirements from RFC source -> {rfc_source,
          new_requirements_found, current_manifest_ids, by_level, source_hash,
          warnings[]?}; a warning names a manifest that cannot be read or
          holds no mapping, and the entries left out of the others

        Every mode adds warnings[] when a folder could not be searched for
        manifests, or the asked protocol's is excluded or skipped by its name:
        it names the folder and the cause.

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

        if protocol:
            refusal = validated_identifier_or_error(
                "protocol", protocol, _MANIFEST_TOOL
            )
            if refusal is not None:
                return _tc.finish(refusal)
            protocol = listed_protocol(ctx.root, protocol)

        from ivy_lsp.core.semantic.rfc_annotations import (
            find_manifests,
            level_notes,
            load_manifest_with_metadata,
            validate_manifest,
        )
        from ivy_lsp.core.workspace.context import protocol_directories

        workspace_root = ctx.root
        unread: list[OSError] = []
        all_manifests = find_manifests(
            workspace_root, exclude_paths=excluded_folders(ctx), unread=unread
        )
        every_unread = [exc.filename for exc in unread]
        searched_manifests = all_manifests

        # Filter by protocol if specified
        if protocol:
            prot_filter = f"protocol-testing/{protocol}/"
            all_manifests = [m for m in all_manifests if prot_filter in m]
            unread = [
                exc
                for exc in unread
                if _concerns(exc.filename, workspace_root, protocol)
            ]
        not_searched = _not_searched(unread, workspace_root)
        warned: dict[str, Any] = {}
        if not_searched:
            # One line for a closed folder that several subfolders lie below.
            warned["warnings"] = list(dict.fromkeys(r.cause for r in not_searched))
        elif protocol:
            left_out = folder_not_searched(ctx, f"protocol-testing/{protocol}")
            if left_out:
                warned["warnings"] = [left_out]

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

            # A folder that no search reads, or not whole, may hold one.
            protocols_without = [
                name
                for name in map(os.path.basename, protocol_directories(workspace_root))
                if folder_not_searched(ctx, f"protocol-testing/{name}") is None
                and not any(
                    _concerns(folder, workspace_root, name)
                    for folder in [*every_unread, *searched_manifests]
                )
            ]

            return _tc.finish(
                {
                    "manifests": summaries,
                    "total_manifests": len(summaries),
                    "protocols_without_manifests": protocols_without,
                    **warned,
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
                            "warnings": [_load_failure(exc)],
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
                    # A level synonym is information, whatever else the
                    # manifest lacks, so it is named before the text check.
                    info = level_notes(data)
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
                        info = info + texts.info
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
                    "outcome": _validate_outcome(
                        readings + not_searched, ctx, protocol
                    ),
                    **warned,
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

                load_errors = _load_errors(result)
                if load_errors:
                    reports.append(
                        {"path": rel, "status": "unreadable", "info": load_errors}
                    )
                    stale_readings.append(
                        _ManifestReading(rel, _UNEVALUATED, load_errors[0])
                    )
                    continue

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
                # A document that is not an RFC gets no RFC Editor query.
                rfc_num = rfc_number(result.rfc) or ""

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
                        stale_readings + not_searched, ctx, protocol
                    ),
                    **warned,
                }
            )

        elif mode == "refresh":
            if not rfc_source:
                return _tc.finish(
                    invalid_argument(
                        _MANIFEST_TOOL, "rfc_source is required for mode='refresh'"
                    )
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
                return _tc.finish(
                    rfc_fetch_refusal(
                        exc,
                        _MANIFEST_TOOL,
                        f"Failed to fetch/parse: {exc}",
                        "rfc_source",
                        _SOURCE_TAKES,
                    )
                )

            # Load current manifest requirements
            current = found_manifests(
                workspace_root, map(load_manifest_with_metadata, all_manifests), ()
            )
            left_out = [
                *warned.get("warnings", []),
                *(
                    f"manifest left out, {name}: {' '.join(error.split())}"
                    for name, loaded in current.loaded
                    for error in _load_errors(loaded)
                ),
                *current.entries_not_read,
            ]

            refreshed: dict[str, Any] = {
                "rfc_source": rfc_source,
                "new_requirements_found": new_reqs.get("total", 0),
                "current_manifest_ids": len({r.id for r in current.requirements}),
                "by_level": new_reqs.get("by_level", {}),
                "source_hash": (fetch_result.content_hash if fetch_result else ""),
            }
            if left_out:
                refreshed["warnings"] = left_out
            return _tc.finish(refreshed)

        return _tc.finish(
            invalid_argument(
                _MANIFEST_TOOL,
                f"Unknown mode '{mode}'. Valid: {', '.join(get_args(_ManifestMode))}.",
            )
        )
