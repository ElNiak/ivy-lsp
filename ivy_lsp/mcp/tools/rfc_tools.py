"""RFC lookup, search, and section analysis MCP tools.

With ``analyze`` and an active workspace, a section call also carries the
section's model information: its requirements as the workspace's model holds
them, read as one ``ivy_coverage`` call reads, from the parts in
:mod:`ivy_lsp.mcp.tools.model_information`.

The RFC half is always answered in this process. The model half is read on the
server a delegated ``ivy_coverage`` call would reach, asked by one sub-call
(:mod:`ivy_lsp.mcp.tools.model_half`); a call that is not sent reads it here and
says why. This process then joins the statement links, the link states and the
read-back, and cuts every list.

A client reads the reply's text, whose body is cut at ``max_result_chars``, so
the block renders first as one table. A section reply whose text leaves part of
its result out keeps the whole result, before ``max_items``, as a preserved
output in the home of the protocol the call names; the reply header's Preserved
line names it, or says why none was kept.
"""

from __future__ import annotations

import asyncio
import os
import time
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, get_args

from pydantic import Field

from ivy_lsp.core.rfc.cache import RfcCache
from ivy_lsp.core.rfc.fetcher import FetchError, UnknownSourceError, rfc_number
from ivy_lsp.core.rfc.service import RfcOfflineError
from ivy_lsp.core.semantic.nodes import RfcAnnotation
from ivy_lsp.core.semantic.readback import readbacks_version
from ivy_lsp.core.workspace.context import stored_index_dir
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.linked_folders import (
    linked_protocol_folders,
    place_in_workspace,
)
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.model_builder import LIGHT_BUILD
from ivy_lsp.mcp.tools import (
    body_is_cut,
    error_response,
    facts_once,
    invalid_argument,
    model_half,
    preserved,
    recovery,
    safe_tool,
    whole_result,
)
from ivy_lsp.mcp.tools._helpers import (
    _typed,
    deep_index_ended_early,
    excluded_folders,
    get_model_or_error,
    least_or_error,
    read_manifests,
    read_req_graph,
    read_scope,
    req_graph_state,
    resolve_effective_protocol,
    rfc_fetch_refusal,
    rfc_offline_refusal,
)
from ivy_lsp.mcp.tools.formatters import format_tool_body
from ivy_lsp.mcp.tools.model_information import (
    cut_items,
    cut_records,
    join_records,
    link_states,
    requirement_records,
    section_requirements,
    statement_links,
    unlisted_lines,
)
from ivy_lsp.mcp.tools.readback import read_readbacks
from ivy_lsp.mcp.tools.traceability import (
    _analysed_reading,
    _index_freshness,
    _model_state,
)
from ivy_lsp.mcp.tools.workflow_state import home_refusal
from ivy_lsp.mcp.tools.workspace import _roles_note

logger = get_logger(__name__)

#: The model information's ``graph`` when a Language Server read the model half.
LANGUAGE_SERVER = "language_server"

#: The most items each model information list carries by default.
DEFAULT_MAX_ITEMS = 4

#: Seconds of ``ivy_rfc``'s budget kept, after the model half returns, for the
#: join, the render and the keeping.
JOIN_RESERVE_S = 3.0

#: Seconds between the host's deadline and the end of this process's wait, so
#: the host's late answer arrives before this process stops waiting.
HOST_MARGIN_S = 1.0

#: The shortest wait a model-half sub-call is given.
MIN_WAIT_S = 1.0


_TOOL = "ivy_rfc"

#: What ``number`` takes, as a refusal says it.
_NUMBER_TAKES = (
    "an RFC number, such as 9000 or RFC9000, a draft's name, or the name of a "
    "text in the local RFC folder"
)
#: The same for the RFC Editor's record, which only an RFC has.
_RECORD_NUMBER_TAKES = "an RFC number, such as 9000 or RFC9000, for format='metadata'"


def _iso_utc(epoch_seconds: float) -> str:
    """Write a stored time as ISO 8601 in UTC, to the second."""
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).isoformat(
        timespec="seconds"
    )


def _number_refusal(number: str, format: str) -> dict | None:
    """Refuse a ``number`` that can name no document, or None when it can.

    A user may keep a text under any name in the local RFC folder, so a name of
    no other form is refused only once the RFC service holds no such text. The
    RFC Editor keeps a metadata record for an RFC only.
    """
    takes = _RECORD_NUMBER_TAKES if format == "metadata" else _NUMBER_TAKES
    try:
        RfcCache.normalize_id(number)
    except ValueError as exc:
        return invalid_argument(_TOOL, f"Invalid 'number': {exc}. It takes {takes}.")
    if format == "metadata" and rfc_number(number) is None:
        return invalid_argument(
            _TOOL, f"Invalid 'number': {number!r}. It takes {takes}."
        )
    return None


def _fetch_refusal(exc: Exception, number: str) -> dict:
    """The refusal of an RFC text that could not be had, typed by its cause."""
    return rfc_fetch_refusal(
        exc, _TOOL, f"Failed to fetch RFC {number}: {exc}", "number", _NUMBER_TAKES
    )


async def _rfc_get_impl(number: str, format: str, ctx: Any) -> dict:
    if format not in ("full", "metadata", "sections"):
        return invalid_argument(
            _TOOL, f"Invalid 'format' {format!r}. Valid: full, metadata, sections."
        )
    refusal = _number_refusal(number, format)
    if refusal is not None:
        return refusal

    if ctx.rfc_service is None:
        return error_response("RFC service not initialized.")

    if format == "metadata":
        try:
            doc = await ctx.rfc_service.get_rfc_metadata(number)
        except RfcOfflineError as exc:
            return rfc_offline_refusal(exc, "ivy_rfc")
        except UnknownSourceError as exc:
            return invalid_argument(
                _TOOL,
                f"RFC {number} metadata unavailable: {exc}. 'number' takes "
                f"{_RECORD_NUMBER_TAKES}.",
            )
        except FetchError as exc:
            return _typed(
                error_response(f"RFC {number} metadata unavailable: {exc}"),
                "ivy_rfc",
                _outcome.ERROR,
                "environment_missing",
            )
        except Exception as exc:
            logger.warning("RFC metadata lookup failed for %s", number, exc_info=True)
            return error_response(f"Failed to fetch RFC {number}: {exc}")
        meta = doc.metadata
        return {
            "status": "ok",
            "number": doc.number,
            "title": doc.title,
            "format": "metadata",
            "record_fetched_at": _iso_utc(doc.record_fetched_at),
            "metadata": {
                "authors": meta.authors,
                "date": meta.date,
                "status": meta.status,
                "obsoletes": meta.obsoletes,
                "updates": meta.updates,
            },
        }

    try:
        doc = await ctx.rfc_service.get_rfc(number, format=format)
    except RfcOfflineError as exc:
        return rfc_offline_refusal(exc, "ivy_rfc")
    except Exception as exc:
        logger.warning("RFC fetch failed for %s", number, exc_info=True)
        return _fetch_refusal(exc, number)

    result: dict[str, Any] = {
        "status": "ok",
        "number": doc.number,
        "title": doc.title,
        "format": format,
    }

    if format == "sections":
        result["sections"] = [
            {"number": s.number, "title": s.title} for s in doc.sections
        ]
    else:
        result["sections"] = [
            {
                "number": s.number,
                "title": s.title,
                "text": s.text,
            }
            for s in doc.sections
        ]

    return result


async def _rfc_search_impl(query: str, limit: int, ctx: Any) -> dict:
    if ctx.rfc_service is None:
        return error_response("RFC service not initialized.")

    try:
        results = await ctx.rfc_service.search(query, limit=limit)
    except RfcOfflineError as exc:
        return rfc_offline_refusal(exc, "ivy_rfc")
    except FetchError as exc:
        logger.warning("RFC search failed for %r: %s", query, exc)
        return _typed(
            error_response(f"Search failed: {exc}"),
            _TOOL,
            _outcome.ERROR,
            "environment_missing",
        )
    except Exception as exc:
        logger.warning("RFC search failed for %r", query, exc_info=True)
        return error_response(f"Search failed: {exc}")

    return {
        "status": "ok",
        "query": query,
        "count": len(results),
        "results": [
            {
                "number": r.number,
                "title": r.title,
                "date": r.date,
                "status": r.status,
                "abstract": r.abstract,
            }
            for r in results
        ],
    }


def _active_selection(ctx: Any) -> Any | None:
    """The context's active workspace when one is set, else ``None``."""
    ws = getattr(ctx, "active_workspace", None)
    return ws if ws is not None and ws.is_set() else None


def _selection(ws: Any) -> dict:
    """The selection the block was read for, as ``ivy_workspace(get)`` writes it."""
    roles = [t[len("role:") :] for t in ws.active_tests if t.startswith("role:")]
    return {
        "active_group": ws.active_group,
        "active_tests": ws.active_tests,
        "granularity": ws.granularity,
        "roles": _roles_note(roles) if roles else "",
    }


def _group_folders(ctx: Any, ws: Any) -> list[str]:
    """The folders under ``protocol-testing/`` that hold the active group's files.

    A file is the group's when the include resolver places it in one of the
    group's layers; the group's include paths are never counted.
    """
    resolver = getattr(ctx, "include_resolver", None)
    file_to_layer = getattr(resolver, "file_to_layer", None) or {}
    root = os.path.realpath(ctx.root)
    links = linked_protocol_folders(root)
    folders = set()
    for path, layer in file_to_layer.items():
        if layer not in ws.active_layers:
            continue
        parts = place_in_workspace(os.path.realpath(path), root, links).split(os.sep)
        if len(parts) > 2 and parts[0] == "protocol-testing":
            folders.add(parts[1])
    return sorted(folders)


def _reading(ctx: Any, ws: Any) -> tuple[str | None, str | None] | str:
    """The ``ivy_coverage`` call the block reads for *ws*, or why it reads none.

    A one-test workspace reads as ``ivy_coverage(relative_path=<the test>)``,
    its protocol inferred as coverage infers it; a group or a role pair reads
    as ``ivy_coverage(protocol=<folder>)``, the one folder its files lie under.

    Returns:
        ``(relative_path, protocol)``, or the warning of a workspace shape the
        block does not read: several test files, or a group over several
        protocol folders.
    """
    if ws.granularity == "test":
        tests = [t for t in ws.active_tests if not t.startswith("role:")]
        if len(tests) != 1:
            return (
                "The model information is withheld: the active workspace holds "
                f"{len(tests)} test files, and it reads one."
            )
        path = tests[0]
        return path, resolve_effective_protocol(ctx, None, path)
    folders = _group_folders(ctx, ws)
    if len(folders) != 1:
        return (
            "The model information is withheld: the active group's files lie under "
            f"{len(folders)} protocol folders ({', '.join(folders)}), and it reads one."
        )
    return None, folders[0]


def _index_dir(ctx: Any, protocol: str | None) -> str | None:
    """The protocol's stored index directory, or ``None`` when none answers.

    Found from the workspace layout, not the loaded copy: a delegated answer reads
    it too, and a delegated call never loads the copy.
    """
    if not protocol:
        return None
    return stored_index_dir(ctx.root, protocol)


def _manifest_requirements(ctx: Any, protocol: str | None) -> tuple[list, list[str]]:
    """Every requirement *protocol*'s manifests list at call time, in full.

    With them, a warning per folder that could not be searched for manifests, per
    manifest that could not be read and per manifest with entries left out.
    """
    if not protocol:
        return [], []
    found = read_manifests(ctx.root, protocol, exclude_paths=excluded_folders(ctx))
    return found.requirements, found.warnings


async def _read_model_half(
    ctx: Any,
    rfc: str,
    section: str,
    *,
    reading: tuple[str | None, str | None],
    requirements: list,
    reason: str,
) -> tuple[dict | None, list[str]]:
    """Read the section's model half on this server, every list whole.

    What a host returns for a delegator's sub-call, and what the MCP process
    reads when the sub-call is not sent: the section's requirements as coverage
    rows with their lines' facts and test entry points, the unlisted lines, and
    the reading's state. Nothing is joined or cut here.

    Args:
        ctx: This server's tool context.
        rfc: The section's RFC as the document names it.
        section: The section's number.
        reading: ``(relative_path, protocol)``, the ``ivy_coverage`` call the
            block reads for the selection (:func:`_reading`).
        requirements: Every requirement the protocol's manifests list.
        reason: Why the MCP process reads the model half, which the warning
            of a test workspace on the light build names; ``""`` on a host.

    Returns:
        ``(half, warnings)``: the model half, or ``None`` when it is withheld
        or left out, with a warning saying why.
    """
    relative_path, protocol = reading
    # The refusal's own payload is coverage's answer; the block is left out instead.
    model, _refusal = await get_model_or_error(ctx, "ivy_rfc")
    if model is None:
        state = ctx.get_model_status().get("state")
        return None, [
            "The model information is left out: the semantic model is not "
            f"ready ({state})."
        ]
    model_state = _model_state(ctx)
    # Read on both sides of the graph: a Re-index that starts after it opens a
    # window of its own, and a run still going before it may end early after. A
    # Re-index that starts and reads every file in between leaves the note standing
    # though it is out of date: a note too many is the safer error.
    ended_early = deep_index_ended_early(ctx)
    graph, status = await read_req_graph(ctx)
    if graph is None:
        return None, [
            "The model information is left out: the requirement graph is not "
            f"ready ({req_graph_state(status)})."
        ]
    if relative_path is not None and graph.built_from == LIGHT_BUILD:
        return None, [
            "The model information is withheld: a test workspace is read "
            "through its test scope, and the MCP process's light build holds "
            f"none ({reason})"
        ]
    read = await read_scope(relative_path, ctx=ctx, tool="ivy_rfc", protocol=protocol)
    if isinstance(read, dict):
        refusal = read.get("message") or read.get("error") or "the reading is refused"
        return None, [f"The model information is withheld: {refusal}"]

    # The record before the annotations, as coverage reads them: a file the
    # record names analysed already has its tags in a snapshot taken after.
    analysed, advice = _analysed_reading(ctx, read)
    annotations = read.keep(model.get_nodes_by_type(RfcAnnotation))
    half = {
        "graph": graph.built_from,
        "skipped_protocols": list(graph.skipped_protocols),
        "scope_reading": read.reading,
        "analysed": analysed,
        "index_freshness": _index_freshness(ctx, protocol),
        "model_state": model_state,
        "requirements": requirement_records(
            requirements, rfc, section, annotations, graph
        ),
        "unlisted": unlisted_lines(requirements, rfc, section, annotations, graph),
    }
    # A test's reading is its test scope, and each requirement's tests are read
    # from the test scopes: a deep index that ended early left some files unread.
    ended_early = ended_early or deep_index_ended_early(ctx)
    if ended_early is not None and (
        read.reading["read_as"] == "test_scope" or half["requirements"]
    ):
        half["deep_index_ended_early"] = ended_early
    return half, [advice] if advice else []


def _joined(
    half: dict,
    where: dict,
    ws: Any,
    *,
    requirements: list,
    rfc: str,
    section: str,
    statements: list[str],
    read_back: set[str] | None,
    max_items: int,
) -> tuple[dict, dict, list]:
    """The block, joined and cut in the MCP process, from a model half read anywhere.

    Each statement's links and each requirement's link state are read against
    the manifests' full texts, here; the read-back from this process's stored
    indexes, per requirement, since a Language Server reads none.

    Args:
        half: :func:`_read_model_half`'s half, from a host or from here.
        where: ``route``, ``reason``, ``graph`` and ``skipped_protocols``.
        ws: The session's selection.
        requirements: Every requirement the protocol's manifests list, read here.
        rfc: The section's RFC.
        section: The section's number.
        statements: The section's normative statements' texts, in order.
        read_back: The requirement ids some current read-back names, or ``None``
            when no stored index answers.
        max_items: The most items each list carries; 0 or less lists all.

    Returns:
        ``(block, whole, links)``: *whole* is the block with every list uncut.
    """
    listed = section_requirements(requirements, rfc, section)
    links = statement_links(statements, listed)
    records = join_records(
        half["requirements"],
        read_back=read_back,
        link_states=link_states(listed, links),
    )
    lines = half["unlisted"]
    block = {
        **where,
        "scope_reading": half["scope_reading"],
        "selection": _selection(ws),
        "analysed": half["analysed"],
        "index_freshness": half["index_freshness"],
        "model_state": half["model_state"],
        "requirements": cut_records(records, max_items),
        "unlisted": cut_items(lines, max_items),
        "unlisted_total": len(lines),
    }
    if "deep_index_ended_early" in half:
        block["deep_index_ended_early"] = half["deep_index_ended_early"]
    whole = {**block, "requirements": records, "unlisted": lines}
    return block, whole, links


def _model_half_wait(started: float) -> tuple[float, float]:
    """The sub-call's wait and the host's deadline, inside ``ivy_rfc``'s budget.

    The wait leaves the handshake's bound and the join's reserve of what
    remains since *started*; the host's deadline ends a margin before the wait,
    so the host's own late answer arrives first.

    Args:
        started: ``time.monotonic()`` when the section call started.

    Returns:
        ``(wait, host_deadline)`` in seconds.
    """
    cfg = get_config()
    remaining = cfg.effective_tool_timeout("ivy_rfc") - (time.monotonic() - started)
    wait = max(remaining - cfg.sidecar_handshake_timeout - JOIN_RESERVE_S, MIN_WAIT_S)
    return wait, max(wait - HOST_MARGIN_S, wait / 2)


async def _model_information(
    ctx: Any,
    ws: Any,
    rfc: str,
    section: str,
    statements: list[str],
    max_items: int,
    *,
    started: float,
) -> tuple[dict | None, dict | None, list, list[str], bool]:
    """Read the section's model information for *ws*.

    The shapes the block does not read are withheld before any route is
    chosen. The model half is then asked of the server ``ivy_coverage``'s rule
    picks; a call not sent, or answered by a host with no model half, is read
    here and says why. A model half not back in time, or lost, withholds the
    block, never read again in this call; the host may still be reading it, unless it
    has ended.

    Args:
        ctx: The tool context.
        ws: The active workspace.
        rfc: The section's RFC as the document names it.
        section: The section's number.
        statements: The section's normative statements' texts, in order.
        max_items: The most items each list carries; 0 or less lists all.
        started: ``time.monotonic()`` when the section call started.

    Returns:
        ``(block, whole, links, warnings, pending)``: the block, or ``None``
        when it is withheld or left out; the same block with every list whole
        (``None`` when the block is absent); each
        statement's links, ``None`` each when the block is absent; the reply's
        warnings, one saying why a block is absent; and whether the block is
        withheld because its host did not answer in time or its answer was lost.
    """
    absent = [None] * len(statements)
    reading = _reading(ctx, ws)
    if isinstance(reading, str):
        return None, None, absent, [reading], False
    protocol = reading[1]
    requirements, not_read = _manifest_requirements(ctx, protocol)

    wait, host_deadline = _model_half_wait(started)
    answer = await model_half.ask(
        ctx, ws, rfc, section, wait=wait, host_deadline=host_deadline
    )
    warnings = [*not_read, *answer.warnings]
    withheld = answer.withheld_warning()
    if withheld is not None:
        return None, None, absent, [*warnings, withheld], True
    delegated = answer.returned
    reason = "" if delegated else answer.reason or ""
    if delegated:
        half = answer.half
    else:
        half, own = await _read_model_half(
            ctx,
            rfc,
            section,
            reading=reading,
            requirements=requirements,
            reason=reason,
        )
        warnings = [*own, *warnings]
    if half is None:
        return None, None, absent, warnings, False
    where: dict[str, Any] = {
        "route": answer.route if delegated else "local",
        "reason": reason,
        "graph": LANGUAGE_SERVER if delegated else half["graph"],
        "skipped_protocols": [] if delegated else half["skipped_protocols"],
    }
    read_back = None
    index_dir = _index_dir(ctx, protocol)
    if index_dir is not None:
        # Before they are read: a read-back stored meanwhile voids a kept reply.
        recovery.note_stamp({index_dir: readbacks_version(index_dir)})
        readbacks, sources_not_read = await asyncio.to_thread(
            read_readbacks, index_dir, ctx.root, protocol, excluded_folders(ctx)
        )
        read_back = readbacks.req_ids
        warnings += sources_not_read
    block, whole, links = _joined(
        half,
        where,
        ws,
        requirements=requirements,
        rfc=rfc,
        section=section,
        statements=statements,
        read_back=read_back,
        max_items=max_items,
    )
    return block, whole, links, warnings, False


async def _model_half_impl(number: str, section: str, ctx: Any, marker: dict) -> dict:
    """Answer a delegator's model-half request, as its host.

    The half is read for the selection the request was sent with, not this
    server's own, every list whole, and never joined, cut or kept here. A
    reading that outlasts the request's deadline answers late.

    Args:
        number: The section's RFC.
        section: The section's number.
        ctx: This server's tool context.
        marker: The request's :data:`model_half.META_KEY` entry.

    Returns:
        ``{"model_half": <half or None>, "model_half_warnings": [...]}``, or
        the late answer.
    """
    ws = model_half.selection_of(marker)
    if ws is None or not ws.is_set():
        return error_response(
            "The model half's request names no workspace selection this server "
            "can read."
        )
    deadline = model_half.deadline_of(marker) or get_config().effective_tool_timeout(
        "ivy_rfc"
    )

    async def read() -> tuple[dict | None, list[str]]:
        reading = _reading(ctx, ws)
        if isinstance(reading, str):
            return None, [reading]
        return await _read_model_half(
            ctx,
            number,
            section,
            reading=reading,
            # The server that asked says itself what could not be read.
            requirements=_manifest_requirements(ctx, reading[1])[0],
            reason="",
        )

    try:
        half, warnings = await asyncio.wait_for(read(), timeout=deadline)
    except asyncio.TimeoutError:
        return model_half.late(deadline)
    return {
        "status": "ok",
        model_half.HALF_KEY: half,
        model_half.WARNINGS_KEY: warnings,
    }


def _leaves_out(result: dict) -> bool:
    """Whether the text a client receives leaves part of *result* out.

    The table shows no requirement's manifest facts and no line's facts, so a
    block that lists any requirement or unlisted line always leaves something
    out; otherwise the body cut decides, on the body this reply renders. A raw
    JSON reply is the whole dict, uncut.
    """
    if get_config().raw_json:
        return False
    block = result.get("model_information")
    if block is not None and (block["requirements"] or block["unlisted_total"]):
        return True
    return body_is_cut(format_tool_body("ivy_rfc", result))


def _keep_whole_result(
    result: dict, ctx: Any, protocol: str | None, whole: dict | None
) -> None:
    """Keep the whole result in *protocol*'s preserved-output store, as coverage does.

    The whole result is *result* with its block's lists uncut (*whole*), kept
    as indented sorted-key JSON (:func:`whole_result.document`) before the
    pointer is set, so equal results are equal bytes. With no protocol named,
    nothing is kept here and ``preserved_output`` says why; the caller then
    remembers the whole block for the reply's Session-folder copy.
    """
    uncut = result if whole is None else {**result, "model_information": whole}
    preserved.keep_tool_output(result, ctx, protocol, whole_result.document(uncut))


async def _rfc_section_impl(
    number: str,
    section: str,
    analyze: bool,
    ctx: Any,
    *,
    max_items: int = DEFAULT_MAX_ITEMS,
    protocol: str | None = None,
) -> dict:
    # The model half's wait is measured from here, inside the call's budget.
    started = time.monotonic()
    if ctx.rfc_service is None:
        return error_response("RFC service not initialized.")

    try:
        doc = await ctx.rfc_service.get_rfc(number, format="full")
    except RfcOfflineError as exc:
        return rfc_offline_refusal(exc, "ivy_rfc")
    except Exception as exc:
        logger.warning("RFC section fetch failed for %s", number, exc_info=True)
        return _fetch_refusal(exc, number)

    sec = next((s for s in doc.sections if s.number == section), None)
    if sec is None:
        return invalid_argument(_TOOL, f"Section {section} not found in RFC {number}.")

    result: dict[str, Any] = {
        "status": "ok",
        "rfc": doc.number,
        "section": sec.number,
        "title": sec.title,
        "text": sec.text,
    }

    if analyze:
        stmts = ctx.rfc_service.extract_normative_statements(sec, rfc=doc.number)
        refs = ctx.rfc_service.extract_cross_references(sec)

        result["normative_statements"] = [
            {
                "keyword": s.keyword,
                "text": s.text,
                "tag": s.tag,
            }
            for s in stmts
        ]
        result["cross_references"] = [
            {
                "target_rfc": r.target_rfc,
                "target_section": r.target_section,
                "context": r.context,
            }
            for r in refs
        ]
        ws = _active_selection(ctx)
        if ws is not None:
            block, whole, links, warnings, pending = await _model_information(
                ctx,
                ws,
                doc.number,
                sec.number,
                [s.text for s in stmts],
                max_items,
                started=started,
            )
            for entry, ids in zip(result["normative_statements"], links):
                entry["links"] = ids
            if block is not None:
                result["model_information"] = block
            if warnings:
                result["warnings"] = warnings
            result["outcome"] = _outcome.compute_rfc_section_outcome(
                result, model_half_pending=pending
            )
            # Shaped before the keep, so the kept whole states each fact once
            # as the reply does.
            facts_once.shape("ivy_rfc", result)
            if _leaves_out(result):
                _keep_whole_result(result, ctx, protocol, whole)
                if not protocol and whole is not None:
                    # No preserved store names it: the reply's whole result
                    # goes to the Session folder.
                    whole_result.remember_uncut(result, "model_information", whole)

    return result


_RfcMode = Literal["get", "search", "section"]


def register_rfc_tools(mcp: Any, ctx: Any) -> None:
    """Register RFC MCP tools."""

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_rfc(
        mode: Annotated[
            _RfcMode,
            Field(description='Operation mode — "get", "search", or "section".'),
        ] = "get",
        number: Annotated[
            str | None,
            Field(
                description='RFC number (e.g. "4271", "rfc9000"), a draft name, or '
                "the name of a text in the local RFC folder. Required for get and "
                "section."
            ),
        ] = None,
        query: Annotated[
            str | None,
            Field(
                description='Search terms (e.g. "BGP path attributes"). Required '
                "for search."
            ),
        ] = None,
        format: Annotated[
            Literal["full", "metadata", "sections"],
            Field(description='For get mode — "full", "metadata", or "sections".'),
        ] = "full",
        section: Annotated[
            str | None,
            Field(
                description='Section number (e.g. "6.2"), or an appendix id (e.g. '
                '"A.1"). Required for section mode.'
            ),
        ] = None,
        analyze: Annotated[
            bool,
            Field(
                description="For section mode — include normative statements and "
                "cross-references, and, with an active workspace, the model "
                "information."
            ),
        ] = True,
        limit: Annotated[
            int,
            Field(description="For search mode — maximum number of results."),
        ] = 10,
        max_items: Annotated[
            int,
            Field(
                description="Section mode: the most items each model_information "
                "list carries (a requirement's assertions and tests, the block's "
                "unlisted); default 4, 0 disables this cut; requirements and "
                "normative_statements are never cut."
            ),
        ] = DEFAULT_MAX_ITEMS,
        protocol: Annotated[
            str | None,
            Field(
                description="Section mode, with an active workspace: the protocol "
                "whose preserved-output store keeps this reply's whole result when "
                "its text leaves part of it out (the reply header's Preserved line "
                "names the file). It selects no manifests and no reading; omitted, "
                "nothing is kept and the Preserved line says why."
            ),
        ] = None,
    ) -> dict:
        """Retrieves, searches, and extracts RFC documents.

        Modes:
        - get: fetch full RFC by number → {number, title, sections: [{number, title, \
text}]}
        - get with format="metadata": the RFC Editor record → {number, title, \
record_fetched_at, metadata: {authors, date, status, obsoletes, updates}}; \
record_fetched_at says when the record was fetched (ISO 8601, UTC), because its status \
can change after publication; ERROR environment_missing when the fetch fails
        - search: keyword search via IETF Datatracker → {results: [{number, title, \
date, status, abstract}], count} (ERROR if it fails)
        - section: extract one section with optional normative analysis → {rfc, \
section, title, text, normative_statements?: [{keyword, text, tag, links?}], \
model_information?}

        A section's text, in get and section modes, and its normative statements are \
cleaned: page furniture is stripped and line-end splits are rejoined.

        Model information: with analyze and an active workspace, section mode adds \
model_information, the section's requirements as the workspace's model holds them, \
read as one ivy_coverage call reads, on the server it reaches: each requirement as \
coverage's matrix row, plus its lines' kind, declaration and code, its test entry \
points and read-back; and tagged lines whose tag names the section but no requirement \
the manifests list (unlisted). Each statement's links names the requirements it links \
to. Lists are cut at max_items; assertions_total, tests_total and unlisted_total give \
the full counts. While the workspace's files are still analysed, or that server does \
not answer in time, it answers INCOMPLETE with the RFC half whole.

        Use search to find RFC numbers, then get or section for content.

        RFC offline mode: nothing is fetched from the network. get and section serve \
an RFC already in the cache, whatever its age; an RFC that is not cached, and every \
search, returns ERROR environment_missing.
        """
        # A reply that reads no read-back is dated by the workspace alone.
        recovery.note_stamp({})
        if mode == "get":
            if number is None:
                return invalid_argument(_TOOL, "'number' is required for mode='get'.")
            return await _rfc_get_impl(number, format, ctx)

        if mode == "search":
            if query is None or not query.strip():
                return invalid_argument(_TOOL, "'query' is required for mode='search'.")
            refusal = least_or_error("limit", limit, _TOOL, 1)
            if refusal is not None:
                return refusal
            return await _rfc_search_impl(query, limit, ctx)

        if mode == "section":
            if number is None:
                return invalid_argument(
                    _TOOL, "'number' is required for mode='section'."
                )
            if section is None or not section.strip():
                return invalid_argument(
                    _TOOL, "'section' is required for mode='section'."
                )
            marker = model_half.asked()
            if marker is not None:
                # A delegator's sub-call: this server is the model half's host.
                return await _model_half_impl(number, section, ctx, marker)
            refusal = _number_refusal(number, "full")
            if refusal is None and protocol:
                refusal = home_refusal(ctx, protocol, _TOOL)
            if refusal is not None:
                return refusal
            return await _rfc_section_impl(
                number, section, analyze, ctx, max_items=max_items, protocol=protocol
            )

        return invalid_argument(
            _TOOL, f"Unknown mode '{mode}'. Valid: {', '.join(get_args(_RfcMode))}."
        )

    recovery.register(
        getattr(ivy_rfc, "__wrapped__", ivy_rfc),
        is_fresh=lambda noted: noted
        == {path: readbacks_version(path) for path in noted},
        workspace=True,
    )
