"""ivy_readback: prepare blind auditor input, record renderings, report pairs.

The tool never judges. ``prepare`` builds the restricted input, ``record``
stores what an auditor returned, and ``report`` pairs each rendering with the
RFC sentence its witness is tagged with so a human can compare them.

``prepare`` deliberately returns the blind input as a *string* rather than a
path. The auditor's blindness rests on the dispatch carrying no file path: it
holds a ``Read`` grant, so a path would let it open the unmasked source and
read the very RFC tag the masking removed. Nothing in this module may add a
path to a ``prepare`` result.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from ivy_lsp.core.semantic.readback import (
    ReadbackRecord,
    judged_req_ids,
    load_readbacks,
    save_readbacks,
    witness_hash,
)
from ivy_lsp.core.semantic.readback_input import build_blind_input
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import error_response, inject_dispatch_key, safe_tool
from ivy_lsp.mcp.tools._helpers import (
    _typed,
    load_requirements_from_manifests,
    resolve_effective_protocol,
    wait_for_stored_index_load,
)

logger = logging.getLogger(__name__)


def prepare_readback(
    abs_path: str, line: int, formula_text: str, kind: str
) -> dict[str, Any]:
    """Blind input plus the witness key for one annotated predicate.

    Args:
        abs_path: Absolute path to the ``.ivy`` file.
        line: 0-based line index (the ``ivy_readback`` tool takes a 1-based
            line and passes it minus one). Either the comment line carrying
            the RFC tag or the code line it annotates works --
            `_annotated_code` accepts both shapes and resolves a tag comment
            to the code beneath it.
        formula_text: The predicate alone, without the keyword.
        kind: The statement keyword, e.g. ``"require"``.

    Returns:
        ``{"blind_input": str, "witness_hash": str}``. ``blind_input`` is
        empty when *line* is out of range or the annotated line has no
        attributable code -- never because the file could not be read.

    Raises:
        OSError: If *abs_path* cannot be read. An unreadable file is not the
            same as a line with nothing to describe, and `build_blind_input`
            already returns ``""`` for the latter; collapsing the two would
            send an auditor an empty witness and call it a read-back.
    """
    source = Path(abs_path).read_text(encoding="utf-8", errors="replace")
    return {
        "blind_input": build_blind_input(source, line),
        "witness_hash": witness_hash(formula_text, kind),
    }


def record_readback(
    index_dir: str,
    witness_hash: str,
    rendering: str,
    model: str,
    req_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Persist one auditor rendering under *index_dir*.

    Args:
        index_dir: The protocol's ``.ivy-index/`` directory.
        witness_hash: Key from a prior ``prepare`` call.
        rendering: The auditor's prose, verbatim.
        model: Model that produced the rendering.
        req_ids: RFC requirement ids the witness is tagged with. Without
            these the ``report`` mode has nothing to pair the rendering
            against, so a record with none is stored but never compared.

    Returns:
        ``{"recorded": str, "total": int}``.

    Raises:
        OSError: If the record cannot be written. A rendering costs a model
            call, so a failed write is never reported as a success.
    """
    records = load_readbacks(index_dir)
    records[witness_hash] = ReadbackRecord(
        witness_hash=witness_hash,
        rendering=rendering,
        model=model,
        created_at=datetime.now(timezone.utc).isoformat(),
        req_ids=list(req_ids or []),
    )
    save_readbacks(index_dir, records)
    return {"recorded": witness_hash, "total": len(records)}


def report_readbacks(index_dir: str, root: str, protocol: str | None) -> dict[str, Any]:
    """Pair every stored rendering with the RFC sentence its witness is tagged with.

    This is the comparison surface. It renders nothing and judges nothing --
    it puts the requirement text and the auditor's literal rendering side by
    side so a human can decide whether they match.

    A rendering that pairs with nothing is reported in ``unpaired`` rather
    than dropped. ``unjudged`` cannot carry it: that counts *requirements*
    with no rendering, so it is structurally incapable of surfacing a
    *rendering* with no requirement. A rendering costs a model call, and the
    same reasoning that makes `save_readbacks` raise rather than lose one on
    write forbids losing one silently on read.

    Args:
        index_dir: The protocol's ``.ivy-index/`` directory.
        root: Workspace root to load requirement manifests from.
        protocol: Protocol to scope the manifests to, or None for all.

    Returns:
        ``{"pairs": [{"req_id", "rfc_text", "rendering", "model",
        "witness_hash"}], "judged": int, "unjudged": int,
        "unpaired": [{"witness_hash", "req_ids", "reason"}]}``.
        ``judged`` counts requirements with at least one rendering;
        ``unjudged`` counts those in the manifests with none; ``unpaired``
        lists renderings that reached no requirement, with *reason*
        ``"no_req_ids"`` or ``"unknown_req_ids"`` (the latter carrying only
        the ids that missed, so a partly-paired record still appears).
    """
    records = load_readbacks(index_dir)
    requirements = {
        req.id: req for req in load_requirements_from_manifests(root, protocol=protocol)
    }
    # One definition of "judged", shared with ivy_coverage(stats) so the two
    # figures a reviewer reads side by side cannot drift apart. Intersecting
    # with the manifests is what makes it a *requirement* count: an id no
    # manifest defines judges nothing, and is reported under ``unpaired``.
    judged_ids = judged_req_ids(records) & set(requirements)
    pairs = []
    unpaired: list[dict[str, Any]] = []
    for record in records.values():
        if not record.req_ids:
            logger.warning(
                "readback %s carries no req_ids, so nothing can pair with it",
                record.witness_hash[:12],
            )
            unpaired.append(
                {
                    "witness_hash": record.witness_hash,
                    "req_ids": [],
                    "reason": "no_req_ids",
                }
            )
            continue
        unknown: list[str] = []
        for req_id in record.req_ids:
            req = requirements.get(req_id)
            if req is None:
                logger.warning(
                    "readback %s is tagged with %s, which no manifest defines",
                    record.witness_hash[:12],
                    req_id,
                )
                unknown.append(req_id)
                continue
            pairs.append(
                {
                    "req_id": req_id,
                    "rfc_text": req.text,
                    "rendering": record.rendering,
                    "model": record.model,
                    "witness_hash": record.witness_hash,
                }
            )
        if unknown:
            unpaired.append(
                {
                    "witness_hash": record.witness_hash,
                    "req_ids": unknown,
                    "reason": "unknown_req_ids",
                }
            )
    return {
        "pairs": pairs,
        "judged": len(judged_ids),
        "unjudged": len(set(requirements) - judged_ids),
        "unpaired": unpaired,
    }


def _no_stored_index_text(ctx: Any, load: dict) -> str:
    """Say why a tool context that holds no stored-index context consulted none.

    None of the texts advises ``ivy_index``: its rebuild reloads only a
    stored-index context that exists, so it would change nothing here.

    Args:
        ctx: MCP ToolContext whose ``workspace_context`` is None.
        load: The context's stored-index load, as ``get_stored_index_load``
            reports it.

    Returns:
        The sidecar's text when the context holds its Language Server (its
        tool context is built before the server's own and never rebound); the
        failed load's, with its error, when the load failed; else the text for
        a context no load was asked for.
    """
    from ivy_lsp.mcp.server import StoredIndexLoad

    if getattr(ctx, "_lsp_server_ref", None) is not None:
        return (
            "This Language Server's tools do not read its stored indexes, so no "
            "read-back index can be consulted on this route."
        )
    # A pre-warm thread that stops mid-load leaves its error on the record alone.
    error = getattr(ctx, "workspace_context_error", None)
    if not error and load.get("state") == StoredIndexLoad.FAILED:
        error = load.get("error")
    if error:
        return (
            f"This server's stored-index load failed ({error}), so no read-back "
            "index can be consulted. Restart the MCP server to load the stored "
            "indexes again."
        )
    return (
        "No stored-index load was started for this server's tools, so no "
        "read-back index can be consulted."
    )


def _resolve_index_dir(ctx: Any, protocol: str | None) -> tuple[str, str] | dict:
    """Resolve the ``.ivy-index/`` directory holding a protocol's read-backs.

    Reads ``ProtocolIndex.index_dir`` off the loaded workspace context rather
    than reconstructing ``protocol-testing/<p>/.ivy-index`` -- that layout is
    already owned by `WorkspaceContext.load_indexes`, and a second copy of it
    here would drift.

    While the stored indexes are still loading nothing is resolved yet, so the
    answer says so rather than that no index is loaded. A context that holds
    no stored-index context at all is refused before any protocol is
    resolved, whatever ``protocol`` says, with the reason it holds none.

    Args:
        ctx: MCP ToolContext.
        protocol: Explicit protocol name, or None to infer one.

    Returns:
        ``(index_dir, effective_protocol)`` on success, or an
        ``error_response`` dict naming why no index directory was resolved:
        typed INCOMPLETE ``still_computing`` while the stored indexes load,
        ERROR ``no_stored_index`` when the context holds no stored-index
        context or none for the protocol, and untyped when no protocol
        resolves.
    """
    # Imported here: the tools package does not import the server module at load.
    from ivy_lsp.mcp.server import StoredIndexLoad

    read_load = getattr(ctx, "get_stored_index_load", None)
    load = read_load() if read_load is not None else {}
    if load.get("state") == StoredIndexLoad.LOADING:
        return _typed(
            error_response("The stored indexes are still loading; try again shortly."),
            "ivy_readback",
            _outcome.INCOMPLETE,
            "still_computing",
        )
    workspace_ctx = getattr(ctx, "workspace_context", None)
    if workspace_ctx is None:
        return _typed(
            error_response(_no_stored_index_text(ctx, load)),
            "ivy_readback",
            _outcome.ERROR,
            "no_stored_index",
        )
    effective = resolve_effective_protocol(protocol, None, workspace_ctx)
    if not effective:
        return error_response(
            "No protocol resolved; pass protocol= explicitly "
            "(more than one protocol is indexed, or none is)."
        )
    index = getattr(workspace_ctx, "protocol_indexes", {}).get(effective)
    if index is None:
        return _typed(
            error_response(
                f"No loaded index for protocol '{effective}'; run ivy_index first."
            ),
            "ivy_readback",
            _outcome.ERROR,
            "no_stored_index",
        )
    return index.index_dir, effective


def register_readback_tools(mcp: Any, ctx: Any) -> None:
    """Register the ivy_readback MCP tool."""

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_readback(
        mode: Literal["prepare", "record", "report"] = "report",
        relative_path: str | None = None,
        line: int = -1,
        formula_text: str = "",
        kind: str = "require",
        rendering: str = "",
        model: str = "",
        req_ids: list[str] | None = None,
        protocol: str | None = None,
    ) -> dict:
        """Blind read-back of what Ivy predicates literally assert.

        A read-back is a rendering, never a verdict. The auditor that produces
        one must not see the RFC requirement; a human compares the two
        afterwards.

        Modes:
        - prepare: comment-masked auditor input + witness hash for one predicate -> {blind_input, witness_hash}
        - record: persist an auditor's rendering against a witness hash -> {recorded, total}
        - report: pair every stored rendering with the RFC sentence its witness is tagged with -> {pairs[], judged, unjudged, unpaired[]}

        IMPORTANT: dispatch the auditor with the blind_input string inlined. Never send it a file path -- it holds a Read grant, and the unmasked source carries the RFC tag that masking removed.

        Args:
            mode: Operation to perform ("prepare", "record", or "report").
            relative_path: Workspace-relative ``.ivy`` file (prepare).
            line: 1-based annotation line (prepare).
            formula_text: The predicate alone, without the keyword
                (prepare and record; it derives the witness hash).
            kind: Statement keyword, e.g. "require" (prepare and record).
            rendering: The auditor's prose, verbatim (record).
            model: Model that produced the rendering (record).
            req_ids: RFC requirement ids the predicate is tagged with
                (record). A record without them cannot be paired, and
                "report" lists it under unpaired rather than dropping it.
            protocol: Protocol whose index stores the read-backs
                (record and report). Inferred when exactly one is indexed.
        """

        def _dispatch() -> dict:
            # An empty formula_text hashes to a real key, so every call that
            # omits it would write to the SAME witness and silently overwrite
            # the last rendering -- the loss save_readbacks refuses to allow
            # one layer down. "report" derives no hash, so it is exempt.
            if mode in ("prepare", "record") and not formula_text.strip():
                return error_response(
                    f"{mode} requires a non-empty formula_text; it derives the "
                    "witness hash, and an empty one collides across predicates."
                )

            if mode == "prepare":
                if not relative_path:
                    return error_response("prepare requires relative_path.")
                if line < 1:
                    return error_response("prepare requires a 1-based line >= 1.")
                try:
                    abs_path = ctx.validate_path(relative_path)
                except ValueError as exc:
                    return error_response(str(exc))
                try:
                    return prepare_readback(abs_path, line - 1, formula_text, kind)
                except OSError as exc:
                    return error_response(f"Cannot read {relative_path}: {exc}")

            resolved = _resolve_index_dir(ctx, protocol)
            if isinstance(resolved, dict):
                return resolved
            index_dir, effective_protocol = resolved

            if mode == "record":
                if not rendering:
                    return error_response("record requires a non-empty rendering.")
                try:
                    return record_readback(
                        index_dir,
                        witness_hash=witness_hash(formula_text, kind),
                        rendering=rendering,
                        model=model,
                        req_ids=req_ids,
                    )
                except OSError as exc:
                    return error_response(f"Cannot write read-back: {exc}")

            return report_readbacks(index_dir, ctx.root, effective_protocol)

        if mode != "prepare":
            # record and report resolve a protocol's index directory: give a
            # stored-index load in progress a brief chance to end first.
            await wait_for_stored_index_load(ctx)

        # Single exit so no branch can ship unstamped: the formatter registry
        # routes on result["mode"], so an unstamped return silently loses its
        # mode-specific rendering the moment a formatter is registered.
        return inject_dispatch_key(_dispatch(), mode)
