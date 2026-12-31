"""ivy_readback: prepare blind auditor input, record renderings, report pairs.

The tool never judges. ``prepare`` builds the restricted input, ``record``
stores what an auditor returned, ``report`` pairs each rendering that still
describes the source with the RFC sentences its witness is tagged with, so a human
can compare them, and ``answer`` stores what the human said. Storing an answer is a
mode of its own because ``record`` replaces the rendering that was compared.

``prepare`` deliberately returns the blind input as a *string* rather than a
path. The auditor's blindness rests on the dispatch carrying no file path: it
holds a ``Read`` grant, so a path would let it open the unmasked source and
read the very RFC tag the masking removed. Nothing in this module may add a
path to a ``prepare`` result.
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ContextManager, Iterable, Literal

from ivy_lsp.core.semantic.readback import (
    ANSWERS,
    READBACK_FILENAME,
    Answer,
    AssertionSite,
    ReadbackReading,
    ReadbackRecord,
    ReadbacksNotUnderstood,
    assertion_sites,
    hold_readbacks,
    load_readbacks_to_change,
    read_stored_readbacks,
    save_readbacks,
    witness_hash,
)
from ivy_lsp.core.semantic.readback_input import build_blind_input
from ivy_lsp.core.semantic.rfc_annotations import (
    annotated_code_index,
    credit_exact_ids,
    exact_manifest_id,
)
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.folder_exclusion import searched_folders
from ivy_lsp.infra.utils.source_masking import mask_non_code
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import (
    error_response,
    file_not_found,
    inject_dispatch_key,
    invalid_argument,
    safe_tool,
)
from ivy_lsp.mcp.tools._helpers import (
    _typed,
    excluded_folders,
    existing_protocol_dir_or_error,
    folder_not_searched,
    listed_protocol,
    protocol_folder,
    read_manifests,
    resolve_effective_protocol,
    root_relative,
    validated_path_or_error,
    wait_for_stored_index_load,
    why_unread,
)
from ivy_lsp.mcp.tools.journal_locking import journal_lock

logger = get_logger(__name__)

_TOOL = "ivy_readback"

#: The statement keywords a predicate can stand behind.
_KINDS = ("require", "ensure", "assume", "assert", "invariant")


def _assertion_on_line(
    source: str, line: int, formula_text: str, kind: str
) -> AssertionSite:
    """Find the statement a caller names in a source.

    Args:
        source: The file's text.
        line: 0-based: a line of the statement, or of the comment above it.
        formula_text: The predicate, as written there.
        kind: The statement keyword.

    Returns:
        The statement.

    Raises:
        LookupError: If no statement on the line has that keyword and predicate,
            if several do at different events or under different tests, or if it
            carries no RFC tag: no requirement could be compared with it. The text
            says what the line holds.
    """
    masked = mask_non_code(source).split("\n")
    at = annotated_code_index(source.split("\n"), masked, line)
    held = [
        site
        for site in assertion_sites(source, "")
        if at is not None and site.line <= at <= site.last_line
    ]
    wanted = witness_hash(formula_text, kind)
    named = {
        site.witness_hash: site
        for site in held
        if witness_hash(site.formula_text, site.kind) == wanted
    }
    if len(named) > 1:
        under = "; ".join(
            " and ".join([site.event, *site.conditions]) for site in named.values()
        )
        what = f"it at different events or under different tests ({under}): "
        what += "give each a line of its own"
    elif named:
        (site,) = named.values()
        if site.tags:
            return site
        what = "it without an RFC tag, so no requirement can be compared with it"
    elif held:
        what = "; ".join(f"{site.kind} {site.formula_text}" for site in held)
    else:
        what = f"no {', '.join(_KINDS[:-1])} or {_KINDS[-1]}"
    raise LookupError(f"line {line + 1} holds {what}")


def prepare_readback(
    abs_path: str, line: int, formula_text: str, kind: str
) -> dict[str, Any]:
    """Blind input plus the witness key for one annotated predicate.

    Args:
        abs_path: Absolute path to the ``.ivy`` file.
        line: 0-based line index (the ``ivy_readback`` tool takes a 1-based
            line and passes it minus one). Either the comment line carrying
            the RFC tag or the code line it annotates works.
        formula_text: The predicate alone, without the keyword.
        kind: The statement keyword, e.g. ``"require"``.

    Returns:
        ``{"blind_input": str, "witness_hash": str}``. The input opens with the event
        the predicate watches, when it has one: a longer handler's header lies outside
        the excerpt. The event is a name of the code, never of a comment or a path.

    Raises:
        OSError: If *abs_path* cannot be read.
        LookupError: If *line* holds no one tagged statement of that name: a
            description of it would be refused, or count for nothing.
    """
    source = Path(abs_path).read_text(encoding="utf-8", errors="replace")
    site = _assertion_on_line(source, line, formula_text, kind)
    event = f"Event of the predicate: {site.event}\n\n" if site.event else ""
    return {
        "blind_input": event + build_blind_input(source, line),
        "witness_hash": site.witness_hash,
    }


def _sole_writer(index_dir: str) -> ContextManager[None]:
    """Hold off every other writer, in any process, from the read to the write.

    The whole file is written each time, so a writer that read it before another one
    wrote would take back what that one stored.
    """
    return journal_lock(os.path.join(index_dir, READBACK_FILENAME))


def record_readback(
    index_dir: str,
    witness_hash: str,
    rendering: str,
    model: str,
    req_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Persist one auditor rendering under *index_dir*, with no answer yet.

    Args:
        index_dir: The protocol's ``.ivy-index/`` directory.
        witness_hash: Key from a prior ``prepare`` call.
        rendering: The auditor's prose, verbatim.
        model: Model that produced the rendering.
        req_ids: RFC requirement ids the witness is tagged with. ``report``
            names the record by them once it is stale.

    Returns:
        ``{"recorded": str, "total": int}``.

    Raises:
        OSError: If the record cannot be written. A rendering costs a model
            call, so a failed write is never reported as a success.
        ReadbacksNotUnderstood: If the stored file cannot be read whole. It stays as
            it is.
    """
    record = ReadbackRecord(
        witness_hash=witness_hash,
        rendering=rendering,
        model=model,
        created_at=datetime.now(timezone.utc).isoformat(),
        req_ids=list(req_ids or []),
    )
    with _sole_writer(index_dir):
        records = load_readbacks_to_change(index_dir)
        records[witness_hash] = record
        save_readbacks(index_dir, records)
    return {"recorded": witness_hash, "total": len(records)}


def answer_readback(
    index_dir: str,
    witness_hash: str,
    rendering: str,
    req_ids: list[str],
    answer: Answer,
) -> dict[str, Any]:
    """Store the user's answer to a comparison, and its time, on the read-back.

    Args:
        index_dir: The protocol's ``.ivy-index/`` directory.
        witness_hash: The read-back's key, as ``report`` gives it.
        rendering: The rendering that the answer is about, as ``report`` gives it.
        req_ids: The requirements whose sentences the user compared with it; the
            others that its statement is tagged with keep what they have.
        answer: One of `ANSWERS`. It replaces an earlier one on these requirements.

    Returns:
        ``{"answered": str, "answered_at": str}``.

    Raises:
        LookupError: If *witness_hash* has no read-back with that rendering: another
            one was recorded since, and nobody has compared it.
        OSError: If the record cannot be written.
        ReadbacksNotUnderstood: If the stored file cannot be read whole. It stays as
            it is.
    """
    answered_at = datetime.now(timezone.utc).isoformat()
    with _sole_writer(index_dir):
        records = load_readbacks_to_change(index_dir)
        record = records.get(witness_hash)
        if record is None or record.rendering != rendering:
            raise LookupError(
                "The rendering that this answer was checked against is no longer the "
                f"stored one of witness_hash {witness_hash!r}"
            )
        for req_id in req_ids:
            record.answers[req_id] = {"answer": answer, "answered_at": answered_at}
        save_readbacks(index_dir, records)
    return {"answered": witness_hash, "answered_at": answered_at}


def read_readbacks(
    index_dir: str,
    root: str,
    protocol: str | None,
    exclude_paths: Iterable[str],
    *,
    always: bool = False,
) -> tuple[ReadbackReading, list[str]]:
    """Read a protocol's stored read-backs and hold them against its sources.

    The sources are read from disk at the call, never from an index.

    Args:
        index_dir: The protocol's ``.ivy-index/`` directory.
        root: The workspace root.
        protocol: The protocol whose folder holds the sources, or None for the
            whole workspace.
        exclude_paths: The folders the project excludes, relative to *root*; no
            source there is read.
        always: Whether to read the sources when no read-back is stored too, for
            a caller that takes the reading's ``tags`` or its ``tagged`` lines.

    Returns:
        The reading, and a warning for each fault of the stored file, and for each
        folder and each source that could not be read: a read-back of what it asserts
        counts as stale.
    """
    records, faults = read_stored_readbacks(index_dir)
    stored = root_relative(root, os.path.join(index_dir, READBACK_FILENAME))
    warnings = [
        f"Stored read-backs not read whole: {stored}: {fault}. What is left out is "
        "still in the file, and counts nowhere here."
        for fault in faults
    ]
    if not records and not always:
        return ReadbackReading({}, {}), warnings
    ends = "read-backs of its assertions count as stale"
    ends += ", and its tags cover no requirement here." if always else "."

    def _folder_unread(exc: OSError) -> None:
        warnings.append(
            f"Folder not searched for Ivy sources: {why_unread(exc)}; {ends}"
        )

    sources = []
    start = os.path.join(root, protocol_folder(root, protocol) or "")
    excluded = [os.path.join(root, path) for path in exclude_paths if path]
    for folder, names in searched_folders(start, excluded, _folder_unread):
        for name in sorted(names):
            if not name.endswith(".ivy"):
                continue
            path = os.path.join(folder, name)
            try:
                text = Path(path).read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                place = root_relative(root, path)
                warnings.append(
                    f"Ivy source not read: {place}: {why_unread(exc)}; {ends}"
                )
                continue
            sources.append((path, text))
    return hold_readbacks(records, sources), warnings


def report_readbacks(
    index_dir: str,
    root: str,
    protocol: str | None,
    exclude_paths: Iterable[str],
) -> dict[str, Any]:
    """Pair every current rendering with the RFC sentences its witness is tagged with.

    This is the comparison surface. It renders nothing and judges nothing --
    it puts the requirement text and the auditor's literal rendering side by
    side so a human can decide whether they match.

    A rendering that pairs with nothing is reported, in ``stale`` or in
    ``unpaired``, rather than dropped: a rendering costs a model call, and the
    same reasoning that makes `save_readbacks` raise rather than lose one on
    write forbids losing one silently on read.

    Args:
        index_dir: The protocol's ``.ivy-index/`` directory.
        root: Workspace root to load requirement manifests and sources from.
        protocol: Protocol to scope both to, or None for all.
        exclude_paths: The folders the project excludes, relative to *root*;
            nothing there is read.

    Returns:
        ``{"pairs": [{"req_id", "rfc_text", "rendering", "event", "conditions",
        "model", "witness_hash", "answer", "answered_at"}], "confirmed": int,
        "disputed": int, "unconfirmed": int,
        "stale": [{"witness_hash", "req_ids"}],
        "unpaired": [{"witness_hash", "req_ids", "reason"}]}``.
        ``event`` and ``conditions`` are those of the assertion, as `AssertionSite`
        names them: they tell two pairs with the same words apart. ``event`` is None
        for one that watches none.
        The three counts are `ReadbackReading.counts` over the requirements that
        the sources' tags cover, by coverage's own rule. ``stale`` lists
        the renderings whose witness no tagged statement of the sources has now,
        with the ids they were recorded for: they pair and count nowhere.
        ``unpaired`` lists the current ones with a tag that names no requirement,
        *reason* ``"unknown_req_ids"``, carrying only the ids that missed, so a
        partly-paired record still appears. ``warnings`` is there when a folder,
        a source, a manifest or an entry of one could not be read.
    """
    reading, warnings = read_readbacks(
        index_dir, root, protocol, exclude_paths, always=True
    )
    found = read_manifests(root, protocol, exclude_paths=exclude_paths)
    requirements = {req.id: req for req in found.requirements}
    covered, _vacuous = credit_exact_ids(
        reading.tagged, set(requirements), surface="ivy_readback"
    )
    pairs = []
    unpaired: list[dict[str, Any]] = []
    for key, record in reading.current.items():
        statement = reading.statements[key]
        unknown: list[str] = []
        for tag in reading.tags[key]:
            req_id = exact_manifest_id(tag, set(requirements))
            if req_id is None:
                unknown.append(tag)
                continue
            pairs.append(
                {
                    "req_id": req_id,
                    "rfc_text": requirements[req_id].text,
                    "rendering": record.rendering,
                    "event": statement.event or None,
                    "conditions": list(statement.conditions),
                    "model": record.model,
                    "witness_hash": key,
                    **record.answer_on(req_id),
                }
            )
        if unknown:
            unpaired.append(
                {
                    "witness_hash": key,
                    "req_ids": unknown,
                    "reason": "unknown_req_ids",
                }
            )
    warnings = [*found.warnings, *warnings]
    return {
        "pairs": pairs,
        **reading.counts(covered),
        "stale": [
            {"witness_hash": record.witness_hash, "req_ids": record.req_ids}
            for record in reading.stale
        ],
        "unpaired": unpaired,
        **({"warnings": warnings} if warnings else {}),
    }


def _stored_index_load(ctx: Any) -> dict:
    """The context's stored-index load, empty for a context that has none."""
    read_load = getattr(ctx, "get_stored_index_load", None)
    return read_load() if read_load is not None else {}


def _load_error(ctx: Any) -> str | None:
    """The error of a stored-index load that failed, or None."""
    from ivy_lsp.mcp.server import StoredIndexLoad

    # A pre-warm thread that stops mid-load leaves its error on the record alone.
    error = getattr(ctx, "workspace_context_error", None)
    load = _stored_index_load(ctx)
    if not error and load.get("state") == StoredIndexLoad.FAILED:
        error = load.get("error")
    return error


def _no_stored_index_text(ctx: Any) -> str:
    """Say why a tool context that holds no stored-index context consulted none.

    None of the texts advises ``ivy_index``: its rebuild reloads only a
    stored-index context that exists, so it would change nothing here.

    Args:
        ctx: MCP ToolContext whose ``workspace_context`` is None.

    Returns:
        The failed load's text, with its error, when the load failed; else the
        text for a context no load was asked for. A Language Server's tools have
        such a one, and only an MCP server of another engine version asks them for
        ``ivy_readback``.
    """
    error = _load_error(ctx)
    if error:
        return (
            f"This server's stored-index load failed ({error}), so no read-back "
            "index can be consulted. Restart the MCP server to load the stored "
            "indexes again."
        )
    return (
        "No stored-index load was started for this server's tools, so no "
        "read-back index can be consulted. Restart the MCP server: it loads them "
        "and answers ivy_readback itself."
    )


def _why_no_index_is_built(ctx: Any, protocol_dir: str) -> str | None:
    """Say why a call of ``ivy_index`` builds no index of a protocol.

    Args:
        ctx: MCP ToolContext.
        protocol_dir: The protocol's directory, its name as listed.

    Returns:
        The reason: the searches leave the directory out, so the call refuses it, or a
        build finds no file in it. None when a build has a file to index.
    """
    from ivy_lsp.core.workspace.context import build_finds_sources

    folder = f"protocol-testing/{os.path.basename(protocol_dir)}"
    left_out = folder_not_searched(ctx, folder)
    if left_out is not None:
        return left_out
    if build_finds_sources(protocol_dir, ctx.root):
        return None
    return f"it finds no .ivy file to index in {folder}/"


def _no_index_refusal(ctx: Any, protocol: str, what: str) -> dict:
    """Refuse a protocol that has no index to read, with what would give it one.

    Args:
        ctx: MCP ToolContext.
        protocol: The protocol's name, as listed.
        what: What it has none of: a ``"loaded"`` or a ``"stored"`` index.

    Returns:
        An ``error_response`` typed ERROR ``no_stored_index``, with the advice to
        run ``ivy_index`` or why that call builds none; ERROR
        ``invalid_argument`` when the protocol has no directory.
    """
    protocol_dir, refusal = existing_protocol_dir_or_error(ctx.root, protocol, _TOOL)
    if refusal is not None:
        return refusal
    assert protocol_dir is not None
    unbuilt = _why_no_index_is_built(ctx, protocol_dir)
    advice = (
        f", and ivy_index builds none: {unbuilt}."
        if unbuilt
        else "; run ivy_index first."
    )
    return _typed(
        error_response(f"No {what} index for protocol '{protocol}'{advice}"),
        _TOOL,
        _outcome.ERROR,
        "no_stored_index",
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
        context or none for the protocol, with the advice to run ``ivy_index`` or
        why that call builds none, and ERROR ``invalid_argument`` when
        no protocol resolves or the one named has no directory.
    """
    # Imported here: the tools package does not import the server module at load.
    from ivy_lsp.mcp.server import StoredIndexLoad

    if _stored_index_load(ctx).get("state") == StoredIndexLoad.LOADING:
        return _typed(
            error_response("The stored indexes are still loading; try again shortly."),
            _TOOL,
            _outcome.INCOMPLETE,
            "still_computing",
        )
    workspace_ctx = getattr(ctx, "workspace_context", None)
    if workspace_ctx is None:
        return _typed(
            error_response(_no_stored_index_text(ctx)),
            _TOOL,
            _outcome.ERROR,
            "no_stored_index",
        )
    effective = resolve_effective_protocol(ctx, protocol, None)
    if not effective:
        return invalid_argument(
            _TOOL,
            "No protocol resolved; pass protocol= explicitly "
            "(more than one protocol is indexed, or none is).",
        )
    indexes = getattr(workspace_ctx, "protocol_indexes", {})
    if effective not in indexes:
        effective = listed_protocol(ctx.root, effective)
    index = indexes.get(effective)
    if index is None:
        return _no_index_refusal(ctx, effective, "loaded")
    return index.index_dir, effective


def resolve_index_dir_anywhere(
    ctx: Any, protocol: str | None
) -> tuple[str, str] | dict:
    """Resolve a protocol's read-back directory for a tool that any server answers.

    A Language Server's tools hold no loaded copy of the stored indexes for the
    server's whole life, and a process whose load failed holds none either. The
    directory is then found by the workspace's layout, where ``ivy_readback``
    stores what the MCP server records.

    Args:
        ctx: MCP ToolContext.
        protocol: The protocol the caller resolved, or None. Without a loaded copy
            none is inferred.

    Returns:
        ``(index_dir, protocol)``, or an ``error_response`` dict as
        :func:`_resolve_index_dir` gives one.
    """
    from ivy_lsp.core.workspace.context import stored_index_dir
    from ivy_lsp.mcp.server import StoredIndexLoad

    if getattr(ctx, "workspace_context", None) is not None:
        return _resolve_index_dir(ctx, protocol)
    listed = listed_protocol(ctx.root, protocol) if protocol else ""
    index_dir = stored_index_dir(ctx.root, listed) if listed else None
    if index_dir is not None:
        return index_dir, listed
    loading = _stored_index_load(ctx).get("state") == StoredIndexLoad.LOADING
    if loading or _load_error(ctx):
        return _resolve_index_dir(ctx, protocol)
    if not listed:
        return invalid_argument(
            _TOOL, "No protocol resolved; pass protocol= explicitly."
        )
    return _no_index_refusal(ctx, listed, "stored")


def register_readback_tools(mcp: Any, ctx: Any) -> None:
    """Register the ivy_readback MCP tool."""

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_readback(
        mode: Literal["prepare", "record", "answer", "report"] = "report",
        relative_path: str | None = None,
        line: int = -1,
        formula_text: str = "",
        kind: str = "require",
        rendering: str = "",
        model: str = "",
        req_ids: list[str] | None = None,
        protocol: str | None = None,
        witness_hash: str = "",
        answer: Answer | None = None,
    ) -> dict:
        """Blind read-back of what Ivy predicates literally assert.

        A read-back is a rendering, never a verdict. The auditor that produces
        one must not see the RFC requirement; a human compares the two
        afterwards.

        Modes:
        - prepare: comment-masked auditor input + witness hash for one tagged \
predicate -> {blind_input, witness_hash}
        - record: persist an auditor's rendering under that witness hash -> {recorded, \
total}
        - answer: persist what the user said of a pair, once they said it -> \
{answered, answered_at}
        - report: pair every current rendering with the RFC sentences its predicate is \
tagged with -> {pairs[], confirmed, disputed, unconfirmed, stale[], unpaired[]}

        A witness is a predicate as written, its keyword, its event (as "before send") \
and the if/else/while tests around it. A rendering whose witness no tagged predicate \
has any more is stale: record refuses it, and a stored one counts for nothing.

        IMPORTANT: dispatch the auditor with the blind_input string inlined. Never \
send it a file path -- it holds a Read grant, and the unmasked source carries the RFC \
tag that masking removed.

        Args:
            mode: Operation to perform.
            relative_path: Workspace-relative ``.ivy`` file (prepare).
            line: 1-based line of the predicate or its tag (prepare).
            formula_text: The predicate as written there, without its keyword
                (prepare).
            kind: Statement keyword, e.g. "require" (prepare).
            rendering: The auditor's prose, verbatim (record).
            model: Model that produced the rendering (record).
            req_ids: Requirement ids of the pairs the user answered (answer), or
                those a stale rendering is listed with, by default its tags (record).
            protocol: Protocol whose index stores the read-backs (all but prepare).
                Inferred when exactly one is indexed.
            witness_hash: From prepare (record) or a report's pair (answer).
            answer: The user's answer (answer).
        """

        def _dispatch() -> dict:
            if mode == "record" and not (witness_hash and rendering):
                return invalid_argument(
                    _TOOL,
                    "record requires the witness_hash of mode=prepare and a non-empty "
                    "rendering.",
                )
            if mode == "answer" and not (witness_hash and req_ids and answer):
                return invalid_argument(
                    _TOOL,
                    "answer requires the witness_hash of a pair of mode=report, its "
                    f"req_id in req_ids, and answer: {', '.join(ANSWERS)}.",
                )
            if mode != "prepare":
                resolved = _resolve_index_dir(ctx, protocol)
                if isinstance(resolved, dict):
                    return resolved
                index_dir, held = resolved
                where = (index_dir, ctx.root, held, excluded_folders(ctx))
            if mode == "report":
                return report_readbacks(*where)

            if mode == "record":
                reading, unread = read_readbacks(*where, always=True)
                tags = reading.tags.get(witness_hash)
                if tags is None:
                    said = (
                        f"No tagged statement of '{held}' has the witness_hash "
                        f"{witness_hash!r}: its words, its event, the tests around it "
                        "or its tag changed since mode=prepare, or its file is another "
                        "protocol's."
                    )
                    return invalid_argument(_TOOL, " ".join([said, *unread]))
                try:
                    return record_readback(
                        index_dir,
                        witness_hash=witness_hash,
                        rendering=rendering,
                        model=model,
                        req_ids=req_ids or list(tags),
                    )
                except (OSError, ReadbacksNotUnderstood) as exc:
                    return error_response(f"Cannot write read-back: {exc}")

            if mode == "answer":
                assert req_ids and answer
                report = report_readbacks(*where)
                compared = {
                    pair["req_id"]: pair["rendering"]
                    for pair in report["pairs"]
                    if pair["witness_hash"] == witness_hash
                }
                unpaired = [r for r in req_ids if r not in compared]
                if unpaired:
                    said = (
                        f"No pair of '{held}' has the witness_hash {witness_hash!r} "
                        f"beside {', '.join(unpaired)}: take the witness_hash and the "
                        "req_ids from mode=report."
                    )
                    return invalid_argument(
                        _TOOL, " ".join([said, *report.get("warnings", ())])
                    )
                shown = compared[req_ids[0]]
                try:
                    return answer_readback(
                        index_dir, witness_hash, shown, req_ids, answer
                    )
                except LookupError as exc:
                    return invalid_argument(
                        _TOOL,
                        f"{exc}. Call mode=report again and ask the user about the "
                        "rendering that it shows now.",
                    )
                except (OSError, ReadbacksNotUnderstood) as exc:
                    return error_response(f"Cannot write the answer: {exc}")

            if not formula_text.strip():
                return invalid_argument(
                    _TOOL,
                    "prepare requires a non-empty formula_text: the predicate as "
                    "written, without its keyword.",
                )
            if kind not in _KINDS:
                return invalid_argument(
                    _TOOL,
                    f"Invalid 'kind' {kind!r}: it takes a statement keyword: "
                    f"{', '.join(_KINDS)}.",
                )
            if not relative_path:
                return invalid_argument(_TOOL, "prepare requires relative_path.")
            if line < 1:
                return invalid_argument(_TOOL, "prepare requires a 1-based line >= 1.")
            abs_path, refusal = validated_path_or_error(ctx, relative_path, _TOOL)
            if refusal is not None:
                return refusal
            assert abs_path is not None

            try:
                return prepare_readback(abs_path, line - 1, formula_text, kind)
            except LookupError as exc:
                return invalid_argument(
                    _TOOL,
                    "'line', 'formula_text' and 'kind' name no one tagged statement of "
                    f"{relative_path}: {exc}.",
                )
            except (FileNotFoundError, IsADirectoryError) as exc:
                return file_not_found(_TOOL, f"Cannot read {relative_path}: {exc}")
            except OSError as exc:
                return error_response(f"Cannot read {relative_path}: {exc}")

        if mode != "prepare":
            # The other modes resolve a protocol's index directory: give a
            # stored-index load in progress a brief chance to end first.
            await wait_for_stored_index_load(ctx)

        # Single exit so no branch can ship unstamped: the formatter registry
        # routes on result["mode"], so an unstamped return would silently lose its
        # mode-specific rendering. In a thread: a mode reads every source of the
        # protocol, and a write waits for another process's.
        return inject_dispatch_key(await asyncio.to_thread(_dispatch), mode)
