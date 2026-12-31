"""The checker's whole output, kept in a file when a verify result leaves it out.

``ivy_verify`` returns the checker's output as ``raw_output``. A result leaves
it out when ``compact`` is on (the default) and cuts it to
``max_raw_output_length`` characters when ``compact`` is off. Whenever a result
does not carry the whole output, and the output is not empty, the output is
kept in a **full output** file at the top level of the session's Session
folder, and the result's ``full_output`` field names the file, or says why
none was kept. A result that carries the whole output gets neither.

The file is ``verify-output-<12 hex>.txt``: a few header lines saying what was
checked, then the output byte for byte. The 12 hex digits start the SHA-256 of
the file's bytes, so the same result returned again names the file already
there, which is left as it is. The kind keeps a bound of its own in each
Session folder: a total size, the oldest written file removed first, and a
largest single file, beyond which the file keeps the head and the tail and
says so. The file holds the checker's list of checks, not a counterexample
trace: the checker is run with no trace option.

The session's own MCP server writes the file, in every case: a check run in
this process, or one run by a Language Server the call was delegated to. A
delegator asks for the whole output in the call's ``_meta`` (:data:`META_KEY`,
with its largest-single-file limit); a host that honours it hands the output
back uncut, up to that limit, and marks the result (:data:`WHOLE_MARK`). A
result from a host that carries no mark was cut by a server that does not hand
the output back, and nothing is kept for it.
"""

from __future__ import annotations

import contextvars
import hashlib
from pathlib import Path
from typing import Any

from ivy_lsp.mcp.tools import preserved

#: The result field naming the file, or saying why none was kept.
FULL_OUTPUT_FIELD = "full_output"

#: The ``_meta`` key a delegator sends: ``{"max_file_bytes": <int>}``.
META_KEY = "ivy-lsp/full-output"

#: The key a host sets on a result whose ``raw_output`` it handed back uncut
#: (``{"part": <bool>}``). Removed before the result reaches its reader.
WHOLE_MARK = "_raw_output_handed_back"

#: The file name's prefix; no hook searches the Session folder for it.
FILE_PREFIX = "verify-output-"

_NOT_KEPT = "not kept: "


def requested_max_file_bytes(mcp_ctx: Any) -> int | None:
    """The largest-single-file limit a delegator sent with this call, if any.

    Args:
        mcp_ctx: The FastMCP context of the call, or ``None``.

    Returns:
        The limit the caller's ``_meta`` carries under :data:`META_KEY`, or
        ``None`` when the call carries no such key (a local call, or a
        delegator that does not keep full outputs).
    """
    meta = getattr(request_context(mcp_ctx), "meta", None)
    if meta is None:
        return None
    extra = getattr(meta, "model_extra", None) or {}
    asked = extra.get(META_KEY)
    if not isinstance(asked, dict):
        return None
    limit = asked.get("max_file_bytes")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        return None
    return limit


def arrived_from_another_process(mcp_ctx: Any) -> bool:
    """Whether this call reached the server over HTTP, from another process.

    A Language Server's sidecar takes calls over HTTP from the MCP servers
    that delegate to it; a session's own MCP server takes the client's calls
    over stdio, where the request context carries no HTTP request.

    Args:
        mcp_ctx: The FastMCP context of the call, or ``None``.

    Returns:
        True when the call's request context carries an HTTP request.
    """
    return getattr(request_context(mcp_ctx), "request", None) is not None


#: Whether the call being answered arrived over HTTP from another process -- a
#: delegating server -- set by ``safe_tool`` at the start of each call
#: (:func:`note_transport`). Only that hop reads a reply's ``structuredContent``:
#: Claude Code delivers it in place of the text, so a reply on stdio carries the
#: markdown alone, opening with its reply header.
reply_on_http: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ivy_reply_on_http", default=False
)


def note_transport(mcp_ctx: Any) -> None:
    """Record whether this call arrived over HTTP, in :data:`reply_on_http`.

    Args:
        mcp_ctx: The FastMCP context of the call, or ``None``.
    """
    reply_on_http.set(arrived_from_another_process(mcp_ctx))


def request_context(mcp_ctx: Any) -> Any:
    """The call's request context, or ``None`` outside a request."""
    if mcp_ctx is None:
        return None
    try:
        return mcp_ctx.request_context
    except (ValueError, LookupError, AttributeError):
        return None


def session_folder() -> Path | None:
    """This process's Session folder, or ``None`` when no session resolved.

    The folder the session's event file lives in, resolved whatever the
    observability switch says.
    """
    from ivy_lsp.infra.observability import get_session_logger

    events_file = get_session_logger().events_file
    return None if events_file is None else events_file.parent


def file_name(content: bytes) -> str:
    """The name of the file holding *content*: its SHA-256's first 12 hex digits.

    Args:
        content: The file's bytes, header included.

    Returns:
        ``verify-output-<12 hex>.txt``.
    """
    return f"{FILE_PREFIX}{hashlib.sha256(content).hexdigest()[:12]}.txt"


def file_content(output: str, call: dict[str, Any], part: str | None = None) -> bytes:
    """The bytes of a full output file: the header lines, then the output.

    Args:
        output: The checker's output as the result held it.
        call: What was checked: ``relative_path``, ``isolate``, ``action`` and
            ``seed`` as the call gave them.
        part: When the file keeps the head and the tail only, the line that
            says so; ``None`` for a whole output.

    Returns:
        The file's bytes.
    """
    header = [
        "ivy_verify full output",
        f"model: {call.get('relative_path') or '(not given)'}",
        f"isolate: {call.get('isolate') or '(every isolate)'}",
        f"action: {call.get('action') or '(none)'}",
        f"seed: {call.get('seed') or 0}",
    ]
    if part is not None:
        header.append(part)
    return ("\n".join(header) + "\n\n").encode("utf-8") + output.encode("utf-8")


#: The note an older server appended to an output it cut. It names a file that
#: is never written, so it is replaced, never passed on.
_OLD_CUT_NOTE = "\n... [truncated at "

_REASON_NO_SESSION = (
    "not kept: no session resolved, so this server has no Session folder; "
    "IVY_LSP_MAX_RAW_OUTPUT_LENGTH raises the cut"
)
_REASON_HOST_CUT = (
    "not kept: the server that ran the check cut its output before handing it "
    "back; restarting that server brings a version that hands it back whole"
)
_REASON_OLDER_CALLER = (
    "not kept: this check came from another server that did not ask for the "
    "whole output; restarting that server brings a version that keeps it"
)


def keep(
    result: dict[str, Any],
    *,
    compact: bool,
    call: dict[str, Any],
    max_raw: int,
    max_file_bytes: int,
    total_bytes: int,
    folder: Path | None,
) -> str | None:
    """Apply ``compact`` and the cut to a result, keeping the output it leaves out.

    *result*'s ``raw_output`` is the checker's whole output, or, when
    :data:`WHOLE_MARK` says so, the head and the tail a host handed back. When
    the returned result does not carry all of it and it is not empty, the
    output is written to a full output file in *folder* and the result's
    :data:`FULL_OUTPUT_FIELD` names the file, or the reason none was kept. With
    ``compact`` off, a cut ``raw_output`` ends with a note saying the same.

    Args:
        result: The verify result, changed in place.
        compact: The call's ``compact``: the result carries no ``raw_output``.
        call: What was checked, for the file's header (:func:`file_content`).
        max_raw: The cut, in characters; 0 or less cuts nothing.
        max_file_bytes: The largest single file.
        total_bytes: The kind's total in one Session folder.
        folder: This session's Session folder, or ``None`` when unresolved.

    Returns:
        The field's value, or ``None`` when the result carries the whole output
        (or the output is empty) and gets no field.
    """
    mark = result.pop(WHOLE_MARK, None)
    handed_part = bool(isinstance(mark, dict) and mark.get("part"))
    raw = result.get("raw_output") or ""
    whole_bytes = len(raw.encode("utf-8"))
    if handed_part and isinstance(mark.get("bytes"), int):
        whole_bytes = mark["bytes"]
    if not raw:
        if compact:
            result.pop("raw_output", None)
        return None
    cut = not compact and max_raw > 0 and len(raw) > max_raw
    if not compact and not cut and not handed_part:
        return None

    part = handed_part
    if folder is None:
        field = _REASON_NO_SESSION
    else:
        output, trimmed = _head_and_tail(raw, max_file_bytes)
        part = part or trimmed
        content = file_content(output, call, _part_line(whole_bytes) if part else None)
        try:
            if not (folder / file_name(content)).exists():
                _make_room(folder, len(content), total_bytes)
            field = str(write_once(folder, content))
        except OSError as exc:
            field = f"{_NOT_KEPT}writing it to {folder} failed: {exc}"
    result[FULL_OUTPUT_FIELD] = field

    if compact:
        result.pop("raw_output", None)
    elif cut:
        result["raw_output"] = raw[:max_raw] + _cut_note(max_raw, field, part)
    else:
        result["raw_output"] = raw + _part_note(field)
    return field


def hand_back(result: dict[str, Any], max_file_bytes: int) -> None:
    """Hand a delegator the whole output, as a host on the delegator's request.

    No ``compact``, no cut, no file: the delegator does those on its side.
    Beyond *max_file_bytes* only the head and the tail go back, and the mark
    says so.

    Args:
        result: The verify result, changed in place.
        max_file_bytes: The delegator's largest single file, from its ``_meta``.
    """
    raw = result.get("raw_output")
    part = False
    if raw:
        result["raw_output"], part = _head_and_tail(raw, max_file_bytes)
    result[WHOLE_MARK] = {"part": part}
    if part:
        result[WHOLE_MARK]["bytes"] = len(raw.encode("utf-8"))


def cut_for_older_caller(
    result: dict[str, Any], *, compact: bool, max_raw: int
) -> str | None:
    """Apply ``compact`` and the cut for a delegator that keeps no full output.

    The host keeps nothing: the file belongs in the caller's Session folder,
    which a delegator that did not ask for the output cannot be handed.

    Args:
        result: The verify result, changed in place.
        compact: The call's ``compact``.
        max_raw: The cut, in characters; 0 or less cuts nothing.

    Returns:
        The field's value, or ``None`` when the result carries the whole output.
    """
    raw = result.get("raw_output") or ""
    if not raw:
        if compact:
            result.pop("raw_output", None)
        return None
    cut = not compact and max_raw > 0 and len(raw) > max_raw
    if not compact and not cut:
        return None
    result[FULL_OUTPUT_FIELD] = _REASON_OLDER_CALLER
    if compact:
        result.pop("raw_output", None)
    else:
        result["raw_output"] = raw[:max_raw] + _cut_note(
            max_raw, _REASON_OLDER_CALLER, False
        )
    return _REASON_OLDER_CALLER


def unmarked_from_host(result: dict[str, Any], *, compact: bool) -> str | None:
    """Say what a host's unmarked verify result left out, keeping nothing.

    A host that does not hand the output back cut it (``compact`` off, the cut
    note at the end) or dropped it (``compact`` on, a run's ``check_results``
    and no ``raw_output``). Either way the whole output is gone; the result
    says so and the old note, which names a file never written, is replaced.
    A result that carries neither shape, such as a refusal before any run, is
    left as it is.

    Args:
        result: The host's verify result, changed in place.
        compact: The call's ``compact``.

    Returns:
        The field's value, or ``None`` when nothing was left out.
    """
    raw = result.get("raw_output")
    if isinstance(raw, str) and _OLD_CUT_NOTE in raw:
        head = raw[: raw.rindex(_OLD_CUT_NOTE)]
        result["raw_output"] = head + _cut_note(len(head), _REASON_HOST_CUT, False)
    elif compact and raw is None and "check_results" in result:
        pass
    else:
        return None
    result[FULL_OUTPUT_FIELD] = _REASON_HOST_CUT
    return _REASON_HOST_CUT


def _head_and_tail(raw: str, max_bytes: int) -> tuple[str, bool]:
    """*raw* whole, or its head and tail when it is over *max_bytes*.

    The kept part is *max_bytes* of the output, half from its start and half
    from its end, with one line between them saying how much was left out.

    Args:
        raw: The checker's output.
        max_bytes: The largest single file's limit.

    Returns:
        ``(output, trimmed)``: the output to keep, and whether it was trimmed.
    """
    data = raw.encode("utf-8")
    if len(data) <= max_bytes:
        return raw, False
    head = max_bytes // 2
    tail = max_bytes - head
    left_out = len(data) - head - tail
    return (
        data[:head].decode("utf-8", errors="ignore")
        + f"\n... [{left_out} bytes of the output left out here] ...\n"
        + data[len(data) - tail :].decode("utf-8", errors="ignore"),
        True,
    )


def _part_line(whole_bytes: int) -> str:
    """The header line of a file that keeps the head and the tail only."""
    return (
        f"part: the head and the tail of an output of {whole_bytes} bytes; "
        "the middle is left out"
    )


def _make_room(folder: Path, size: int, total_bytes: int) -> None:
    """Remove the oldest written full outputs until *size* more bytes fit.

    A file is never rewritten once written, so its modification time is when
    it was written. Only this kind's own files are counted or removed.

    Args:
        folder: The Session folder.
        size: The bytes about to be written.
        total_bytes: The kind's total in one Session folder.
    """
    if not folder.is_dir():
        return
    kept = []
    for path in folder.glob(f"{FILE_PREFIX}*.txt"):
        try:
            stat = path.stat()
        except OSError:
            continue
        kept.append((stat.st_mtime, path.name, stat.st_size, path))
    kept.sort()
    used = sum(entry[2] for entry in kept)
    for _mtime, _name, file_size, path in kept:
        if used + size <= total_bytes:
            break
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        used -= file_size


def _cut_note(max_raw: int, field: str, part: bool) -> str:
    """The note a cut ``raw_output`` ends with: where the rest of it is."""
    if field.startswith(_NOT_KEPT):
        return f"\n... [cut at {max_raw} characters; the whole output was {field}]"
    if part:
        return f"\n... [cut at {max_raw} characters; {field} holds its head and tail]"
    return f"\n... [cut at {max_raw} characters; the whole output is in {field}]"


def _part_note(field: str) -> str:
    """The note an uncut but partial ``raw_output`` ends with."""
    if field.startswith(_NOT_KEPT):
        return f"\n... [this is the head and tail of the output; the rest was {field}]"
    return f"\n... [this is the head and tail of the output; {field} holds the same]"


def write_once(folder: Path, content: bytes) -> Path:
    """Write *content* under its content name in *folder*, unless it is there.

    A file already under the name is left as it is, its date included: the
    name says its bytes are these. A new file is written whole, through a
    temporary name, so no reader ever finds a part of it under the name.

    Args:
        folder: The Session folder.
        content: The file's bytes.

    Returns:
        The file's absolute path.

    Raises:
        OSError: The folder could not be made or the file not written.
    """
    return preserved.write_once_private(folder, file_name(content), content)
