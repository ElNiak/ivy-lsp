"""The whole result of a reply that leaves part of it out, and the line naming it.

An ivy-tools reply is slim. A handler cuts a long list to ``max_items`` (or
``limit``); a formatter shows the first rows of a long table; and the body is
cut at ``max_result_chars``. Each cut says what it left out and how much,
where it cuts. A reply that left anything out also ends with one **closing
line** saying where the **whole result** is:

- the preserved output the reply header's ``**Preserved**`` line names, when
  the handler kept the whole in its protocol's preserved store (a coverage
  result, a verify or compile output, an IUT run, an ``ivy_rfc`` section);
- otherwise a ``<tool>-result-<12 hex>.json`` file at the top level of the
  session's Session folder, written here, whose path the result's
  :data:`FIELD` carries; or the reason none was written.

The file holds the uncut result: the lists a handler cut, restored from the
copies it remembered (:func:`remember_uncut`), as sorted-key JSON indented one
level per depth (:func:`document`), so a client can page through it. The 12
hex digits start the SHA-256 of its bytes, so the same result returned again
names the file already there. The kind keeps a bound of its own in each
Session folder, with ``ivy_verify``'s full output's two numbers: a total size,
the oldest written file removed first, and a largest single file, beyond
which nothing is written and the closing line says so.

The session's own MCP server writes the file. The server that ran a delegated
call keeps nothing: its delegator asks for the uncut lists in the call's
``_meta`` (:data:`META_KEY`), the host hands them back under
:data:`UNCUT_KEY`, and the delegator keeps the whole in its own Session
folder. A list a host cut without handing it back is named as not kept.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
from pathlib import Path
from typing import Any

from ivy_lsp.infra.utils import response_cap
from ivy_lsp.mcp.tools import full_output, preserved

# Both live with the size backstop, below the layers that cut a list; a handler
# names them here, beside the whole result they feed.
UNCUT_KEY = response_cap.UNCUT_KEY
remember_uncut = response_cap.remember_uncut

#: The result field naming the whole result's file, or why none was written.
FIELD = "whole_result"

#: The ``_meta`` key a delegator sends: ``true`` asks for :data:`UNCUT_KEY`.
META_KEY = "ivy-lsp/whole-result"

#: The file name's middle, between the tool's name and the digest.
FILE_INFIX = "-result-"

#: Every reason starts so; a kept file's field is its absolute path.
NOT_KEPT = "not kept: "

REASON_NO_SESSION = (
    f"{NOT_KEPT}no session resolved, so this server has no Session folder"
)
REASON_HOST_CUT = (
    f"{NOT_KEPT}the server that ran the tool cut a list before handing the "
    "result back, and sent no uncut copy"
)
REASON_ON_HTTP = (
    f"{NOT_KEPT}this server answered a delegated call; the server that "
    "delegated it keeps the whole result"
)

#: Whether the call being answered came from a delegator that asked for the
#: uncut lists (:data:`META_KEY`), set by ``safe_tool`` at the start of each
#: call (:func:`note_request`).
asked: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ivy_whole_result_asked", default=False
)


def asked_by(mcp_ctx: Any) -> bool:
    """Whether this call's ``_meta`` asks for the uncut lists.

    Args:
        mcp_ctx: The FastMCP context of the call, or ``None``.

    Returns:
        True when the call's ``_meta`` carries :data:`META_KEY` set to ``true``.
    """
    meta = getattr(full_output.request_context(mcp_ctx), "meta", None)
    if meta is None:
        return False
    extra = getattr(meta, "model_extra", None) or {}
    return extra.get(META_KEY) is True


def note_request(mcp_ctx: Any) -> None:
    """Record in :data:`asked` whether this call's delegator asked for the uncut lists.

    Args:
        mcp_ctx: The FastMCP context of the call, or ``None``.
    """
    asked.set(asked_by(mcp_ctx))


def whole_of(result: dict[str, Any]) -> dict[str, Any]:
    """The uncut result: *result* with every remembered list put back.

    Args:
        result: The tool's result, cut.

    Returns:
        A new dict; *result* is left as it is.
    """
    whole = {key: value for key, value in result.items() if key != UNCUT_KEY}
    for key, value in (result.get(UNCUT_KEY) or {}).items():
        whole[key] = value
    return whole


def document(whole: Any) -> bytes:
    """A whole result's bytes: sorted-key JSON, indented one level per depth.

    Equal results are equal bytes, so a result returned again names the file
    already there. A value JSON cannot hold is written as its ``str``.

    Args:
        whole: The uncut result.

    Returns:
        The UTF-8 bytes, ending with a newline.
    """
    text = json.dumps(whole, sort_keys=True, indent=1, default=str, ensure_ascii=False)
    return (text + "\n").encode("utf-8")


def file_name(tool: str, content: bytes) -> str:
    """The name of the file holding *content*: ``<tool>-result-<12 hex>.json``.

    Args:
        tool: The tool whose result it is.
        content: The file's bytes.

    Returns:
        The file name.
    """
    return f"{tool}{FILE_INFIX}{hashlib.sha256(content).hexdigest()[:12]}.json"


def keep(
    tool: str,
    result: dict[str, Any],
    *,
    folder: Path | None,
    max_file_bytes: int,
    total_bytes: int,
) -> str:
    """Write *result*'s whole to a file in *folder* and set its :data:`FIELD`.

    The remembered lists (:data:`UNCUT_KEY`) are put back in the file and
    removed from *result*.

    Args:
        tool: The tool whose result it is.
        result: The tool's result, cut; changed in place.
        folder: This session's Session folder, or ``None`` when unresolved.
        max_file_bytes: The largest single file.
        total_bytes: The kind's total in one Session folder.

    Returns:
        The field's value: the file's absolute path, or a sentence starting
        :data:`NOT_KEPT`.
    """
    content = document(whole_of(result))
    result.pop(UNCUT_KEY, None)
    if folder is None:
        field = REASON_NO_SESSION
    elif len(content) > max_file_bytes:
        field = (
            f"{NOT_KEPT}it is {len(content)} bytes, over the Session folder's "
            f"largest-file bound of {max_file_bytes} bytes"
        )
    else:
        name = file_name(tool, content)
        try:
            if not (folder / name).exists():
                _make_room(folder, len(content), total_bytes)
            field = str(preserved.write_once_private(folder, name, content))
        except OSError as exc:
            field = f"{NOT_KEPT}writing it to {folder} failed: {exc}"
    result[FIELD] = field
    return field


def _make_room(folder: Path, size: int, total_bytes: int) -> None:
    """Remove the oldest written whole results until *size* more bytes fit.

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
    for path in folder.glob(f"*{FILE_INFIX}*.json"):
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


def host_cut_unsent(result: dict[str, Any]) -> bool:
    """Whether *result* says a list was cut before it got here, with no uncut copy.

    A cut list's result carries ``truncated`` or a ``<list>_truncated`` flag;
    a handler that remembers it carries :data:`UNCUT_KEY` too. A flag alone
    is a cut this server cannot undo: a host's that was not asked, or one
    older than this rule.

    Args:
        result: The tool's result.

    Returns:
        True when a cut flag is set and no list was remembered.
    """
    if UNCUT_KEY in result:
        return False
    return any(
        value is True and (key == "truncated" or str(key).endswith("_truncated"))
        for key, value in result.items()
    )


def closing_line(
    *,
    cut_at: int | None,
    length: int,
    field: str | None,
    preserved_above: bool,
) -> str:
    """The closing line of a reply that left part of its result out.

    One grammar, which the plugin's reader matches: ``Cut at N of M
    characters. `` when the body cut fired, then where the whole result is.

    Args:
        cut_at: The body cut's length, or ``None`` when the body is whole.
        length: The body's length before the cut.
        field: The :data:`FIELD` value of a Session-folder keep, or a reason.
        preserved_above: The whole is the preserved output the header names.

    Returns:
        The line, with the rule above it.
    """
    head = f"Cut at {cut_at} of {length} characters. " if cut_at is not None else ""
    if preserved_above:
        where = "The whole result is the preserved output named above."
    elif field is None or field.startswith(NOT_KEPT):
        why = (field or REASON_NO_SESSION)[len(NOT_KEPT) :]
        where = f"The whole result was not kept: {why}."
    else:
        size = Path(field).stat().st_size if Path(field).is_file() else 0
        where = f"The whole result: `{field}` ({size} bytes, JSON)."
    return f"\n\n---\n*{head}{where}*"
