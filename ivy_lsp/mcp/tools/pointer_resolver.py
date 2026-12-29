"""The pointer resolver: what a citation's pointer names, read now.

Every citation names its store and its home, never a bare id. :func:`resolve`
reads what one pointer names and returns its bytes, or an :class:`Unresolvable`
saying why not. It never raises on a pointer, however malformed: a claim that
was made is never silently trusted and never silently dropped.

- A journal row, ``{home, event_id}``: the home's live journal, then its
  archive. Its bytes are the row's payload, serialized by
  :func:`payload_bytes`, the form a stored payload copy is compared in.
- A preserved output, ``{digest, size, sub_kind}``: the citing home's store,
  checked against both its digest and its size.
- A determination, ``{home, id}``: its record file, as stored.
- A file, ``{path[, commit, lines, dirty, digest]}``: the path relative to the
  workspace root, at its commit when it names one, else as it is today; a
  dirty file resolves only while its bytes still match its digest. ``lines``
  is ``N`` or ``N-M``, counted from 1.
- A question row, ``{row_id, log}`` in the Question record of the session
  ``log`` names, a sibling of this process's Session folder; or
  ``{row_id, home}`` in that home's Question history. Its bytes are the row as
  JSON.

The Derivation dossier resolves every pointer again through this module, and
the record writers resolve theirs here at write time.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ivy_lsp.mcp.tools.record_reader import closed_fault
from ivy_lsp.mcp.tools.record_schema import (
    PRESERVED_DIR,
    PRESERVED_SUB_KINDS,
    RECORD_ID_RE,
    RECORD_KINDS,
)
from ivy_lsp.mcp.tools.workflow_state import (
    _JOURNAL_ARCHIVE_DIR,
    JournalUnreadableError,
    _journal_file,
    _load_entries,
    _resolve_protocol_dir,
    _state_dir,
)

_GIT_TIMEOUT_S = 2.0
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_LINES_RE = re.compile(r"^(\d+)(?:-(\d+))?$")
_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_RECORD_GLOB = "questions.jsonl*"
_HISTORY_GLOB = "askuserquestion-log.jsonl*"
#: Passed for ``session_folder`` when the caller has none to name: this
#: process's own Session folder is looked up.
OWN_SESSION = object()


@dataclass(frozen=True)
class Unresolvable:
    """Why a pointer does not resolve now.

    Attributes:
        reason: One sentence, without the ``unresolvable now:`` prefix.
    """

    reason: str


def payload_bytes(payload: Any) -> bytes:
    """A journal row's payload as the bytes a payload copy is compared in.

    Keys are sorted, so a copy and its row compare equal whatever order each
    was written in.
    """
    return yaml.safe_dump(
        payload, sort_keys=True, allow_unicode=True, default_flow_style=False
    ).encode("utf-8")


def resolve(
    ctx: Any,
    kind: str,
    pointer: Any,
    *,
    home: str,
    session_folder: Any = OWN_SESSION,
) -> bytes | Unresolvable:
    """Read what ``pointer`` names.

    Args:
        ctx: The tool context; its workspace root locates the homes and files.
        kind: The citation's kind.
        pointer: The citation's pointer.
        home: The home of the record that holds the citation; a preserved
            output's pointer names no home and is read there.
        session_folder: This process's Session folder, whose siblings are
            other sessions' folders; None when none is visible. Omitted, it
            is looked up.

    Returns:
        The bytes the pointer names, or why it does not resolve now.
    """
    if not isinstance(pointer, dict):
        return Unresolvable(f"a {kind} pointer must be a mapping; got {pointer!r}")
    try:
        if kind == "journal_row":
            return _journal_row(ctx, pointer)
        if kind == "preserved_output":
            return _preserved_output(ctx, pointer, home)
        if kind == "determination":
            return _determination(ctx, pointer)
        if kind == "file":
            return _file(ctx, pointer)
        if kind == "question_record":
            if session_folder is OWN_SESSION:
                session_folder = _own_session_folder()
            return _question_row(ctx, pointer, session_folder)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return Unresolvable(f"{kind} unreadable: {_unread(exc)}")
    return Unresolvable(f"a {kind} citation names nothing a pointer can be read from")


def _unread(exc: Exception) -> str:
    """Why the target was not read; a closed one is named with what to open."""
    return _what_to_open(exc) or str(exc).splitlines()[0]


def _what_to_open(exc: Exception) -> str | None:
    """The closed folder or file behind *exc* and the remedy; None for another error."""
    fault = closed_fault(exc.__cause__ or exc)
    return f"{fault[0]}. {fault[1]}" if fault else None


def _own_session_folder() -> Path | None:
    from ivy_lsp.mcp.tools.full_output import session_folder

    return session_folder()


def _home_state(ctx: Any, home: Any) -> str | Unresolvable:
    if not isinstance(home, str) or not home:
        return Unresolvable(f"the pointer names no home: {home!r}")
    protocol_dir = _resolve_protocol_dir(ctx, home)
    if protocol_dir is None:
        return Unresolvable(f"home {home!r} names no directory under protocol-testing/")
    return _state_dir(protocol_dir)


def journal_payload(ctx: Any, pointer: Any) -> Any:
    """The payload of the journal row ``pointer`` names, as the mapping it was written.

    This is the copy a writer keeps beside a journal-row citation; :func:`resolve`
    serializes the same payload for a comparison.

    Args:
        ctx: The tool context; its workspace root locates the home.
        pointer: A ``journal_row`` pointer, ``{home, event_id}``.

    Returns:
        The row's payload, or an :class:`Unresolvable` saying why it was not read.
    """
    if not isinstance(pointer, dict):
        return Unresolvable(f"a journal_row pointer must be a mapping; got {pointer!r}")
    try:
        return _journal_payload(ctx, pointer)
    except (OSError, ValueError) as exc:
        return Unresolvable(f"journal_row unreadable: {_unread(exc)}")


def _journal_row(ctx: Any, pointer: dict) -> bytes | Unresolvable:
    payload = _journal_payload(ctx, pointer)
    if isinstance(payload, Unresolvable):
        return payload
    return payload_bytes(payload)


def _journal_payload(ctx: Any, pointer: dict) -> Any:
    state = _home_state(ctx, pointer.get("home"))
    if isinstance(state, Unresolvable):
        return state
    event_id = pointer.get("event_id")
    files = [_journal_file(state)]
    archive = os.path.join(state, _JOURNAL_ARCHIVE_DIR)
    if os.path.isdir(archive):
        files += [os.path.join(archive, n) for n in sorted(os.listdir(archive))]
    problems = []
    for path in files:
        try:
            entries = _load_entries(path)
        except JournalUnreadableError as exc:
            problems.append(_what_to_open(exc) or str(exc))
            continue
        for entry in entries:
            if isinstance(entry, dict) and entry.get("event_id") == event_id:
                return entry.get("payload")
    reason = f"no event {event_id} in the {pointer['home']} journal or its archive"
    if problems:
        # One closed folder keeps every file in it from being read: it is named once.
        reason += f" ({'; '.join(dict.fromkeys(problems))})"
    return Unresolvable(reason)


def _preserved_output(ctx: Any, pointer: dict, home: str) -> bytes | Unresolvable:
    sub_kind, digest, size = (pointer.get(k) for k in ("sub_kind", "digest", "size"))
    if sub_kind not in PRESERVED_SUB_KINDS:
        return Unresolvable(f"{sub_kind!r} is not a preserved sub-kind")
    if not (isinstance(digest, str) and _DIGEST_RE.fullmatch(digest)):
        return Unresolvable(f"{digest!r} is not a SHA-256 digest")
    state = _home_state(ctx, home)
    if isinstance(state, Unresolvable):
        return state
    path = os.path.join(state, PRESERVED_DIR, sub_kind, digest)
    try:
        with open(path, "rb") as f:
            content = f.read()
    except FileNotFoundError:
        return Unresolvable(f"no preserved {sub_kind} {digest} in home {home}")
    if hashlib.sha256(content).hexdigest() != digest:
        return Unresolvable(
            f"the preserved {sub_kind} {digest} no longer matches its digest"
        )
    if size != len(content):
        return Unresolvable(
            f"the preserved {sub_kind} {digest} holds {len(content)} bytes, "
            f"its size says {size}"
        )
    return content


def _determination(ctx: Any, pointer: dict) -> bytes | Unresolvable:
    did = pointer.get("id")
    if not (
        isinstance(did, str) and RECORD_ID_RE.fullmatch(did) and did.startswith("d-")
    ):
        return Unresolvable(f"{did!r} is not a determination id")
    state = _home_state(ctx, pointer.get("home"))
    if isinstance(state, Unresolvable):
        return state
    path = os.path.join(state, RECORD_KINDS["determination"][1], f"{did}.yaml")
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return Unresolvable(f"no determination {did} in home {pointer['home']}")


def _git_bytes(cwd: str, *args: str) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, check=True, timeout=_GIT_TIMEOUT_S
    ).stdout


def _file(ctx: Any, pointer: dict) -> bytes | Unresolvable:
    rel = pointer.get("path")
    if not isinstance(rel, str) or not rel.strip():
        return Unresolvable("the file pointer names no path")
    target = os.path.join(getattr(ctx, "root", None) or "", rel)
    commit = pointer.get("commit")
    if commit:
        folder = os.path.dirname(target)
        while folder and not os.path.isdir(folder):
            folder = os.path.dirname(folder)
        top = _git_bytes(folder or ".", "rev-parse", "--show-toplevel").decode().strip()
        in_repo = os.path.relpath(os.path.realpath(target), os.path.realpath(top))
        try:
            content = _git_bytes(top, "show", f"{commit}:{in_repo}")
        except subprocess.CalledProcessError:
            return Unresolvable(f"no {in_repo} at commit {commit}")
    else:
        try:
            with open(target, "rb") as f:
                content = f.read()
        except FileNotFoundError:
            return Unresolvable(f"no file {rel}")
        if pointer.get("dirty") and pointer.get("digest"):
            if hashlib.sha256(content).hexdigest() != pointer["digest"]:
                return Unresolvable(
                    f"{rel} no longer matches the digest it was cited with"
                )
    lines = pointer.get("lines")
    if lines is None:
        return content
    match = _LINES_RE.fullmatch(str(lines).strip())
    if match is None:
        return Unresolvable(f"lines {lines!r} is not N or N-M")
    first = int(match.group(1))
    last = int(match.group(2) or first)
    every = content.splitlines(keepends=True)
    if first < 1 or last < first or last > len(every):
        return Unresolvable(f"lines {lines} are outside {rel}'s {len(every)} lines")
    return b"".join(every[first - 1 : last])


def _question_row(
    ctx: Any, pointer: dict, session_folder: Path | None
) -> bytes | Unresolvable:
    row_id = pointer.get("row_id")
    if "log" in pointer:
        log = pointer["log"]
        if not (isinstance(log, str) and _SESSION_RE.fullmatch(log)):
            return Unresolvable(f"{log!r} is not a session id")
        if session_folder is None:
            return Unresolvable("no Session folder is visible to the engine")
        files = sorted(Path(session_folder).parent.joinpath(log).glob(_RECORD_GLOB))
        where = f"the Question record of session {log}"
    else:
        state = _home_state(ctx, pointer.get("home"))
        if isinstance(state, Unresolvable):
            return state
        files = sorted(Path(state).glob(_HISTORY_GLOB))
        where = f"the Question history of home {pointer['home']}"
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("id") == row_id:
                return json.dumps(row, sort_keys=True, ensure_ascii=False).encode(
                    "utf-8"
                )
    return Unresolvable(f"no row {row_id} in {where}")
