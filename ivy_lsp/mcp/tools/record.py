"""The record action: one act on a home's record of determinations, tickets and efforts.

``ivy_workflow_state(action="record", act=...)`` dispatches here. Each
determination, ticket or effort is one YAML file in the home's state directory (see
:mod:`ivy_lsp.mcp.tools.record_schema`). Every act runs inside the home's record
lock: it reads what it checks, refuses or writes the record file through a
``.tmp`` temporary and a rename, and then, for a ticket's open, claim, release
or close, appends that act's journal row inside the same hold. A failed row
warns and does not undo the act: the record file is the record. An effort's
acts write no journal row.

The engine has no session identity. A claim's session, and the author of a
session's note, release or amendment, are written null; the plugin's stamping
hook fills them from the ids this action returns. Refusing an act on a ticket
another session has claimed is the plugin's caller check, not this module's:
the engine refuses only what it can judge without knowing its caller, such as a
second claim or a claim of a blocked ticket.

An act made for the user (``by: "user"``) is written by the model after the
user's answer, and must cite that answer's question record (``record_id``);
the engine refuses one that cites none. Opening, closing or re-aiming an
effort and deferring a work ticket are the user's acts only.

A ticket opened here may name its subject and cite the sources it came from,
each a file at the commit that held it; those citations stand beside the
user's question record in the ticket's opened citations.

A determination written here is the model's own choice, or a question a tool
result settled (``decider``: ``model`` or ``tool``). A user's determination is
the question recorder's, from the question's framing, and a gate's is the gate
tally writer's, so neither decider is taken. The determination's session id and
AI stamp are written null for the stamping hook; its source version stamp is
computed here. A determination is amended in place and keeps what it displaced:
a later ``determine`` naming ``supersedes`` supersedes heads of the same home,
``withdraw`` takes the model's answer back and opens its question again, and
``correct`` replaces the subject. Each writes everything inside one hold of the
record lock, the determination's pointer row (``decision``) last.

The text the model produced, passed as ``ai_output``, is kept in the home's
preserved-output store and cited by digest. A determination that cites a
preserved AI output carries all five certification checks: each check a caller
cites, under each check's fixed runners, and ``not verified: not run at
settling`` for the rest; beside the AI output, a prompt citation, which this
action cannot hold, so it is cited as not preserved unless the caller cites one.
``attach`` appends late evidence to a determination already written: no
amendment, no history entry and no journal row.

Every subject an act writes keeps its file in one form, through
:mod:`ivy_lsp.mcp.tools.workspace_file`: relative to the Workspace root under it,
absolute outside it, a file given in another form placed from its candidates and
one no candidate names written as given; the reply's warnings say which. A ``file``
citation's path, a close's findings path included, is placed the same way through
the pointer resolver, as given first. A correction stamps the new subject again and
keeps the stamp it displaced.

Every pointer an act cites is resolved when the act writes it, through
:mod:`ivy_lsp.mcp.tools.pointer_resolver`: a journal row in the named home's
live journal or its archive, a preserved output in this home's store, a
determination, a file as given, a question row. One that does not resolve is
kept, marked ``unresolved`` with the reason, and warned about; the act is still
written. A journal-row citation keeps a copy of the row's payload as it was when
cited. A user's question-record citation names no session, which the engine
cannot know, so it is left to the stamping hook to complete and resolve. A file
pointer at a commit costs a ``git`` call, inside the record lock.
"""

from __future__ import annotations

import errno
import json
import os
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ivy_lsp.infra.utils.closed_path import closed_fault
from ivy_lsp.infra.utils.git_reads import git_text
from ivy_lsp.infra.utils.protocol_names import identifier_problem
from ivy_lsp.infra.utils.protocol_store import LeadsOut, in_its_protocol
from ivy_lsp.infra.utils.serialization import (
    UNREADABLE_YAML_ERRORS,
    dump_record,
    load_record,
    unreadable_yaml_reason,
)
from ivy_lsp.infra.utils.workspace_bounds import real_path_in_workspace
from ivy_lsp.mcp.tools import error_response, invalid_argument, pointer_resolver
from ivy_lsp.mcp.tools.journal_locking import record_lock
from ivy_lsp.mcp.tools.plugin_snapshot import BUNDLE, snapshot_identity
from ivy_lsp.mcp.tools.preserved import preserve
from ivy_lsp.mcp.tools.record_reader import (
    is_claimed,
    is_closed,
    is_open_effort,
    not_the_record_of,
    read_records,
    record_names,
)
from ivy_lsp.mcp.tools.record_schema import (
    CERTIFICATION_RUNNERS,
    FORBIDDEN_RUNNER,
    NOT_RUN_AT_SETTLING,
    NOT_VERIFIED,
    PRESERVED_SUB_KINDS,
    RECORD_ID_RE,
    RECORD_KINDS,
    RECORD_SCHEMA,
    RECORD_VALUE_ENUMS,
    new_record_id,
)
from ivy_lsp.mcp.tools.workflow_state import (
    _append_journal_entries,
    _dump_yaml_atomic,
    _ensure_state_dir,
    _folder_fault,
    _journal_entry,
    _leads_nowhere,
    _read_active_state,
    _resolve_protocol_dir,
    _state_dir,
    _validate_payload_values,
    _write_destination,
    _write_fault,
)
from ivy_lsp.mcp.tools.workspace_file import place, place_subject

_BY = ("session", "user")
_TICKET_KINDS = RECORD_VALUE_ENUMS["ticket.kind"]
_CLOSE_WORDS = RECORD_VALUE_ENUMS["close.word"]
#: Ticket kinds whose done close must cite what settled them.
_CITED_ON_DONE = ("question", "research")


_TOOL = "ivy_workflow_state"


class _Refused(Exception):
    """An act refused before anything is written; the message says why.

    The call is what must change: an argument, or the record it names.
    """


class _HomeFault(_Refused):
    """An act refused for what the home holds on disk, which no argument changes.

    A record or a folder there cannot be read or written, or holds a value the
    act may not replace.
    """


@dataclass
class _Act:
    ctx: Any
    home: str
    state_dir: str
    fields: dict
    by: str
    record_id: str | None
    now: str
    warnings: list[str] = field(default_factory=list)
    event_ids: list[str] = field(default_factory=list)
    #: Result fields beyond the common ones, such as the tickets a
    #: determination opened, for the stamping hook and the caller.
    extra: dict = field(default_factory=dict)

    @property
    def author(self) -> str | None:
        """A note's or history entry's author: ``user``, or null for the stamp."""
        return "user" if self.by == "user" else None

    def user_citations(self) -> list[dict]:
        """The user's question record, cited by every act made for the user."""
        if self.by != "user":
            return []
        return [self.citation("question_record", {"row_id": self.record_id})]

    def citation(self, kind: str, pointer: dict) -> dict:
        return {
            "kind": kind,
            "pointer": pointer,
            "attached_at": self.now,
            "attached_by": self.author,
            "at_settling": True,
        }

    def text(self, key: str) -> str:
        value = self.fields.get(key)
        if not isinstance(value, str) or not value.strip():
            raise _Refused(f"act needs '{key}': a non-empty string")
        return value

    def user_only(self, what: str) -> None:
        if self.by != "user":
            raise _Refused(
                f"{what} is the user's act: pass by='user' and the record_id of "
                "the question record holding the user's answer"
            )


def handle_record(
    ctx: Any, protocol: str | None, act: str | None, state: str | dict | None
) -> dict:
    """Run one record act on the home ``protocol`` names.

    Args:
        ctx: The tool context; its workspace root locates the homes.
        protocol: The home: a protocol name or ``plugin``. Required.
        act: One of :data:`_ACTS`.
        state: The act's fields, a dict or a JSON object string.

    Returns:
        On success ``success``, ``protocol_dir``, ``act``, ``record_id`` (the
        determination, ticket or effort acted on), ``ticket_id`` on a ticket
        act, ``at`` (the act's one timestamp, carried by every field it wrote,
        so the stamping hook fills only this act's null session fields),
        ``journal_event_ids`` (empty when no row was written) and any
        ``warnings``. A determination act adds ``determination_id`` and, when
        it wrote them, ``superseded_ids`` (the heads a supersession marked),
        ``gap_ticket_ids`` (one question ticket per gap) and
        ``question_ticket_id`` (the ticket a withdrawal reopened or opened);
        ``attach`` adds ``determination_id``. A refusal is an error
        reply naming the reason, ERROR ``invalid_argument`` unless the home's
        own files are at fault; it writes nothing.
    """
    if act not in _ACTS:
        return invalid_argument(
            _TOOL, f"Unknown act {act!r}. Valid: {', '.join(_ACTS)}."
        )
    fields: Any = state if state is not None else {}
    if isinstance(fields, str):
        try:
            fields = json.loads(fields) if fields.strip() else {}
        except json.JSONDecodeError as exc:
            return invalid_argument(
                _TOOL, f"Invalid JSON in 'state' (the act's fields): {exc}"
            )
    if not isinstance(fields, dict):
        return invalid_argument(
            _TOOL, "'state' (the act's fields) must be a JSON object."
        )

    by = fields.get("by", "session")
    if by not in _BY:
        return invalid_argument(
            _TOOL, f"'by' must be one of {', '.join(_BY)}; got {by!r}."
        )
    record_id = fields.get("record_id")
    if by == "user" and not (isinstance(record_id, str) and record_id.strip()):
        return invalid_argument(
            _TOOL,
            "A user's act must cite the user's answer: pass 'record_id', the id of "
            "the question record holding it.",
        )

    protocol_dir, refusal = _write_destination(ctx, protocol)
    if refusal is not None:
        return refusal
    assert protocol_dir is not None and protocol is not None

    a = _Act(
        ctx=ctx,
        home=protocol,
        state_dir=_ensure_state_dir(protocol_dir),
        fields=fields,
        by=by,
        record_id=record_id if by == "user" else None,
        now=datetime.now(timezone.utc).isoformat(),
    )
    try:
        with record_lock(a.state_dir):
            kind, rid = _ACTS[act](a)
    except _HomeFault as exc:
        return error_response(f"{act} refused: {exc}")
    except _Refused as exc:
        return invalid_argument(_TOOL, f"{act} refused: {exc}")

    result: dict[str, Any] = {
        "success": True,
        "protocol_dir": protocol_dir,
        "act": act,
        "record_id": rid,
        "at": a.now,
        "journal_event_ids": a.event_ids,
    }
    if kind == "ticket":
        result["ticket_id"] = rid
    result.update(a.extra)
    if a.warnings:
        result["warnings"] = a.warnings
    return result


# ---------------------------------------------------------------------------
# Reading and writing records
# ---------------------------------------------------------------------------


def _record_path(state_dir: str, kind: str, rid: Any) -> str:
    prefix, directory = RECORD_KINDS[kind]
    if not (
        isinstance(rid, str) and RECORD_ID_RE.fullmatch(rid) and rid.startswith(prefix)
    ):
        raise _Refused(f"{rid!r} is not a {kind} id ({prefix} and 12 hex characters)")
    return os.path.join(state_dir, directory, f"{rid}.yaml")


def _read(state_dir: str, kind: str, rid: Any) -> dict:
    path = _record_path(state_dir, kind, rid)
    try:
        with open(in_its_protocol(path), encoding="utf-8") as f:
            record = load_record(f)
    except UNREADABLE_YAML_ERRORS as exc:
        if isinstance(exc, FileNotFoundError) and not _leads_nowhere(path):
            raise _Refused(f"no {kind} {rid} in this home") from None
        fault = _folder_fault(os.path.dirname(path)) or closed_fault(exc)
        if fault is not None:
            why, remedy = fault
            raise _HomeFault(
                f"{why}, so {kind} {rid} cannot be read. {remedy}"
            ) from None
        reason = unreadable_yaml_reason(exc)
        raise _HomeFault(f"{kind} {rid} is unreadable: {reason}") from None
    problem = not_the_record_of(path, record)
    if problem is not None:
        raise _HomeFault(f"{kind} {rid} is unreadable: {problem}")
    return record


def _write(state_dir: str, kind: str, record: dict) -> None:
    _dump_yaml_atomic(
        _record_path(state_dir, kind, record["id"]), record, write=dump_record
    )


def _is_locked(path: str) -> bool:
    """Whether the system lets nobody change the file at *path* (an immutable flag).

    A rename replaces a file whatever the file's own permissions are, so a file that
    is only read-only (``EACCES``) is not locked. Opening it changes nothing in it.
    """
    try:
        os.close(os.open(path, os.O_WRONLY | os.O_NOFOLLOW))
    except OSError as exc:
        return exc.errno == errno.EPERM
    return False


def _refuse_unwritable(a: _Act, kind: str, *replaced: str) -> None:
    """Refuse an act that writes records of *kind* where they cannot be written.

    Called before the act's first write, so that a refused act leaves nothing.

    Args:
        a: The act.
        kind: ``determination``, ``ticket`` or ``effort``.
        replaced: The ids of the records on disk that the act writes again.
    """
    fault = _write_fault(os.path.join(a.state_dir, RECORD_KINDS[kind][1]))
    if fault is not None:
        why, remedy = fault
        raise _HomeFault(
            f"{why}, so no {kind} can be filed in the home of protocol '{a.home}'. "
            f"{remedy} Nothing was written."
        )
    for rid in replaced:
        path = _record_path(a.state_dir, kind, rid)
        if _is_locked(path):
            raise _HomeFault(
                f"{path} is locked against any change, so {kind} {rid} cannot be "
                "written again. Unlock the file. Nothing was written."
            )


def _refuse_wrong_value(kind: str, record: dict, key: str, shape: str) -> None:
    """Refuse to write over a value under *key* that is not *shape*, unless it is null.

    Called once the record's own reader has said that the value does not count.
    """
    if record.get(key) is not None:
        raise _HomeFault(
            f"{kind} {record['id']} holds a '{key}' that is not {shape}, and it is "
            f"not replaced: correct or remove it in the {kind}'s file"
        )


def _row(a: _Act, event_type: str, payload: dict) -> None:
    """Append a ticket act's journal row inside the record-lock hold.

    A failed row warns and does not undo the act.
    """
    if a.by == "user":
        payload["record_id"] = a.record_id
    payload = _validate_payload_values(event_type, payload, a.warnings)
    entry = _journal_entry(a.state_dir, event_type, payload)
    try:
        _append_journal_entries(a.state_dir, [entry], a.warnings)
    except Exception as exc:  # noqa: BLE001 -- the record already landed
        a.warnings.append(f"{event_type} journal row not written: {exc}")
        return
    a.event_ids.append(entry["event_id"])


def _blockers(value: Any) -> list[dict]:
    if not isinstance(value, list):
        raise _Refused("'blockers' must be a list of {home, id}")
    blockers = []
    for item in value:
        if not (isinstance(item, dict) and set(item) == {"home", "id"}):
            raise _Refused(f"a blocker is {{home, id}}; got {item!r}")
        problem = identifier_problem("home", item["home"])
        if problem is not None:
            raise _Refused(problem)
        _record_path("", "ticket", item["id"])
        blockers.append({"home": item["home"], "id": item["id"]})
    return blockers


def _open_blockers(a: _Act, ticket: dict) -> list[str]:
    """The blockers of ``ticket`` not known to be closed, as ``home/id``.

    A blocker in another home is read, never locked or written. One that cannot
    be read counts as open: a claim is never taken past an unknown blocker.
    """
    still_open = []
    for blocker in ticket.get("blockers") or []:
        home, bid = blocker.get("home"), blocker.get("id")
        if home == a.home:
            state_dir = a.state_dir
        else:
            home_dir = _resolve_protocol_dir(a.ctx, home)
            state_dir = _state_dir(home_dir) if home_dir else None
        try:
            closed = state_dir is not None and is_closed(
                _read(state_dir, "ticket", bid)
            )
        except _Refused:
            closed = False
        if not closed:
            still_open.append(f"{home}/{bid}")
    return still_open


def _cites(a: _Act, value: Any) -> tuple[list[dict], list[str]]:
    """Citation objects for a close, and the strings its journal row keeps.

    A determination id cites that determination in this home; any other string
    is a findings path, cited as a file, its path placed from the Workspace
    root, and the row keeps the placed path. A ticket or effort id has no
    citation kind: it is left out of the record with a warning.
    """
    if value is None:
        return [], []
    if not (isinstance(value, list) and all(isinstance(c, str) for c in value)):
        raise _Refused("'cites' must be a list of strings")
    objects = []
    row_cites = []
    for position, cite in enumerate(value, start=1):
        if RECORD_ID_RE.fullmatch(cite):
            if cite.startswith("d-"):
                objects.append(
                    a.citation("determination", {"home": a.home, "id": cite})
                )
            else:
                a.warnings.append(
                    f"cite {cite} left out of the close: a ticket or effort id "
                    "has no citation kind"
                )
            row_cites.append(cite)
        elif cite.strip():
            pointer = {"path": _placed_path(a, {"path": cite}, f"cite {position}")}
            objects.append(a.citation("file", pointer))
            row_cites.append(pointer["path"])
        else:
            row_cites.append(cite)
    return [
        _resolved(a, citation, position)
        for position, citation in enumerate(objects, start=1)
    ], row_cites


def _sources(a: _Act, value: Any) -> list[dict]:
    """A ticket's source citations, each a file at the commit that held it.

    Only a ``file`` citation is taken, and its pointer names the commit; a dirty
    mark and a digest describe a file in the working tree, which a source read
    at its commit is not. What passes is parsed and resolved as a
    determination's citations are.
    """
    if value is None:
        return []
    for item in value if isinstance(value, list) else []:
        if not (isinstance(item, dict) and "kind" in item):
            continue
        if item["kind"] != "file":
            raise _Refused(
                "a ticket cites only file citations, each at its commit; got a "
                f"{item['kind']!r} citation"
            )
        pointer = item.get("pointer")
        if not isinstance(pointer, dict):
            continue
        if "commit" not in pointer:
            raise _Refused(
                "a ticket's source file citation names its commit: "
                f"{{path, commit[, lines]}}; got {pointer!r}"
            )
        for key in ("dirty", "digest"):
            if key in pointer:
                raise _Refused(
                    f"a ticket's source file citation takes no '{key}': a file at "
                    "a commit is read as that commit holds it"
                )
    return _citations(a, value)


def _history(a: _Act, kind: str, displaced: Any, reason: str) -> dict:
    entry = {
        "kind": kind,
        "at": a.now,
        "by": a.author,
        "reason": reason,
        "displaced": displaced,
    }
    if a.by == "user":
        entry["citations"] = a.user_citations()
    return entry


def _named(a: _Act, kind: str) -> dict:
    """The record of *kind* that the act names by its ``<kind>_id`` and writes again."""
    rid = a.fields.get(f"{kind}_id")
    # Before the read: a closed folder is named with its remedy, not as a bad file.
    _refuse_unwritable(a, kind, rid)
    return _read(a.state_dir, kind, rid)


def _ticket_of(a: _Act) -> dict:
    """The ticket the act names by ``ticket_id``."""
    return _named(a, "ticket")


# ---------------------------------------------------------------------------
# Ticket acts
# ---------------------------------------------------------------------------


def _open_ticket(a: _Act) -> tuple[str, str]:
    kind = a.fields.get("kind")
    if kind not in _TICKET_KINDS:
        raise _Refused(
            f"'kind' must be one of {', '.join(_TICKET_KINDS)}; got {kind!r}"
        )
    text = a.text("text")
    blockers = _blockers(a.fields.get("blockers", []))
    effort = a.fields.get("effort")
    if effort is not None:
        _read(a.state_dir, "effort", effort)
    deferred = a.fields.get("deferred", False)
    if deferred:
        a.user_only("opening a ticket already deferred")
    subject = _placed_subject(a, _subject(a.fields.get("subject")))
    sources = _sources(a, a.fields.get("citations"))
    _refuse_unwritable(a, "ticket")

    tid = new_record_id("ticket")
    ticket: dict[str, Any] = {
        "id": tid,
        "kind": kind,
        "text": text,
        "opened_at": a.now,
        "opened_by": a.by,
        "blockers": blockers,
        "notes": [],
        "history": [],
    }
    if effort is not None:
        ticket["effort"] = effort
    if subject is not None:
        ticket["subject"] = subject
    opened = sources + a.user_citations()
    if opened:
        ticket["opened_citations"] = opened
    if deferred:
        ticket["deferral"] = {"on": a.now[:10], "citations": a.user_citations()}
    _write(a.state_dir, "ticket", ticket)
    _row(
        a,
        "ticket_opened",
        {
            "ticket_id": tid,
            "home": a.home,
            "kind": kind,
            "effort_id": effort,
            "by": a.by,
        },
    )
    return "ticket", tid


def _claim(a: _Act) -> tuple[str, str]:
    if a.by == "user":
        raise _Refused("a claim is a session's; the user does not claim")
    ticket = _ticket_of(a)
    tid = ticket["id"]
    if is_closed(ticket):
        raise _Refused(f"ticket {tid} is closed")
    if is_claimed(ticket):
        raise _Refused(
            f"ticket {tid} is already claimed, since {ticket['claim'].get('at')}"
        )
    _refuse_wrong_value("ticket", ticket, "claim", "a mapping")
    still_open = _open_blockers(a, ticket)
    if still_open:
        raise _Refused(f"ticket {tid} is blocked by {', '.join(still_open)}")
    ticket["claim"] = {"session_id": None, "at": a.now}
    _write(a.state_dir, "ticket", ticket)
    _row(a, "ticket_claimed", {"ticket_id": tid, "home": a.home})
    return "ticket", tid


def _release(a: _Act) -> tuple[str, str]:
    note = a.text("note")
    ticket = _ticket_of(a)
    tid = ticket["id"]
    if is_closed(ticket):
        raise _Refused(f"ticket {tid} is closed")
    if not is_claimed(ticket):
        _refuse_wrong_value("ticket", ticket, "claim", "a mapping")
        raise _Refused(f"ticket {tid} is not claimed")
    claim = ticket.pop("claim")
    ticket["notes"].append({"by": a.author, "at": a.now, "text": note})
    ticket["history"].append(_history(a, "release", claim, note))
    _write(a.state_dir, "ticket", ticket)
    _row(
        a,
        "ticket_released",
        {
            "ticket_id": tid,
            "home": a.home,
            "by": "user" if a.by == "user" else "holder",
            "holder_session_id": claim.get("session_id"),
        },
    )
    return "ticket", tid


def _close(a: _Act) -> tuple[str, str]:
    word = a.fields.get("word")
    if word not in _CLOSE_WORDS:
        raise _Refused(
            f"'word' must be one of {', '.join(map(repr, _CLOSE_WORDS))}; got {word!r}"
        )
    ticket = _ticket_of(a)
    tid = ticket["id"]
    if is_closed(ticket):
        raise _Refused(
            f"ticket {tid} is already closed ({ticket['close'].get('word')})"
        )
    _refuse_wrong_value("ticket", ticket, "close", "a mapping")
    citations, cites = _cites(a, a.fields.get("cites"))
    if word == "done" and ticket.get("kind") in _CITED_ON_DONE and not citations:
        raise _Refused(
            f"a done close of a {ticket.get('kind')} ticket cites what settled it: "
            "pass 'cites' (the determination id, or the findings path)"
        )
    close: dict[str, Any] = {
        "by": "user" if a.by == "user" else "holder",
        "at": a.now,
        "word": word,
        "citations": citations + a.user_citations(),
    }
    detail = a.fields.get("detail")
    if detail is not None:
        close["detail"] = detail
    ticket["close"] = close
    _write(a.state_dir, "ticket", ticket)
    _row(
        a,
        "ticket_closed",
        {
            "ticket_id": tid,
            "home": a.home,
            "word": word.replace(" ", "_"),
            "by": close["by"],
            "cites": cites,
        },
    )
    return "ticket", tid


def _note(a: _Act) -> tuple[str, str]:
    text = a.text("text")
    ticket = _ticket_of(a)
    ticket["notes"].append({"by": a.author, "at": a.now, "text": text})
    _write(a.state_dir, "ticket", ticket)
    return "ticket", ticket["id"]


def _amend_ticket(a: _Act) -> tuple[str, str]:
    changes: dict[str, Any] = {}
    if "text" in a.fields:
        changes["text"] = a.text("text")
    if "blockers" in a.fields:
        changes["blockers"] = _blockers(a.fields["blockers"])
    if not changes:
        raise _Refused("nothing to change: pass 'text' and/or 'blockers'")
    reason = a.fields.get("reason") or "not given"
    ticket = _ticket_of(a)
    for key, value in changes.items():
        ticket["history"].append(_history(a, key, ticket.get(key), reason))
        ticket[key] = value
    _write(a.state_dir, "ticket", ticket)
    return "ticket", ticket["id"]


def _defer(a: _Act) -> tuple[str, str]:
    a.user_only("deferring a ticket")
    ticket = _ticket_of(a)
    if ticket.get("kind") != "work":
        raise _Refused(
            f"only a work ticket is deferred; {ticket['id']} is a "
            f"{ticket.get('kind')} ticket"
        )
    ticket["deferral"] = {"on": a.now[:10], "citations": a.user_citations()}
    _write(a.state_dir, "ticket", ticket)
    return "ticket", ticket["id"]


# ---------------------------------------------------------------------------
# Effort acts (no journal rows)
# ---------------------------------------------------------------------------


def _open_effort(a: _Act) -> tuple[str, str]:
    a.user_only("opening an effort")
    goal = a.text("goal")
    fog = a.fields.get("fog", "")
    if not isinstance(fog, str):
        raise _Refused("'fog' must be a string")
    _refuse_unwritable(a, "effort")
    eid = new_record_id("effort")
    _write(
        a.state_dir,
        "effort",
        {
            "id": eid,
            "goal": goal,
            "fog": fog,
            "notes": [],
            "opened_at": a.now,
            "opened_by": "user",
            "opened_citations": a.user_citations(),
            "history": [],
        },
    )
    return "effort", eid


def _close_effort(a: _Act) -> tuple[str, str]:
    a.user_only("closing an effort")
    effort = _named(a, "effort")
    eid = effort["id"]
    if not is_open_effort(effort):
        raise _Refused(f"effort {eid} is already closed")
    _refuse_wrong_value("effort", effort, "closed_at", "a time")
    unreadable: list[str] = []
    tickets = read_records(a.state_dir, "ticket", unreadable)
    if unreadable:
        raise _HomeFault(
            f"effort {eid} may still hold open tickets that cannot be read: "
            + "; ".join(unreadable)
        )
    still_open = [
        tid for tid, t in tickets.items() if t.get("effort") == eid and not is_closed(t)
    ]
    if still_open:
        raise _Refused(
            f"effort {eid} still holds open tickets {', '.join(still_open)}: close "
            "each, or move it out, first"
        )
    effort.update(
        closed_at=a.now, closed_by="user", closed_citations=a.user_citations()
    )
    _write(a.state_dir, "effort", effort)
    return "effort", eid


def _set_goal(a: _Act) -> tuple[str, str]:
    a.user_only("changing an effort's goal")
    goal = a.text("goal")
    effort = _named(a, "effort")
    effort["history"].append(_history(a, "goal", effort.get("goal"), "not given"))
    effort["goal"] = goal
    _write(a.state_dir, "effort", effort)
    return "effort", effort["id"]


def _amend_effort(a: _Act) -> tuple[str, str]:
    fog = a.fields.get("fog")
    if fog is not None and not isinstance(fog, str):
        raise _Refused("'fog' must be a string")
    note = a.text("note") if "note" in a.fields else None
    if fog is None and note is None:
        raise _Refused("nothing to change: pass 'fog' and/or 'note'")
    effort = _named(a, "effort")
    if fog is not None:
        effort["history"].append(_history(a, "fog", effort.get("fog"), "not given"))
        effort["fog"] = fog
    if note is not None:
        effort["notes"].append({"by": a.author, "at": a.now, "text": note})
    _write(a.state_dir, "effort", effort)
    return "effort", effort["id"]


# ---------------------------------------------------------------------------
# Determinations and amendments
# ---------------------------------------------------------------------------

#: The deciders this action writes a determination for.
_DECIDERS = ("model", "tool")
#: Who writes a determination of each decider this action does not take.
_OTHER_WRITERS = {
    "user": "the question recorder, from the question's framing",
    "gate": "the gate tally writer, at the fan-out's completing return",
}
#: The citation kinds that hold a tool's own result; a tool determination
#: cites one of them as the result that settled its question.
_SETTLING_KINDS = ("journal_row", "preserved_output")
#: Each citation kind this action takes: its pointer's required and optional
#: keys. Whether a pointer resolves is checked when the act writes it
#: (:func:`_resolved`).
_POINTER_KEYS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "journal_row": (frozenset({"home", "event_id"}), frozenset()),
    "question_record": (frozenset({"row_id"}), frozenset({"log", "home"})),
    "determination": (frozenset({"home", "id"}), frozenset()),
    "file": (frozenset({"path"}), frozenset({"commit", "lines", "dirty", "digest"})),
    "preserved_output": (frozenset({"digest", "size", "sub_kind"}), frozenset()),
}
#: What an outcome names beside its check and result; a ``not verified``
#: reading needs none of them.
_OUTCOME_KEYS = ("runner", "access", "method", "pointer")
#: A check's free-text fields.
_CHECK_TEXT_KEYS = ("method", "missing", "anomaly", "diagnosis")
#: What each naming check names beside its pointer.
_NAMED_BY_CHECK = {
    "b1": "the file it compiled",
    "b2": "every predicate site carrying the subject's tag",
    "b5": "the test entry point",
}
#: The prompt citation beside an AI output this action cites: the engine never
#: sees the prompt that produced the output.
_NO_PROMPT = "not preserved: the record action holds no prompt"


def _not_for_user(a: _Act) -> None:
    if a.by == "user":
        raise _Refused(
            "a user's determination, withdrawal or correction is written by the "
            "question recorder, from the question's framing"
        )


def _optional_text(a: _Act, key: str) -> str | None:
    value = a.fields.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _Refused(f"'{key}' must be a non-empty string when given")
    return value


def _subject(value: Any, *, required: bool = False) -> dict | None:
    """A subject as the schema shapes it: ``{kind, value[, file]}``."""
    if value is None:
        if required:
            raise _Refused("'subject' is required: {kind, value[, file]}")
        return None
    shape = RECORD_SCHEMA["subject"]
    keys = set(value) if isinstance(value, dict) else set()
    if not (
        isinstance(value, dict)
        and set(shape["required"]) <= keys <= set(shape["required"] + shape["optional"])
        and all(isinstance(v, str) and v.strip() for v in value.values())
    ):
        raise _Refused(
            "'subject' is {kind, value[, file]} with non-empty strings; "
            f"got {value!r}"
        )
    kinds = RECORD_VALUE_ENUMS["subject.kind"]
    if value["kind"] not in kinds:
        raise _Refused(
            f"'subject' kind must be one of {', '.join(kinds)}; got {value['kind']!r}"
        )
    return dict(value)


def _placed_subject(a: _Act, subject: dict | None) -> dict | None:
    """The subject with its file stored from the Workspace root; the reply says how."""
    placed_subject, placed = place_subject(subject, getattr(a.ctx, "root", None))
    if placed is not None and placed.note is not None:
        a.warnings.append(f"subject file {placed.note}")
    return placed_subject


def _placed_path(a: _Act, pointer: dict, label: str) -> str:
    """A ``file`` pointer's path, placed through the resolver: as given first.

    A path that resolves as given is never re-rooted, and one at a commit is
    tried at that commit. A path no candidate resolves is kept as given, for
    the resolver to mark when the citation is resolved.
    """
    given = pointer.get("path")
    if not isinstance(given, str) or not given.strip():
        return given

    def resolves(full: str) -> bool:
        got = pointer_resolver.resolve(
            a.ctx,
            "file",
            {**pointer, "path": full},
            home=a.home,
            named_by_the_caller=True,
        )
        return not isinstance(got, pointer_resolver.Unresolvable)

    placed = place(given, getattr(a.ctx, "root", None), test=resolves)
    if placed.candidate is None:
        return given
    if placed.note is not None:
        a.warnings.append(f"{label} path {placed.note}")
    return placed.stored


def _alternatives(value: Any) -> list[dict]:
    if value is None:
        return []
    shape = RECORD_SCHEMA["alternative"]
    allowed = set(shape["required"] + shape["optional"])
    if not isinstance(value, list):
        raise _Refused(
            "'alternatives' must be a list of {text[, argument][, recommended]}"
        )
    alternatives = []
    for item in value:
        if not (
            isinstance(item, dict)
            and set(item) <= allowed
            and isinstance(item.get("text"), str)
            and item["text"].strip()
            and isinstance(item.get("argument", ""), str)
            and isinstance(item.get("recommended", False), bool)
        ):
            raise _Refused(
                f"an alternative is {{text[, argument][, recommended]}}; got {item!r}"
            )
        alternatives.append(dict(item))
    if sum(alt.get("recommended") is True for alt in alternatives) > 1:
        raise _Refused("at most one alternative is marked recommended")
    return alternatives


def _pointer_problem(kind: str, pointer: dict) -> str | None:
    """Why a pointer's values do not fit its kind, or None."""
    for key, value in pointer.items():
        if key == "size":
            ok = isinstance(value, int) and not isinstance(value, bool) and value >= 0
        elif key == "dirty":
            ok = isinstance(value, bool)
        else:
            ok = isinstance(value, str) and bool(value.strip())
        if not ok:
            return f"a {kind} citation's '{key}' is malformed: {value!r}"
    if kind == "determination" and not (
        RECORD_ID_RE.fullmatch(pointer["id"]) and pointer["id"].startswith("d-")
    ):
        return (
            f"a determination citation names a determination id; got {pointer['id']!r}"
        )
    if kind == "preserved_output" and pointer["sub_kind"] not in PRESERVED_SUB_KINDS:
        return (
            "a preserved_output citation's sub_kind must be one of "
            f"{', '.join(PRESERVED_SUB_KINDS)}; got {pointer['sub_kind']!r}"
        )
    return None


def _check_pointer(kind: str, pointer: Any) -> None:
    """Refuse a pointer whose keys or values do not fit its citation kind."""
    required, optional = _POINTER_KEYS[kind]
    if not (
        isinstance(pointer, dict) and required <= set(pointer) <= required | optional
    ):
        raise _Refused(
            f"a {kind} citation's pointer takes {', '.join(sorted(required))}"
            + (f" and optionally {', '.join(sorted(optional))}" if optional else "")
            + f"; got {pointer!r}"
        )
    problem = _pointer_problem(kind, pointer)
    if problem is not None:
        raise _Refused(problem)


def _check(a: _Act, check: Any) -> dict:
    """A certification check as the determination stores it.

    An outcome names its runner, access, method and the one citation it rests
    on; a ``not verified`` reading needs only its reason. A check claimed by a
    runner its check does not allow is written as that runner's ``not verified``
    reading, the claimed result dropped, and warned about; the determination is
    still written. Any other malformed check refuses the act.
    """
    shape = RECORD_SCHEMA["certification_check"]
    if not (isinstance(check, dict) and set(shape["required"]) <= set(check)):
        raise _Refused(
            "a certification_check citation's pointer is the check: "
            f"{', '.join(shape['required'])}, and on an outcome "
            f"{', '.join(_OUTCOME_KEYS)}; got {check!r}"
        )
    surplus = set(check) - set(shape["required"] + shape["optional"])
    if surplus:
        raise _Refused(f"a certification check takes no {', '.join(sorted(surplus))}")
    for key in ("check", "runner", "access"):
        values = RECORD_VALUE_ENUMS[f"certification_check.{key}"]
        if key in check and check[key] not in values:
            raise _Refused(
                f"a certification check's {key} must be one of {', '.join(values)}; "
                f"got {check[key]!r}"
            )
    for key in ("result", *_CHECK_TEXT_KEYS):
        if key in check and not (isinstance(check[key], str) and check[key].strip()):
            raise _Refused(
                f"a certification check's {key} is a non-empty string; "
                f"got {check[key]!r}"
            )
    names = check.get("names")
    if "names" in check and not (
        isinstance(names, list)
        and names
        and all(isinstance(n, str) and n.strip() for n in names)
    ):
        raise _Refused(
            "a certification check's names is a non-empty list of strings; "
            f"got {names!r}"
        )
    rests_on = check.get("pointer")
    if "pointer" in check:
        if not (
            isinstance(rests_on, dict)
            and set(rests_on) == {"kind", "pointer"}
            and rests_on["kind"] in _POINTER_KEYS
        ):
            raise _Refused(
                "a certification check's pointer is one citation {kind, pointer} of "
                f"kind {', '.join(_POINTER_KEYS)}; got {rests_on!r}"
            )
        _check_pointer(rests_on["kind"], rests_on["pointer"])

    name, runner = check["check"], check.get("runner")
    if runner is not None and runner not in CERTIFICATION_RUNNERS[name]:
        refused = FORBIDDEN_RUNNER.format(runner=runner, check=name)
        a.warnings.append(
            f"{refused}: {name} is run by {' or '.join(CERTIFICATION_RUNNERS[name])} "
            "only, so the claimed result is not kept"
        )
        return {"check": name, "result": refused, "runner": runner}
    if not check["result"].startswith(NOT_VERIFIED):
        missing = [key for key in _OUTCOME_KEYS if key not in check]
        if missing:
            raise _Refused(
                f"the {name} outcome {check['result']!r} names no "
                f"{', '.join(missing)}: "
                "an outcome names its runner, access, method and the citation it "
                f"rests on, or its result starts {NOT_VERIFIED.strip()!r}"
            )
        if name in _NAMED_BY_CHECK and "names" not in check:
            a.warnings.append(
                f"the {name} outcome has no 'names': it names {_NAMED_BY_CHECK[name]}"
            )
    return dict(check)


def _is_preserved(citation: dict, sub_kind: str) -> bool:
    pointer = citation.get("pointer")
    return (
        citation.get("kind") == "preserved_output"
        and isinstance(pointer, dict)
        and pointer.get("sub_kind") == sub_kind
    )


def _ai_output(a: _Act, text: str) -> dict:
    """Keep the model's text in the home's store and cite it.

    A text the store could not keep is cited unresolved, with the reason, and
    warned about: the claim that the output entered the determination is kept.
    """
    kept = preserve(a.ctx, a.home, "ai_output", text.encode("utf-8"))
    if isinstance(kept, str):
        a.warnings.append(f"the AI output is cited unresolved: {kept}")
        return {
            **a.citation("preserved_output", {"sub_kind": "ai_output"}),
            "unresolved": kept,
        }
    return a.citation(
        "preserved_output", {key: kept[key] for key in ("digest", "size", "sub_kind")}
    )


def _certify(a: _Act, held: list[dict], new: list[dict]) -> list[dict]:
    """The act's citations, plus what a cited AI output owes beside it.

    ``held`` are the citations the determination already has, ``new`` the
    act's. Where an AI output is cited, unresolved or not, a prompt citation
    is added when none stands (cited as not preserved), and a ``not run at
    settling`` check for each of b1 to b5 that has none. A check where no AI
    output is cited is refused: it would certify nothing.
    """
    every = [*held, *new]
    if not any(_is_preserved(c, "ai_output") for c in every):
        if any(c["kind"] == "certification_check" for c in new):
            raise _Refused(
                "a certification check is carried only by a determination that "
                "cites a preserved AI output: pass 'ai_output', or cite the output "
                "as a preserved_output of sub_kind ai_output"
            )
        return new
    owed = list(new)
    if not any(_is_preserved(c, "prompt") for c in every):
        owed.append(
            {
                **a.citation("preserved_output", {"sub_kind": "prompt"}),
                "unresolved": _NO_PROMPT,
            }
        )
    stored = {
        c["pointer"].get("check")
        for c in every
        if c.get("kind") == "certification_check" and isinstance(c.get("pointer"), dict)
    }
    for check in RECORD_VALUE_ENUMS["certification_check.check"]:
        if check not in stored:
            owed.append(
                a.citation(
                    "certification_check",
                    {"check": check, "result": NOT_RUN_AT_SETTLING},
                )
            )
    return owed


def _citations(a: _Act, value: Any) -> list[dict]:
    """Citation objects for a determination, each attached at the act's time."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise _Refused("'citations' must be a list of {kind, pointer[, note]}")
    citations = []
    for item in value:
        if not (
            isinstance(item, dict)
            and {"kind", "pointer"} <= set(item) <= {"kind", "pointer", "note"}
        ):
            raise _Refused(f"a citation is {{kind, pointer[, note]}}; got {item!r}")
        kind, pointer = item["kind"], item["pointer"]
        if kind == "certification_check":
            citation = a.citation(kind, _check(a, pointer))
        elif kind in _POINTER_KEYS:
            _check_pointer(kind, pointer)
            citation = a.citation(kind, dict(pointer))
            if kind == "file":
                citation["pointer"]["path"] = _placed_path(
                    a, citation["pointer"], f"citation {len(citations) + 1}"
                )
        else:
            raise _Refused(
                "a citation's kind must be one of "
                f"{', '.join([*_POINTER_KEYS, 'certification_check'])}; got {kind!r}"
            )
        if "note" in item:
            if not isinstance(item["note"], str):
                raise _Refused(f"a citation's note is a string; got {item['note']!r}")
            citation["note"] = item["note"]
        citations.append(citation)
    return [
        _resolved(a, citation, position)
        for position, citation in enumerate(citations, start=1)
    ]


def _resolved(a: _Act, citation: dict, position: int) -> dict:
    """Resolve one citation's pointer now, marking it unresolved or copying its row.

    A check that rests on no pointer, and a question-record pointer naming
    neither a session nor a home, are left as they are; the stamping hook
    completes the second. A certification check is resolved through the one
    citation it rests on, and marked on its own citation. A journal row that
    resolves gains a copy of its payload. The citations this action marks
    unresolved itself (an AI output the store could not keep, the prompt it
    never holds) and the user's own are added after this, never through it.
    """
    kind, pointer, prefix = citation["kind"], citation["pointer"], ""
    if kind == "certification_check":
        rests_on = pointer.get("pointer")
        if rests_on is None:
            return citation
        kind, pointer, prefix = rests_on["kind"], rests_on["pointer"], "its pointer: "
    if kind == "question_record" and not {"log", "home"} & set(pointer):
        return citation
    if kind == "journal_row" and not prefix:
        got = pointer_resolver.journal_payload(a.ctx, pointer)
        if not isinstance(got, pointer_resolver.Unresolvable):
            citation["payload_copy"] = got
            return citation
    else:
        got = pointer_resolver.resolve(
            a.ctx, kind, pointer, home=a.home, named_by_the_caller=True
        )
        if not isinstance(got, pointer_resolver.Unresolvable):
            if kind == "file":
                fault = _not_for_a_later_reader(a, pointer["path"])
                if fault is not None:
                    a.warnings.append(
                        f"citation {position}: {pointer['path']} is kept by name "
                        f"alone, and a dossier does not copy the file: {fault}"
                    )
            return citation
    citation["unresolved"] = prefix + got.reason
    a.warnings.append(
        f"citation {position} ({citation['kind']}) is cited unresolved: "
        f"{citation['unresolved']}"
    )
    return citation


def _not_for_a_later_reader(a: _Act, path: str) -> str | None:
    """Say why no reader of the record opens a file that this call may name."""
    try:
        real_path_in_workspace(path, getattr(a.ctx, "root", None) or "")
    except LeadsOut as exc:
        return str(exc)
    return None


def _gaps(value: Any) -> list[str]:
    if value is None:
        return []
    if not (
        isinstance(value, list)
        and all(isinstance(gap, str) and gap.strip() for gap in value)
    ):
        raise _Refused(f"'gaps' must be a list of non-empty strings; got {value!r}")
    return list(value)


def _source_stamp(a: _Act, subject: dict | None) -> dict:
    """The commit and path of the subject's file, and whether it is dirty.

    A requirement tag or a file and symbol uses the file the subject names,
    relative to the workspace root; a plugin topic uses the plugin root. Under
    a session snapshot the plugin topic is the snapshot's commit, at the
    bundle's path in the plugin repository, and clean: ``git`` there would name
    the repository around the snapshot (``plugin_snapshot``). A stamp the
    engine cannot compute is written null, with a warning.
    """
    stamp: dict[str, Any] = {"commit": None, "path": None, "dirty": None}
    fault = None
    if subject is None:
        a.warnings.append("source stamp not computed: the determination has no subject")
        return stamp
    if subject["kind"] == "plugin_topic":
        target = os.environ.get("CLAUDE_PLUGIN_ROOT", "").strip()
        if not target:
            a.warnings.append(
                "source stamp not computed: the plugin root is not visible to the "
                "engine (CLAUDE_PLUGIN_ROOT is unset)"
            )
            return stamp
        snapshot = snapshot_identity(target)
        if snapshot.is_snapshot:
            if snapshot.sha is None:
                a.warnings.append(f"source stamp not computed: {snapshot.problem}")
                return stamp
            return {"commit": snapshot.sha, "path": BUNDLE, "dirty": False}
        cwd = target
    else:
        name = subject.get("file")
        if not name:
            a.warnings.append(
                f"source stamp not computed: the subject {subject['value']!r} "
                "names no file"
            )
            return stamp
        target = os.path.join(getattr(a.ctx, "root", None) or "", name)
        cwd = os.path.dirname(target)
        fault = _not_for_a_later_reader(a, name)
    try:
        if not os.path.exists(target):
            raise FileNotFoundError(f"no such file: {target}")
        top = git_text(cwd, "rev-parse", "--show-toplevel")
        path = os.path.relpath(os.path.realpath(target), os.path.realpath(top))
        stamp = {
            "commit": git_text(top, "rev-parse", "HEAD"),
            "path": path,
            "dirty": bool(git_text(top, "status", "--porcelain", "--", path)),
        }
    except (OSError, subprocess.SubprocessError) as exc:
        a.warnings.append(f"source stamp not computed for {target}: {exc}")
        return stamp
    if fault is not None:
        a.warnings.append(
            f"the subject's file {target} is kept by name alone, and no report "
            f"compares it with a later version: {fault}"
        )
    return stamp


def _determination_of(a: _Act) -> dict:
    """The determination the act names by ``determination_id``."""
    return _named(a, "determination")


def _has_entry(record: dict, kind: str) -> bool:
    return any(entry.get("kind") == kind for entry in record.get("history") or [])


def _heads(a: _Act, decider: str) -> list[dict]:
    """The determinations a supersession names, each checked as a head it may supersede.

    Only a head is named (one no supersession has named yet; a withdrawn one
    is a head), only in this home, and only under the authority rule: a
    decider supersedes its own kind, and the model may also supersede an
    answer the user typed themselves.
    """
    value = a.fields.get("supersedes")
    if value is None:
        return []
    if not isinstance(value, list) or not value:
        raise _Refused("'supersedes' must be a non-empty list of determination ids")
    heads: list[dict] = []
    for ref in value:
        rid = ref
        if isinstance(ref, dict) and set(ref) == {"home", "id"}:
            if ref["home"] != a.home:
                raise _Refused(
                    f"{ref['home']}/{ref['id']} is in another home; a supersession "
                    f"names determinations of its own home ({a.home}) only"
                )
            rid = ref["id"]
        _refuse_unwritable(a, "determination", rid)
        target = _read(a.state_dir, "determination", rid)
        if any(head["id"] == target["id"] for head in heads):
            raise _Refused(f"{target['id']} is named twice in 'supersedes'")
        if _has_entry(target, "supersession"):
            raise _Refused(
                f"{target['id']} is not a head: a supersession already names it"
            )
        theirs = target.get("decider")
        typed = theirs == "user" and bool(target.get("own_answer"))
        if theirs != decider and not (decider == "model" and typed):
            raise _Refused(
                f"a {decider} determination may not supersede {target['id']}, whose "
                f"decider is {theirs}: a decider supersedes its own kind, and the "
                "model also an answer the user typed"
            )
        heads.append(target)
    return heads


def _open_question(
    a: _Act, text: str, subject: dict | None, opener: dict, by: str
) -> str:
    """Open a question ticket a determination's writer owes, and its row.

    Its subject's file is stored placed: a withdrawal opens it with the
    withdrawn determination's subject, which may be one written before placing.
    """
    subject = _placed_subject(a, subject)
    tid = new_record_id("ticket")
    ticket: dict[str, Any] = {
        "id": tid,
        "kind": "question",
        "text": text,
        "opened_at": a.now,
        "opened_by": by,
        "blockers": [],
        "notes": [],
        "history": [],
        "opener": opener,
    }
    if subject is not None:
        ticket["subject"] = subject
    _write(a.state_dir, "ticket", ticket)
    _row(
        a,
        "ticket_opened",
        {
            "ticket_id": tid,
            "home": a.home,
            "kind": "question",
            "effort_id": None,
            "by": by,
        },
    )
    return tid


def _determine(a: _Act) -> tuple[str, str]:
    _not_for_user(a)
    decider = a.fields.get("decider")
    if decider not in _DECIDERS:
        if decider in _OTHER_WRITERS:
            raise _Refused(
                f"a {decider} determination is written by {_OTHER_WRITERS[decider]}; "
                f"this action's decider is one of {', '.join(_DECIDERS)}"
            )
        raise _Refused(
            f"'decider' must be one of {', '.join(_DECIDERS)}; got {decider!r}"
        )
    question, answer = a.text("question"), a.text("answer")
    summary = a.text("summary")
    subject = _placed_subject(a, _subject(a.fields.get("subject")))
    alternatives = _alternatives(a.fields.get("alternatives"))
    rationale = _optional_text(a, "rationale") or "not given"
    discrepancy = _optional_text(a, "open_discrepancy")
    output = _optional_text(a, "ai_output")
    citations = _citations(a, a.fields.get("citations"))
    if decider == "tool" and not any(c["kind"] in _SETTLING_KINDS for c in citations):
        raise _Refused(
            "a tool determination cites the result that settled it: a "
            f"{' or '.join(_SETTLING_KINDS)} citation"
        )
    gaps = _gaps(a.fields.get("gaps"))
    heads = _heads(a, decider)
    _refuse_unwritable(a, "determination")
    if gaps:
        _refuse_unwritable(a, "ticket")
    if output is not None:
        citations.append(_ai_output(a, output))
    citations = _certify(a, [], citations)

    did = new_record_id("determination")
    active = _read_active_state(a.state_dir) or {}
    determination: dict[str, Any] = {
        "id": did,
        "timestamp": a.now,
        "session_id": None,
        "workflow": active.get("workflow"),
        "phase": active.get("phase"),
        "subject": subject,
        "question": question,
        "alternatives": alternatives,
        "answer": answer,
        "rationale": rationale,
        "decider": decider,
        "ai_stamp": None,
        "source_stamp": _source_stamp(a, subject),
        "citations": citations,
        "history": [],
    }
    if discrepancy is not None:
        determination["open_discrepancy"] = discrepancy
    _write(a.state_dir, "determination", determination)
    for head in heads:
        head["history"].append(
            {
                "kind": "supersession",
                "at": a.now,
                "by": None,
                "reason": rationale,
                "superseded_by": did,
            }
        )
        _write(a.state_dir, "determination", head)
    opener = {"kind": "determination", "home": a.home, "id": did}
    gap_ids = [
        _open_question(a, gap, subject, opener, "determination_writer") for gap in gaps
    ]
    _row(a, "decision", {"summary": summary, "determination_id": did})

    a.extra["determination_id"] = did
    if heads:
        a.extra["superseded_ids"] = [head["id"] for head in heads]
    if gap_ids:
        a.extra["gap_ticket_ids"] = gap_ids
    return "determination", did


def _closed_citing(ticket: dict, home: str, did: str) -> bool:
    close = ticket.get("close")
    if ticket.get("kind") != "question" or not isinstance(close, dict):
        return False
    return any(
        c.get("kind") == "determination"
        and c.get("pointer") == {"home": home, "id": did}
        for c in close.get("citations") or []
    )


def _tickets_closed_citing(a: _Act, did: str) -> list[dict]:
    """The home's question tickets whose close cites ``did``.

    One that cannot be read, or whose citations, id or history have a wrong
    shape, is left out and named in a warning. A tickets folder that cannot be
    listed refuses the act.
    """
    try:
        names = record_names(a.state_dir, "ticket")
    except OSError as exc:
        folder = os.path.join(a.state_dir, RECORD_KINDS["ticket"][1])
        fault = _folder_fault(folder) or closed_fault(exc)
        why, remedy = fault or (f"{folder} cannot be listed ({exc})", "")
        raise _HomeFault(
            f"{why}, so whether a ticket's close cites {did} is not known. "
            f"{remedy}".rstrip()
        ) from None
    citing = []
    unusable = []
    for name in names:
        tid = name[: -len(".yaml")]
        try:
            ticket = _read(a.state_dir, "ticket", tid)
            if not _closed_citing(ticket, a.home, did):
                continue
        # The last two: citations of a wrong shape.
        except (_Refused, AttributeError, TypeError):
            unusable.append(name)
            continue
        # A reopen adds to the history and writes under the id, so a history that
        # is there must be a list, and the id must be the file's.
        if ticket.get("id") == tid and isinstance(ticket.get("history", []), list):
            citing.append(ticket)
        else:
            unusable.append(name)
    if unusable:
        a.warnings.append(
            f"{len(unusable)} ticket file(s) unreadable or of a wrong shape, not "
            f"reopened for {did}: " + ", ".join(unusable)
        )
    return citing


def _withdraw(a: _Act) -> tuple[str, str]:
    _not_for_user(a)
    target = _determination_of(a)
    did = target["id"]
    if target.get("decider") != "model":
        raise _Refused(
            f"this action withdraws as the model, and may not withdraw {did}, whose "
            f"decider is {target.get('decider')}"
        )
    if _has_entry(target, "withdrawal"):
        raise _Refused(f"{did} is already withdrawn; a withdrawal is final")
    if _has_entry(target, "supersession"):
        raise _Refused(
            f"{did} is superseded; only a determination still standing is withdrawn"
        )
    reopened = _tickets_closed_citing(a, did)
    _refuse_unwritable(a, "ticket", *(ticket["id"] for ticket in reopened))
    entry: dict[str, Any] = {
        "kind": "withdrawal",
        "at": a.now,
        "by": None,
        "reason": _optional_text(a, "reason") or "not given",
    }
    citations = _citations(a, a.fields.get("citations"))
    if citations:
        entry["citations"] = citations
    target["history"].append(entry)
    _write(a.state_dir, "determination", target)

    for ticket in reopened:
        displaced = {"close": ticket.pop("close")}
        claim = ticket.pop("claim", None)
        if claim is not None:
            displaced["claim"] = claim
        ticket.setdefault("history", []).append(
            {
                "kind": "reopen",
                "at": a.now,
                "by": None,
                "reason": f"its answer, {did}, was withdrawn",
                "displaced": displaced,
            }
        )
        _write(a.state_dir, "ticket", ticket)
        _row(
            a,
            "ticket_opened",
            {
                "ticket_id": ticket["id"],
                "home": a.home,
                "kind": "question",
                "effort_id": ticket.get("effort"),
                "by": "withdrawal_writer",
                "reopened": True,
            },
        )
    if len(reopened) > 1:
        a.warnings.append(
            f"{len(reopened)} closed question tickets cited {did}; all were reopened: "
            + ", ".join(t["id"] for t in reopened)
        )
    if reopened:
        tid = reopened[0]["id"]
    else:
        opener = {"kind": "determination", "home": a.home, "id": did}
        tid = _open_question(
            a, target["question"], target.get("subject"), opener, "withdrawal_writer"
        )
    a.extra.update(determination_id=did, question_ticket_id=tid)
    return "determination", did


def _correct(a: _Act) -> tuple[str, str]:
    _not_for_user(a)
    target = _determination_of(a)
    did = target["id"]
    if target.get("decider") not in _DECIDERS:
        raise _Refused(
            f"this action may not correct {did}, whose decider is "
            f"{target.get('decider')}: a user's subject is corrected through the "
            "question recorder, and a gate's is never corrected"
        )
    subject = _placed_subject(a, _subject(a.fields.get("subject"), required=True))
    target["history"].append(
        {
            "kind": "correction",
            "at": a.now,
            "by": None,
            "reason": _optional_text(a, "reason") or "not given",
            "displaced": target.get("subject"),
            "displaced_source_stamp": target.get("source_stamp"),
        }
    )
    target["subject"] = subject
    target["source_stamp"] = _source_stamp(a, subject)
    _write(a.state_dir, "determination", target)
    a.extra["determination_id"] = did
    return "determination", did


def _attach(a: _Act) -> tuple[str, str]:
    """Append late evidence to a determination already written.

    Any decider's determination of this home takes it, standing or not. Each
    citation is stamped as attached after the settling moment; appending is not
    an amendment, so no history entry and no journal row is written. A user's
    act also cites the user's question record.
    """
    target = _determination_of(a)
    value = a.fields.get("citations")
    if not isinstance(value, list) or not value:
        raise _Refused(
            "'citations' must be a non-empty list of {kind, pointer[, note]}"
        )
    held = list(target.get("citations") or [])
    added = _certify(a, held, a.user_citations() + _citations(a, value))
    for citation in added:
        citation["at_settling"] = False
    target["citations"] = held + added
    _write(a.state_dir, "determination", target)
    a.extra["determination_id"] = target["id"]
    return "determination", target["id"]


_ACTS = {
    "determine": _determine,
    "withdraw": _withdraw,
    "correct": _correct,
    "attach": _attach,
    "open_ticket": _open_ticket,
    "claim": _claim,
    "release": _release,
    "close": _close,
    "note": _note,
    "amend_ticket": _amend_ticket,
    "defer": _defer,
    "open_effort": _open_effort,
    "close_effort": _close_effort,
    "set_goal": _set_goal,
    "amend_effort": _amend_effort,
}
