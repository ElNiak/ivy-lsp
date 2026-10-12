"""The one reader of a home's derived state.

The Standing report and the Derivation dossier both read a home's record through
this module, so the session's view and the evaluator's view cannot disagree
about a ticket's standing, a subject's current answer or a determination's
Contribution. It writes nothing. Everything it returns is derived afresh from
the stored fields on every call, as the record schema requires (see
:mod:`ivy_lsp.mcp.tools.record_schema`).

A home's record directories are read in full, each taking only id-shaped
``<id>.yaml`` names, so an orphan temporary file is never read as a record. A
ticket's blocker in another home is read only to say whether the ticket is
blocked; that home's other records are not read.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Any

import yaml

from ivy_lsp.mcp.tools.record_schema import (
    PRESERVED_DIR,
    PRESERVED_SUB_KINDS,
    RECORD_KINDS,
    is_record_file_name,
)
from ivy_lsp.mcp.tools.workflow_state import _resolve_protocol_dir, _state_dir

#: The version mark of a determination whose file has changed since it settled.
OLDER_VERSION = "on an older version"
#: A source stamp taken while its file was dirty holds no content digest, so
#: the file it saw cannot be compared with the file today.
DIRTY_NOT_COMPARED = "dirty at settling, not compared"

#: What the record cannot see: four things that never become determinations, so
#: no record accounts for them. The Standing report's footer and the dossier's
#: limitations block carry them as fixed text, and no gap count includes them.
CANNOT_SEE: tuple[str, ...] = (
    "questions asked without a framing",
    "determinations refused for naming no home",
    "questions dismissed in a session that ended without its end hook",
    "rulings and gate verdicts from before the record began",
)

_GIT_TIMEOUT_S = 2.0
_GATE_VERDICT_KEY = "gate"


class NoHome(Exception):
    """The protocol names no home under the workspace's ``protocol-testing/``."""


@dataclass(frozen=True)
class HomeRecord:
    """Every record of one home, as read; nothing in it is derived yet.

    Attributes:
        ctx: The tool context, kept for reading another home's blocker.
        home: The home's name, a protocol or ``plugin``.
        state_dir: The home's ``.panther-ivy`` directory.
        determinations: Each readable determination by id.
        tickets: Each readable ticket by id.
        efforts: Each readable effort by id.
        unreadable: One line per record file that could not be read.
    """

    ctx: Any
    home: str
    state_dir: str
    determinations: dict[str, dict]
    tickets: dict[str, dict]
    efforts: dict[str, dict]
    unreadable: tuple[str, ...]


def read_home(ctx: Any, home: str) -> HomeRecord:
    """Read every record of ``home``.

    Args:
        ctx: The tool context; its workspace root locates the homes.
        home: A protocol under ``protocol-testing/``, or ``plugin``.

    Returns:
        The home's records. A record file that is not a YAML mapping is left
        out and named in ``unreadable``.

    Raises:
        NoHome: When ``home`` names no home.
    """
    protocol_dir = _resolve_protocol_dir(ctx, home)
    if protocol_dir is None:
        raise NoHome(f"protocol {home!r} names no home under protocol-testing/")
    state_dir = _state_dir(protocol_dir)
    unreadable: list[str] = []
    found = {
        kind: _read_directory(state_dir, kind, unreadable) for kind in RECORD_KINDS
    }
    return HomeRecord(
        ctx=ctx,
        home=home,
        state_dir=state_dir,
        determinations=found["determination"],
        tickets=found["ticket"],
        efforts=found["effort"],
        unreadable=tuple(unreadable),
    )


def _read_directory(
    state_dir: str, kind: str, unreadable: list[str]
) -> dict[str, dict]:
    directory = os.path.join(state_dir, RECORD_KINDS[kind][1])
    try:
        names = sorted(os.listdir(directory))
    except (FileNotFoundError, NotADirectoryError):
        return {}
    records: dict[str, dict] = {}
    for name in names:
        if not is_record_file_name(name):
            continue
        record = _load(os.path.join(directory, name))
        if isinstance(record, dict):
            records[name[: -len(".yaml")]] = record
        else:
            unreadable.append(f"{kind} {name[: -len('.yaml')]}: {record}")
    return records


def _load(path: str) -> dict | str:
    """A record file's mapping, or why it could not be read."""
    try:
        with open(path, encoding="utf-8") as f:
            record = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as exc:
        return f"unreadable: {exc}".splitlines()[0]
    return record if isinstance(record, dict) else "unreadable: not a mapping"


# ---------------------------------------------------------------------------
# Determinations
# ---------------------------------------------------------------------------


def _has_entry(record: dict, kind: str) -> bool:
    return any(
        isinstance(entry, dict) and entry.get("kind") == kind
        for entry in record.get("history") or []
    )


def superseded_by(determination: dict) -> str | None:
    """The id of the determination that superseded this one, or None."""
    for entry in determination.get("history") or []:
        if isinstance(entry, dict) and entry.get("kind") == "supersession":
            return entry.get("superseded_by")
    return None


def is_withdrawn(determination: dict) -> bool:
    """Whether the determination's answer was taken back."""
    return _has_entry(determination, "withdrawal")


def by_time(records: list[dict], key: str = "timestamp") -> list[dict]:
    """Records oldest first, by their own time, then by id."""
    return sorted(records, key=lambda r: (str(r.get(key) or ""), str(r.get("id"))))


def current_answers(record: HomeRecord) -> list[dict]:
    """The heads of every chain except a gate's, oldest first.

    A head is a determination no supersession names; a withdrawn one never
    stands as an answer. A gate's determinations are read per subject and gate
    instead (:func:`gate_lines`).
    """
    return by_time(
        [
            d
            for d in record.determinations.values()
            if d.get("decider") != "gate"
            and superseded_by(d) is None
            and not is_withdrawn(d)
        ]
    )


def chain(record: HomeRecord, did: str) -> list[dict]:
    """Every determination on ``did``'s chain, oldest first, ``did`` last.

    The chain is everything a supersession led from to ``did``; one
    supersession may name several heads, so each is followed back.
    """
    behind: dict[str, list[str]] = {}
    for d in record.determinations.values():
        successor = superseded_by(d)
        if successor:
            behind.setdefault(successor, []).append(d["id"])
    seen: dict[str, dict] = {}
    todo = [did]
    while todo:
        current = todo.pop()
        if current in seen or current not in record.determinations:
            continue
        seen[current] = record.determinations[current]
        todo.extend(behind.get(current, []))
    head = seen.pop(did, None)
    return by_time(list(seen.values())) + ([head] if head is not None else [])


def chain_length(record: HomeRecord, did: str) -> int:
    """The number of determinations on ``did``'s chain, itself included."""
    return len(chain(record, did))


def head_of(record: HomeRecord, did: Any) -> dict | None:
    """The head ``did``'s supersessions lead to, or None for an unknown id."""
    seen = set()
    current = record.determinations.get(did)
    while current is not None and current["id"] not in seen:
        seen.add(current["id"])
        successor = superseded_by(current)
        if successor is None or successor not in record.determinations:
            return current
        current = record.determinations[successor]
    return current


def contribution(determination: dict) -> str | None:
    """Whose share the answer is, by the design's one table; never stored.

    A user's answer is human-authored when the user typed their own; it is
    human-ratified only when the whole answer is the text of the alternative
    marked recommended, and human-chosen otherwise, including any answer that
    names several alternatives at once.

    Returns:
        ``human-authored``, ``human-chosen``, ``human-ratified``,
        ``AI-settled`` or ``tool-settled``; None for a decider the table does
        not know.
    """
    decider = determination.get("decider")
    if decider in ("model", "gate"):
        return "AI-settled"
    if decider == "tool":
        return "tool-settled"
    if decider != "user":
        return None
    if determination.get("own_answer"):
        return "human-authored"
    recommended = [
        alt.get("text")
        for alt in determination.get("alternatives") or []
        if isinstance(alt, dict) and alt.get("recommended")
    ]
    if determination.get("answer") in recommended:
        return "human-ratified"
    return "human-chosen"


def subject_key(determination: dict) -> str:
    """The subject a determination answers about, as one line."""
    subject = determination.get("subject")
    if isinstance(subject, dict) and subject.get("value"):
        return str(subject["value"])
    return "none recorded"


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


def gate_of(determination: dict) -> str | None:
    """The gate a gate determination settled, from its cited ``gate_verdict`` row."""
    for citation in determination.get("citations") or []:
        if not isinstance(citation, dict) or citation.get("kind") != "journal_row":
            continue
        copy = citation.get("payload_copy")
        if isinstance(copy, dict) and isinstance(copy.get(_GATE_VERDICT_KEY), str):
            return copy[_GATE_VERDICT_KEY]
    return None


@dataclass(frozen=True)
class GateLine:
    """The latest gate determination for one subject and gate.

    Attributes:
        subject: :func:`subject_key` of the determinations.
        gate: The gate, or ``unknown`` when no cited row names it.
        latest: The latest determination.
        earlier: How many earlier ones there are.
    """

    subject: str
    gate: str
    latest: dict
    earlier: int


def gate_lines(record: HomeRecord) -> list[GateLine]:
    """One line per (subject, gate): the latest determination and how many came before."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for d in record.determinations.values():
        if d.get("decider") == "gate":
            key = (subject_key(d), gate_of(d) or "unknown")
            groups.setdefault(key, []).append(d)
    lines = []
    for (subject, gate), ds in sorted(groups.items()):
        ordered = by_time(ds)
        lines.append(GateLine(subject, gate, ordered[-1], len(ordered) - 1))
    return lines


# ---------------------------------------------------------------------------
# Tickets
# ---------------------------------------------------------------------------


def _foreign_ticket(record: HomeRecord, home: Any, tid: Any) -> dict | None:
    if not (isinstance(home, str) and isinstance(tid, str)):
        return None
    protocol_dir = _resolve_protocol_dir(record.ctx, home)
    if protocol_dir is None:
        return None
    if not is_record_file_name(f"{tid}.yaml"):
        return None
    path = os.path.join(
        _state_dir(protocol_dir), RECORD_KINDS["ticket"][1], f"{tid}.yaml"
    )
    loaded = _load(path)
    return loaded if isinstance(loaded, dict) else None


def _own_standing(ticket: dict) -> str | None:
    if isinstance(ticket.get("close"), dict):
        return "closed"
    if isinstance(ticket.get("claim"), dict):
        return "claimed"
    return None


def blockers(record: HomeRecord, tid: str) -> list[tuple[str, str, str]]:
    """Each blocker of ticket ``tid`` as (home, id, standing).

    A blocker's standing is its own: closed, claimed, open, or ``unreadable``
    when its file cannot be read. A blocker's own blockers are not followed.
    """
    out = []
    for blocker in record.tickets[tid].get("blockers") or []:
        if not isinstance(blocker, dict):
            continue
        home, bid = blocker.get("home"), blocker.get("id")
        if home == record.home:
            other = record.tickets.get(bid) if isinstance(bid, str) else None
        else:
            other = _foreign_ticket(record, home, bid)
        if other is None:
            out.append((str(home), str(bid), "unreadable"))
        else:
            out.append((str(home), str(bid), _own_standing(other) or "open"))
    return out


def standing(record: HomeRecord, tid: str) -> str:
    """A ticket's standing: closed, claimed, blocked or open.

    Blocked means a blocker is not known to be closed: one that cannot be read
    counts as open, as the record action's claim refusal reads it.
    """
    own = _own_standing(record.tickets[tid])
    if own is not None:
        return own
    if any(state != "closed" for _, _, state in blockers(record, tid)):
        return "blocked"
    return "open"


def frontier(record: HomeRecord, effort_id: str | None = None) -> list[str]:
    """The open, unblocked, unclaimed tickets of the home or of one effort."""
    return [
        t["id"]
        for t in by_time(list(record.tickets.values()), "opened_at")
        if (effort_id is None or t.get("effort") == effort_id)
        and standing(record, t["id"]) == "open"
    ]


def deferred_on(ticket: dict) -> str | None:
    """The date a work ticket was deferred on, or None."""
    deferral = ticket.get("deferral")
    if isinstance(deferral, dict) and deferral.get("on"):
        return str(deferral["on"])
    return None


# ---------------------------------------------------------------------------
# Efforts
# ---------------------------------------------------------------------------


def is_open_effort(effort: dict) -> bool:
    """Whether an effort has not been closed."""
    return not effort.get("closed_at")


def effort_answers(record: HomeRecord, effort_id: str) -> list[dict]:
    """The current answers an effort reaches, oldest first.

    A gate's determinations and withdrawn heads are left out, as in
    :func:`current_answers`; see :func:`effort_heads`.
    """
    return [
        d
        for d in effort_heads(record, effort_id)
        if d.get("decider") != "gate" and not is_withdrawn(d)
    ]


def effort_heads(record: HomeRecord, effort_id: str) -> list[dict]:
    """Every head an effort reaches, withdrawn ones included, oldest first.

    A determination carries no effort, so an effort reaches one only through
    the close of one of its question tickets, which cites it; a cited
    determination since superseded is followed to its head.
    """
    reached: dict[str, dict] = {}
    for ticket in record.tickets.values():
        if ticket.get("effort") != effort_id or ticket.get("kind") != "question":
            continue
        close = ticket.get("close")
        if not isinstance(close, dict):
            continue
        for citation in close.get("citations") or []:
            if (
                not isinstance(citation, dict)
                or citation.get("kind") != "determination"
            ):
                continue
            pointer = citation.get("pointer")
            if not isinstance(pointer, dict) or pointer.get("home") != record.home:
                continue
            head = head_of(record, pointer.get("id"))
            if head is not None:
                reached[head["id"]] = head
    return by_time(list(reached.values()))


def reopened_for(record: HomeRecord, did: str) -> list[str]:
    """The question tickets a withdrawal of ``did`` reopened or opened.

    A reopened ticket's history holds the close the withdrawal displaced,
    which cited ``did``; a ticket the withdrawal opened names ``did`` as its
    opener.
    """
    found = []
    for t in by_time(list(record.tickets.values()), "opened_at"):
        opener = t.get("opener")
        if (
            t.get("opened_by") == "withdrawal_writer"
            and isinstance(opener, dict)
            and opener.get("id") == did
        ):
            found.append(t["id"])
            continue
        for entry in t.get("history") or []:
            if not (isinstance(entry, dict) and entry.get("kind") == "reopen"):
                continue
            displaced = entry.get("displaced")
            close = displaced.get("close") if isinstance(displaced, dict) else None
            cites = close.get("citations") if isinstance(close, dict) else None
            if any(
                isinstance(c, dict)
                and isinstance(c.get("pointer"), dict)
                and c["pointer"].get("id") == did
                for c in cites or []
            ):
                found.append(t["id"])
                break
    return found


# ---------------------------------------------------------------------------
# Versions and the store
# ---------------------------------------------------------------------------


def _git_bytes(cwd: str, *args: str) -> bytes:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        check=True,
        timeout=_GIT_TIMEOUT_S,
    ).stdout


def version_mark(ctx: Any, determination: dict) -> str | None:
    """Whether the file a determination settled on has changed since.

    The source stamp names the repository's commit at settling and the file's
    path in it. The file's bytes at that commit are compared with the file in
    the working tree today; a commit that left the file alone changes nothing.

    Returns:
        None when the file is unchanged, or when there is nothing to compare
        (no stamp, or a subject that is not a file); :data:`OLDER_VERSION`
        when the bytes differ or the file is gone; :data:`DIRTY_NOT_COMPARED`
        for a stamp taken dirty; or ``not compared: <reason>`` when git cannot
        read the commit.
    """
    subject = determination.get("subject")
    stamp = determination.get("source_stamp")
    if not (isinstance(subject, dict) and subject.get("file")):
        return None
    if not (isinstance(stamp, dict) and stamp.get("commit") and stamp.get("path")):
        return None
    if stamp.get("dirty"):
        return DIRTY_NOT_COMPARED
    target = os.path.join(getattr(ctx, "root", None) or "", subject["file"])
    folder = os.path.dirname(target)
    while folder and not os.path.isdir(folder):
        folder = os.path.dirname(folder)
    try:
        top = _git_bytes(folder or ".", "rev-parse", "--show-toplevel").decode().strip()
        then = _git_bytes(top, "show", f"{stamp['commit']}:{stamp['path']}")
    except (OSError, subprocess.SubprocessError) as exc:
        return f"not compared: {str(exc).splitlines()[0]}"
    try:
        with open(os.path.join(top, stamp["path"]), "rb") as f:
            today = f.read()
    except OSError:
        return OLDER_VERSION
    return None if today == then else OLDER_VERSION


def store_size(record: HomeRecord) -> int:
    """The bytes the home's preserved-output store holds.

    An interrupted write's temporary file, ``.<name>.<pid>.tmp``, is not a
    preserved output and is not counted.
    """
    total = 0
    for sub_kind in PRESERVED_SUB_KINDS:
        folder = os.path.join(record.state_dir, PRESERVED_DIR, sub_kind)
        try:
            names = os.listdir(folder)
        except (FileNotFoundError, NotADirectoryError):
            continue
        for name in names:
            if name.endswith(".tmp"):
                continue
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                total += os.path.getsize(path)
    return total
