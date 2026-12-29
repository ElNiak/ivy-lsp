"""The Standing report: ``ivy_workflow_state(action="standing")``.

For one home, optionally narrowed to one effort, the report answers three
questions: what is still undecided (open question and research tickets, and
each open effort's fog), what is still to do (open work tickets), and who
decided the rest (one line per current answer, grouped by subject). It is
derived afresh from the home's record on every call, through the one reader
the Derivation dossier also uses (:mod:`ivy_lsp.mcp.tools.record_reader`),
and is never kept. It writes nothing.

The report serves the session and the user; the evaluator's view is the
dossier. A blocker in another home is read only to say whether a ticket here
is blocked. A limit shortens a section, and the report always says how many
lines it left out of which section.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ivy_lsp.mcp.tools import invalid_argument
from ivy_lsp.mcp.tools import record_reader as rr
from ivy_lsp.mcp.tools import whole_result
from ivy_lsp.mcp.tools.workflow_state import _unreadable_home

_UNDECIDED = "Still undecided"
_TO_DO = "Still to do"
_DECIDED = "Who decided the rest"
#: Section title -> the key ``left_out`` names it by.
_KEYS = {_UNDECIDED: "undecided", _TO_DO: "to_do", _DECIDED: "decided"}
_GIST_WIDTH = 60


@dataclass
class Report:
    """A rendered Standing report.

    Attributes:
        text: The report, one line per ticket and per answer.
        counts: Each section's counts, before any limit.
        left_out: Lines a limit left out, by section key; empty when none.
        warnings: Why the store's size is not in the report, when it is not.
    """

    text: str
    counts: dict[str, Any]
    left_out: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def handle_standing(
    ctx: Any, protocol: str | None, effort_id: str | None, limit: int | None
) -> dict:
    """Build the Standing report for the home ``protocol`` names.

    Args:
        ctx: The tool context; its workspace root locates the homes.
        protocol: The home; without one, the active workspace's group.
        effort_id: Narrow the report to this effort of the home.
        limit: The most lines each section shows; None shows every line.

    Returns:
        ``success``, ``protocol_dir``, ``report`` (the text), ``counts``,
        ``left_out`` and any ``warnings``; or an ``error_response`` naming why
        no report was built.
    """
    if limit is not None and (isinstance(limit, bool) or limit < 1):
        return invalid_argument(
            "ivy_workflow_state",
            f"'limit' must be a whole number of lines, 1 or more; got {limit!r}.",
        )
    home = protocol or _workspace_group(ctx)
    if not home:
        return invalid_argument(
            "ivy_workflow_state",
            "The Standing report is for one home: pass 'protocol' (a protocol name "
            "or 'plugin'), or set a workspace.",
        )
    try:
        record = rr.read_home(ctx, home)
    except rr.NoHome as exc:
        return exc.refusal
    refusal = _unreadable_home(os.path.dirname(record.state_dir), home)
    if refusal is not None:
        return refusal
    if effort_id is not None:
        refusal = rr.effort_refusal(record, effort_id)
        if refusal is not None:
            return refusal
    report = render(record, effort_id=effort_id, limit=limit)
    result: dict[str, Any] = {
        "success": True,
        "protocol_dir": os.path.dirname(record.state_dir),
        "report": report.text,
        "counts": report.counts,
        "left_out": report.left_out,
    }
    if report.left_out:
        # The report every line shows, for the reply's whole result.
        whole = render(record, effort_id=effort_id, limit=None).text
        whole_result.remember_uncut(result, "report", whole)
    warnings = [f"record left out, {line}" for line in record.unreadable]
    warnings += report.warnings
    if warnings:
        result["warnings"] = warnings
    return result


def _workspace_group(ctx: Any) -> str | None:
    workspace = getattr(ctx, "active_workspace", None)
    return getattr(workspace, "active_group", None) if workspace is not None else None


def render(
    record: rr.HomeRecord,
    *,
    effort_id: str | None = None,
    limit: int | None = None,
    now: datetime | None = None,
) -> Report:
    """Render the report for a home's record.

    Args:
        record: The home's records, as read.
        effort_id: Narrow to this effort; it must be one of the home's.
        limit: The most lines each section shows.
        now: The clock a claim's age is read against; the current time when
            omitted.

    Returns:
        The report's text, counts and left-out lines.
    """
    now = now or datetime.now(timezone.utc)
    efforts = record.efforts
    tickets = [
        t
        for t in rr.by_time(list(record.tickets.values()), "opened_at")
        if effort_id is None or t.get("effort") == effort_id
    ]
    open_efforts = [
        e
        for e in rr.by_time(list(efforts.values()), "opened_at")
        if (effort_id is None or e["id"] == effort_id) and rr.is_open_effort(e)
    ]
    report = Report(text="", counts={})
    head = f"Standing report — home {record.home}" + (
        f", effort {effort_id}" if effort_id else " (no effort filter)"
    )
    out = [head]
    if effort_id is not None:
        out += _effort_block(record, efforts[effort_id])

    undecided = [
        t
        for t in tickets
        if t.get("kind") in ("question", "research")
        and rr.standing(record, t["id"]) != "closed"
    ]
    foggy = [e for e in open_efforts if str(e.get("fog") or "").strip()]
    frontier = set(rr.frontier(record, effort_id))
    kinds = Counter(t.get("kind") for t in undecided)
    report.counts["undecided"] = {
        "question": kinds["question"],
        "research": kinds["research"],
        "frontier": sum(1 for t in undecided if t["id"] in frontier),
        "fog": len(foggy),
    }
    out.append(
        f"{_UNDECIDED} — {_plural(kinds['question'], 'question ticket')} "
        f"({report.counts['undecided']['frontier']} on the frontier) · "
        f"{kinds['research']} research · fog: "
        + ("none" if not foggy else f"in {_plural(len(foggy), 'effort')}")
    )
    items = [(t.get("effort"), _ticket_line(record, t, now)) for t in undecided]
    items += [(e["id"], f"fog: {_first_line(str(e['fog']))}") for e in foggy]
    out += _grouped(report, _UNDECIDED, items, efforts, limit)

    work = [
        t
        for t in tickets
        if t.get("kind") == "work" and rr.standing(record, t["id"]) != "closed"
    ]
    blocked = sum(1 for t in work if rr.standing(record, t["id"]) == "blocked")
    on_frontier = sum(1 for t in work if t["id"] in frontier)
    report.counts["to_do"] = {
        "work": len(work),
        "frontier": on_frontier,
        "blocked": blocked,
    }
    out.append(
        f"{_TO_DO} — {_plural(len(work), 'work ticket')} "
        f"({on_frontier} on the frontier, {blocked} blocked)"
    )
    items = [(t.get("effort"), _ticket_line(record, t, now)) for t in work]
    out += _grouped(report, _TO_DO, items, efforts, limit)

    out += _decided(record, report, effort_id, limit)
    out.append("Cannot see: " + " · ".join(rr.CANNOT_SEE))
    out.append(rr.store_line(record, report.warnings))
    folders = len(rr.unreadable_folders(record))
    report.counts["unreadable"] = len(record.unreadable) - folders
    report.counts["unreadable_folders"] = folders
    report.text = "\n".join(out)
    return report


def _effort_block(record: rr.HomeRecord, effort: dict) -> list[str]:
    lines = [f"Goal: {_first_line(str(effort.get('goal') or ''))}"]
    fog = str(effort.get("fog") or "").strip()
    lines.append(f"Fog: {_first_line(fog) if fog else 'none'}")
    for t in rr.by_time(list(record.tickets.values()), "opened_at"):
        close = t.get("close")
        if t.get("effort") == effort["id"] and isinstance(close, dict):
            if close.get("word") == "out of scope":
                reason = close.get("detail") or "no reason given"
                lines.append(
                    f"Out of scope: {t['id']} "
                    f"{_first_line(str(t.get('text') or ''))} — {reason}"
                )
    return lines


def _decided(
    record: rr.HomeRecord, report: Report, effort_id: str | None, limit: int | None
) -> list[str]:
    if effort_id is None:
        answers = rr.current_answers(record)
        gates = rr.gate_lines(record)
    else:
        answers = rr.effort_answers(record, effort_id)
        gates = []
    heads = answers + [g.latest for g in gates]
    deciders = Counter(str(d.get("decider")) for d in heads)
    contributions = Counter(rr.contribution(d) or "unknown" for d in heads)
    subjects = sorted({rr.subject_key(d) for d in answers} | {g.subject for g in gates})
    report.counts["decided"] = {
        "heads": len(heads),
        "subjects": len(subjects),
        "by_decider": dict(sorted(deciders.items())),
        "by_contribution": dict(sorted(contributions.items())),
    }
    lines = [
        f"{_DECIDED} — {_plural(len(heads), 'current head')}, "
        f"{_plural(len(subjects), 'subject')} · decider: "
        + (" · ".join(f"{k} {v}" for k, v in sorted(deciders.items())) or "none")
    ]
    if heads:
        lines.append(
            "    · contribution: "
            + " · ".join(f"{k} {v}" for k, v in sorted(contributions.items()))
        )
    shown = 0
    left = 0
    for subject in subjects:
        own = [d for d in answers if rr.subject_key(d) == subject]
        own_gates = [g for g in gates if g.subject == subject]
        entries = [_answer_line(record, d) for d in own]
        entries += [_gate_line(record, g) for g in own_gates]
        keep = entries if limit is None else entries[: max(0, limit - shown)]
        left += len(entries) - len(keep)
        shown += len(keep)
        if not keep:
            continue
        prompt = (
            f"   {len(own)} current answers on this subject; check that none answers "
            "the same question twice"
            if len(own) >= 2
            else ""
        )
        lines.append(f"  {subject}{prompt}")
        lines += [f"    {entry}" for entry in keep]
    if left:
        report.left_out[_KEYS[_DECIDED]] = left
        lines.append(f"  {_plural(left, 'line')} left out of {_DECIDED}")
    return lines


def _answer_line(record: rr.HomeRecord, d: dict) -> str:
    length = rr.chain_length(record, d["id"])
    parts = [
        _gist(d.get("answer")),
        str(d.get("decider")),
        rr.contribution(d) or "unknown",
        str(d.get("timestamp") or "")[:10],
        d["id"],
    ]
    if length > 1:
        parts.append(f"{_ordinal(length)} answer")
    return "  ".join(parts)


def _gate_line(record: rr.HomeRecord, g: rr.GateLine) -> str:
    d = g.latest
    line = (
        f"{g.gate} {_gist(d.get('answer'))}  "
        f"{str(d.get('timestamp') or '')[:10]}  {d['id']}"
    )
    if g.earlier:
        line += f"  ({g.earlier} earlier)"
    mark = rr.version_mark(record.ctx, d)
    if mark is not None:
        line += f" · {mark}"
    return line


def _ticket_line(record: rr.HomeRecord, ticket: dict, now: datetime) -> str:
    tid = ticket["id"]
    state = rr.standing(record, tid)
    marks = [state]
    if state == "open":
        marks.append("frontier")
    if state == "claimed":
        age = _age(ticket.get("claim", {}).get("at"), now)
        marks[-1] = f"claimed {age}" if age else "claimed"
    open_blockers = [
        f"blocked by {home}/{bid} ({their})"
        for home, bid, their in rr.blockers(record, tid)
        if their != "closed"
    ]
    if state == "blocked":
        marks = []
    marks += open_blockers
    deferred = rr.deferred_on(ticket)
    if deferred:
        marks.append(f"deferred {deferred}")
    text = _first_line(str(ticket.get("text") or ""))
    return f"{ticket.get('kind')}  {' · '.join(marks)}  {text}  {tid}"


def _grouped(
    report: Report,
    section: str,
    items: list[tuple[str | None, str]],
    efforts: dict[str, dict],
    limit: int | None,
) -> list[str]:
    """Item lines under their effort, then the loose ones; a limit cuts the tail."""
    keep = items if limit is None else items[:limit]
    left = len(items) - len(keep)
    lines: list[str] = []
    in_efforts = sorted({e for e, _ in keep if e}, key=str)
    for eid in in_efforts:
        goal = efforts.get(eid, {}).get("goal") if eid in efforts else None
        lines.append(
            f"  effort {eid}" + (f" — {_first_line(str(goal))}" if goal else "")
        )
        lines += [f"    {line}" for e, line in keep if e == eid]
    loose = [line for e, line in keep if not e]
    if loose:
        lines.append("  loose")
        lines += [f"    {line}" for line in loose]
    if left:
        report.left_out[_KEYS[section]] = left
        lines.append(f"  {_plural(left, 'line')} left out of {section}")
    return lines


def _age(at: Any, now: datetime) -> str | None:
    try:
        then = datetime.fromisoformat(str(at))
    except ValueError:
        return None
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    hours = (now - then).total_seconds() / 3600
    if hours < 1:
        return f"{max(0, int(hours * 60))}m"
    if hours < 48:
        return f"{int(hours)}h"
    return f"{int(hours // 24)}d"


def _first_line(text: str) -> str:
    return text.strip().splitlines()[0] if text.strip() else ""


def _gist(answer: Any) -> str:
    line = _first_line(str(answer or ""))
    return line if len(line) <= _GIST_WIDTH else line[: _GIST_WIDTH - 1] + "…"


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _ordinal(n: int) -> str:
    suffix = (
        "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    )
    return f"{n}{suffix}"
