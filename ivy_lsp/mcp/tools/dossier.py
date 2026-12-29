"""The Derivation dossier: ``ivy_workflow_state(action="dossier")``.

The dossier is the evaluator's view: one home's determinations reproduced
word for word for a reader who has never seen the harness. Deterministic code
renders it and no model writes any sentence of it, so it is not AI output and
carries no certification checks of its own. It reads the home through the one
reader the Standing report also uses (:mod:`ivy_lsp.mcp.tools.record_reader`),
so the two views cannot disagree, and it resolves every pointer again through
:mod:`ivy_lsp.mcp.tools.pointer_resolver`.

What is stored is reproduced as fenced blocks, each under a ``Source:``
caption, and each block is compared byte-exact with its source; the result is
written into the header. Gaps are rendered where they occur, flagged and
counted, never refused. A preserved output up to :data:`INLINE_LIMIT` bytes is
inlined; a larger one is carried beside the dossier, named by its digest.

Every run is kept in the preserved-output store under the ``dossier``
sub-kind, and a self-contained copy (the Markdown and every preserved output
it references, each named by its digest) is exported into a dated directory
under the home's ``dossiers/``. A run that names no home writes nothing. The
action runs only when called.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ivy_lsp.mcp.tools import error_response, invalid_argument
from ivy_lsp.mcp.tools import pointer_resolver as pr
from ivy_lsp.mcp.tools import record_reader as rr
from ivy_lsp.mcp.tools.plugin_snapshot import snapshot_identity
from ivy_lsp.mcp.tools.preserved import preserve, write_once
from ivy_lsp.mcp.tools.workflow_state import _write_destination, _write_fault

#: The largest preserved output inlined in the dossier; a larger one is
#: carried beside it, named by its digest.
INLINE_LIMIT = 65_536
#: A b1-b5 cell of a determination that cites no preserved AI output.
NO_AI_OUTPUT = "no AI output cited"
#: A b1-b5 cell of a determination that cites AI output but holds no check.
NOT_RECORDED = "not recorded: no check was written"
EXPORT_DIR = "dossiers"
EXPORT_NAME = "dossier.md"

_CHECKS = ("b1", "b2", "b3", "b4", "b5")
_NO_FINAL_NEWLINE = " · no final newline"
_FENCE_RE = re.compile(r"^(`{3,})\n(.*?)^\1$", re.M | re.S)
_GIT_TIMEOUT_S = 2.0
_STATUS_TIMEOUT_S = 20.0


@dataclass
class Dossier:
    """A rendered dossier.

    Attributes:
        text: The Markdown, header included.
        counts: Subjects, determinations, open tickets, gaps and blocks.
        carried: Every preserved output the dossier references, by digest.
        warnings: Why the store's size is not in the text, when it is not.
    """

    text: str
    counts: dict[str, Any]
    carried: dict[str, bytes] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Run:
    ctx: Any
    record: rr.HomeRecord
    session_folder: Any
    gaps: Counter = field(default_factory=Counter)
    sources: list[bytes | None] = field(default_factory=list)
    carried: dict[str, bytes] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def block(self, caption: str, content: str, source: bytes | None) -> str:
        """A fenced block, its source kept for the byte-exact check."""
        self.sources.append(source)
        return block(caption, content)


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def block(caption: str, content: str) -> str:
    """A caption line and the content in a fence no run of backticks in it can close.

    Content without a final newline gets one before the closing fence, and the
    caption says so, so the block's bytes can be read back exactly.
    """
    runs = [len(m) for m in re.findall(r"`+", content)]
    fence = "`" * max(3, max(runs, default=0) + 1)
    if content.endswith("\n"):
        return f"{caption}\n{fence}\n{content}{fence}\n"
    return f"{caption}{_NO_FINAL_NEWLINE}\n{fence}\n{content}\n{fence}\n"


def blocks_of(text: str) -> list[str]:
    """Every fenced block's content, in order, as :func:`block` wrote it."""
    out = []
    for match in _FENCE_RE.finditer(text):
        content = match.group(2)
        start = text.rfind("\n", 0, max(0, match.start() - 1)) + 1
        caption = text[start : max(start, match.start() - 1)]
        if caption.endswith(_NO_FINAL_NEWLINE) and content.endswith("\n"):
            content = content[:-1]
        out.append(content)
    return out


def check_blocks(text: str, sources: list[bytes | None]) -> tuple[int, int, list[int]]:
    """Compare each block of ``text`` byte-exact with its source.

    Args:
        text: The rendered Markdown.
        sources: Each block's source bytes in order; None where the source
            cannot be read now, which is not compared.

    Returns:
        How many blocks were compared, how many are byte-exact, and the
        1-based numbers of those that differ. A block count that disagrees
        with the sources counts every block as differing.
    """
    found = blocks_of(text)
    if len(found) != len(sources):
        return len(found), 0, list(range(1, len(found) + 1))
    compared = exact = 0
    differ = []
    for n, (content, source) in enumerate(zip(found, sources), start=1):
        if source is None:
            continue
        compared += 1
        if content.encode("utf-8") == source:
            exact += 1
        else:
            differ.append(n)
    return compared, exact, differ


# ---------------------------------------------------------------------------
# The action
# ---------------------------------------------------------------------------


def handle_dossier(
    ctx: Any, protocol: str | None, effort_id: str | None, subject_prefix: str | None
) -> dict:
    """Render, keep and export the dossier of the home ``protocol`` names.

    Args:
        ctx: The tool context; its workspace root locates the homes.
        protocol: The home. Required: a run that names no home writes nothing.
        effort_id: Narrow to this effort, reached through its closes.
        subject_prefix: Narrow to the subjects starting with this text.

    Returns:
        ``success``, ``protocol_dir``, ``location`` (the export directory),
        ``digest`` and ``size`` (of the Markdown), ``counts``,
        ``preserved_output`` and any ``warnings``; or an ``error_response``
        naming why nothing was written.
    """
    if not protocol:
        return invalid_argument(
            "ivy_workflow_state",
            "A dossier is written into one home: pass 'protocol' (a protocol name "
            "or 'plugin'). A run that names no home writes nothing.",
        )
    try:
        record = rr.read_home(ctx, protocol)
    except rr.NoHome as exc:
        return exc.refusal
    _, refusal = _write_destination(ctx, protocol)
    if refusal is not None:
        return refusal
    fault = _write_fault(os.path.join(record.state_dir, EXPORT_DIR))
    if fault is not None:
        why, remedy = fault
        return error_response(
            f"{why}, so no dossier can be exported in the home of protocol "
            f"'{protocol}'. {remedy} Nothing was written."
        )
    if effort_id is not None:
        refusal = rr.effort_refusal(record, effort_id)
        if refusal is not None:
            return refusal
    rendered = render(ctx, record, effort_id=effort_id, subject_prefix=subject_prefix)
    content = rendered.text.encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    warnings = [f"record left out, {line}" for line in record.unreadable]
    warnings += rendered.warnings

    kept = preserve(ctx, protocol, "dossier", content)
    if isinstance(kept, str):
        warnings.append(kept)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    location = Path(record.state_dir, EXPORT_DIR, f"{stamp}-{digest[:12]}")
    try:
        write_once(location, EXPORT_NAME, content)
        for carried_digest, data in rendered.carried.items():
            write_once(location, carried_digest, data)
    except OSError as exc:
        warnings.append(f"the export under {location} was not written: {exc}")

    result: dict[str, Any] = {
        "success": True,
        "protocol_dir": os.path.dirname(record.state_dir),
        "location": str(location),
        "digest": digest,
        "size": len(content),
        "counts": rendered.counts,
        "preserved_output": kept if isinstance(kept, dict) else None,
    }
    if warnings:
        result["warnings"] = warnings
    return result


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render(
    ctx: Any,
    record: rr.HomeRecord,
    *,
    effort_id: str | None = None,
    subject_prefix: str | None = None,
    now: datetime | None = None,
    session_folder: Any = pr.OWN_SESSION,
) -> Dossier:
    """Render the dossier for a home's record.

    Args:
        ctx: The tool context, for resolving pointers and stamping commits.
        record: The home's records, as read.
        effort_id: Narrow to this effort; it must be one of the home's.
        subject_prefix: Narrow to the subjects starting with this text.
        now: The generation time; the current time when omitted.
        session_folder: As :func:`pointer_resolver.resolve` takes it.

    Returns:
        The Markdown, its counts and the preserved outputs it references.
    """
    run = _Run(ctx=ctx, record=record, session_folder=session_folder)
    lineages = _lineages(record, effort_id, subject_prefix)
    subjects = sorted({subject for subject, _ in lineages})

    sections = []
    table = [
        "| Subject | Current answer | Decider | Contribution | Chain "
        "| b1 | b2 | b3 | b4 | b5 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    rendered_ids: list[str] = []
    for subject in subjects:
        own = [chain for s, chain in lineages if s == subject]
        heads = [chain[-1] for chain in own]
        table.append(_table_row(run, subject, heads, own))
        lines = [f"## Subject: {subject}", ""]
        for head, chain in zip(heads, own):
            lines.append(f"Current answer: {_gist(head)} ({len(chain)} on its chain)")
        lines.append("")
        for chain in own:
            lines.append(f"### Lineage ending {chain[-1]['id']}")
            lines.append("")
            for d in chain:
                lines.append(_determination(run, d))
                rendered_ids.append(d["id"])
        sections.append("\n".join(lines))

    open_section, open_count = _open_tickets(
        record, effort_id, subject_prefix, lineages
    )
    body_parts = [
        "## Subjects\n\n" + "\n".join(table) + "\n",
        *sections,
        open_section,
    ]
    body_main = "\n".join(body_parts)
    limitations = _limitations(run, record, effort_id)
    body = limitations + "\n" + body_main
    # The limitations block holds no fenced block, so the sources stay in order.
    compared, exact, differ = check_blocks(body, run.sources)
    not_compared = sum(1 for s in run.sources if s is None)
    header = _header(
        ctx,
        record,
        effort_id,
        subject_prefix,
        now,
        body,
        compared,
        exact,
        differ,
        not_compared,
    )
    counts = {
        "subjects": len(subjects),
        "determinations": len(rendered_ids),
        "open_tickets": open_count,
        "gaps": dict(sorted(run.gaps.items())),
        "blocks": {
            "total": len(run.sources),
            "compared": compared,
            "byte_exact": exact,
            "differ": len(differ),
            "not_compared": not_compared,
        },
    }
    return Dossier(
        text=header + "\n\n" + body,
        counts=counts,
        carried=run.carried,
        warnings=run.warnings,
    )


def _lineages(
    record: rr.HomeRecord, effort_id: str | None, subject_prefix: str | None
) -> list[tuple[str, list[dict]]]:
    """Each question lineage in range, as (subject, chain oldest first).

    A lineage is everything a supersession led to one determination no
    supersession names, a withdrawn one included; a gate's determinations on
    one subject and gate form one lineage of re-runs.
    """
    if effort_id is not None:
        reached = {d["id"] for d in rr.effort_heads(record, effort_id)}
    else:
        reached = None
    out: list[tuple[str, list[dict]]] = []
    for d in rr.by_time(list(record.determinations.values())):
        if d.get("decider") == "gate" or rr.superseded_by(d) is not None:
            continue
        if reached is not None and d["id"] not in reached:
            continue
        out.append((rr.subject_key(d), rr.chain(record, d["id"])))
    for line in rr.gate_lines(record):
        if reached is not None and line.latest["id"] not in reached:
            continue
        chain = rr.by_time(
            [
                d
                for d in record.determinations.values()
                if d.get("decider") == "gate"
                and rr.subject_key(d) == line.subject
                and (rr.gate_of(d) or "unknown") == line.gate
            ]
        )
        out.append((line.subject, chain))
    if subject_prefix:
        out = [(s, c) for s, c in out if s.startswith(subject_prefix)]
    return out


def _header(
    ctx: Any,
    record: rr.HomeRecord,
    effort_id: str | None,
    subject_prefix: str | None,
    now: datetime | None,
    body: str,
    compared: int,
    exact: int,
    differ: list[int],
    not_compared: int,
) -> str:
    if effort_id:
        scope = f"effort {effort_id}"
    elif subject_prefix:
        scope = f'subjects starting "{subject_prefix}"'
    else:
        scope = "the whole home"
    when = (now or datetime.now(timezone.utc)).isoformat()
    check = (
        f"Byte-exact check: {compared} block{'s' if compared != 1 else ''}, "
        f"{exact} byte-exact"
    )
    if differ:
        numbers = ", ".join(str(n) for n in differ)
        check += (
            f", {len(differ)} differ{'s' if len(differ) == 1 else ''} (block {numbers})"
        )
    if not_compared:
        check += f", {not_compared} not compared (source unresolvable now)"
    return "\n".join(
        [
            f"# Derivation dossier — home {record.home}",
            f"Range: {scope}",
            f"Generated: {when}",
            f"PANTHER: {_panther_commit(ctx)}",
            f"Plugin: {_plugin_commit()}",
            f"Body digest: sha256:{hashlib.sha256(body.encode('utf-8')).hexdigest()}",
            check,
        ]
    )


def _limitations(run: _Run, record: rr.HomeRecord, effort_id: str | None) -> str:
    lines = ["## Limitations", ""]
    if run.gaps:
        lines.append(
            "Gaps: " + " · ".join(f"{k} {v}" for k, v in sorted(run.gaps.items()))
        )
    else:
        lines.append("Gaps: none")
    if record.unreadable:
        left_out = rr.unreadable_folders(record)
        files = len(record.unreadable) - len(left_out)
        if files:
            left_out.insert(0, str(files))
        lines.append(f"Records left out as unreadable: {' · '.join(left_out)}")
    lines.append("Cannot see: " + " · ".join(rr.CANNOT_SEE))
    lines.append(rr.store_line(record, run.warnings))
    if effort_id is not None:
        effort = record.efforts[effort_id]
        lines.append(f"Effort: {effort_id} — {str(effort.get('goal') or '').strip()}")
        fog = str(effort.get("fog") or "").strip()
        lines.append(f"Fog: {fog if fog else 'none'}")
    return "\n".join(lines) + "\n"


def _table_row(
    run: _Run, subject: str, heads: list[dict], chains: list[list[dict]]
) -> str:
    cells = [
        subject,
        " ; ".join(_gist(h) for h in heads),
        " ; ".join(str(h.get("decider")) for h in heads),
        " ; ".join(rr.contribution(h) or "unknown" for h in heads),
        " ; ".join(str(len(c)) for c in chains),
    ]
    for check in _CHECKS:
        cells.append(" ; ".join(_check_cell(h, check) for h in heads))
    return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"


def _determination(run: _Run, d: dict) -> str:
    record = run.record
    did = d["id"]
    decider = str(d.get("decider"))
    if decider == "gate":
        decider = f"gate {rr.gate_of(d) or 'unknown'}"
    marks = [decider, str(d.get("timestamp") or "")]
    successor = rr.superseded_by(d)
    if successor:
        marks.append(f"superseded by {successor}")
    if rr.is_withdrawn(d):
        marks.append("withdrawn")
    version = rr.version_mark(run.ctx, d)
    if version:
        marks.append(version)
    out = [f"#### {did} — {' · '.join(marks)}", ""]
    where = f"determination {record.home}/{did}"
    out.append(
        run.block(
            f"Source: {where}, question",
            str(d.get("question") or ""),
            str(d.get("question") or "").encode("utf-8"),
        )
    )
    alternatives = d.get("alternatives") or []
    if alternatives:
        dumped = yaml.safe_dump(alternatives, sort_keys=False, allow_unicode=True)
        out.append(
            run.block(f"Source: {where}, alternatives", dumped, dumped.encode("utf-8"))
        )
    else:
        out.append("Alternatives: none recorded")
    out.append(
        run.block(
            f"Source: {where}, answer",
            str(d.get("answer") or ""),
            str(d.get("answer") or "").encode("utf-8"),
        )
    )
    rationale = str(d.get("rationale") or "not given")
    if rationale == "not given":
        run.gaps["rationale not given"] += 1
        out.append("Rationale: not given")
    else:
        out.append(
            run.block(
                f"Source: {where}, rationale", rationale, rationale.encode("utf-8")
            )
        )
    out.append("")
    out.append(
        f"- Decider: {d.get('decider')} · Contribution: "
        f"{rr.contribution(d) or 'unknown'} · What a human changed: {_a4(d)}"
    )
    out.append(f"- Subject: {_subject_line(d.get('subject'))}")
    out.append(
        f"- Session: {d.get('session_id') or 'not stamped'} · workflow "
        f"{d.get('workflow') or 'none'} · phase {d.get('phase') or 'none'}"
    )
    out.append(f"- Source version: {_stamp_line(d.get('source_stamp'))}")
    out.append(f"- AI stamp: {_ai_stamp_line(d.get('ai_stamp'))}")
    discrepancy = d.get("open_discrepancy")
    if discrepancy:
        run.gaps["open discrepancy"] += 1
        out.append("")
        out.append(
            run.block(
                f"FLAG: open discrepancy. Source: {where}, open_discrepancy",
                str(discrepancy),
                str(discrepancy).encode("utf-8"),
            )
        )
    out += _history(run, d)
    out += _certification(run, d)
    out += _citations(run, d)
    return "\n".join(out) + "\n"


def _history(run: _Run, d: dict) -> list[str]:
    lines = []
    for entry in d.get("history") or []:
        if not isinstance(entry, dict):
            continue
        kind = entry.get("kind")
        who = entry.get("by") or "session"
        reason = entry.get("reason") or "not given"
        if kind == "supersession":
            lines.append(
                f"- History: {entry.get('at')} superseded by "
                f"{entry.get('superseded_by')}: {reason}"
            )
        elif kind == "withdrawal":
            reopened = rr.reopened_for(run.record, d["id"])
            tail = (
                f"; reopened {', '.join(reopened)}"
                if reopened
                else "; no ticket reopened"
            )
            lines.append(
                f"- History: {entry.get('at')} withdrawn by {who}: {reason}{tail}"
            )
        elif kind == "correction":
            lines.append(
                f"- History: {entry.get('at')} subject corrected by {who}: {reason}; "
                f"displaced {_subject_line(entry.get('displaced'))}"
            )
        else:
            lines.append(f"- History: {entry.get('at')} {kind} by {who}: {reason}")
    return lines


def _citations(run: _Run, d: dict) -> list[str]:
    citations = [c for c in d.get("citations") or [] if isinstance(c, dict)]
    if not citations:
        run.gaps["none cited"] += 1
        return ["- Citations: none cited", ""]
    out = [f"- Citations: {len(citations)}", ""]
    for citation in citations:
        out.append(_citation(run, citation))
    return out


def _citation(run: _Run, citation: dict) -> str:
    kind = str(citation.get("kind"))
    pointer = citation.get("pointer")
    pointer = pointer if isinstance(pointer, dict) else {}
    stamp = (
        f"attached {citation.get('attached_at')} by "
        f"{citation.get('attached_by') or 'session'}, "
        + ("at settling" if citation.get("at_settling") else "later")
    )
    lines = []
    if citation.get("unresolved"):
        run.gaps["unresolved"] += 1
        lines.append(f"unresolved: {citation['unresolved']}")
    if citation.get("note"):
        lines.append(f"Note: {citation['note']}")
    if kind == "certification_check":
        dumped = yaml.safe_dump(pointer, sort_keys=False, allow_unicode=True)
        caption = f"Source: certification check {pointer.get('check')} ({stamp})"
        return "\n".join(
            [run.block(caption, dumped, dumped.encode("utf-8")), *lines, ""]
        )

    # A citation already unresolved when it was written, and still not
    # resolving, is its write-time gap, not a second one. "Unresolvable now" is
    # a pointer that has stopped resolving since.
    resolved_bytes = None
    resolved = pr.resolve(
        run.ctx,
        kind,
        pointer,
        home=run.record.home,
        session_folder=run.session_folder,
    )
    if not isinstance(resolved, pr.Unresolvable):
        resolved_bytes = resolved
    elif not citation.get("unresolved"):
        run.gaps["unresolvable now"] += 1
        lines.append(f"unresolvable now: {resolved.reason}")
    caption = f"{_caption(run, kind, pointer, citation)} ({stamp})"

    if kind == "journal_row":
        copy = citation.get("payload_copy")
        if copy is None:
            lines.append("no payload copy was taken")
            return "\n".join([caption, *lines, ""])
        stored = pr.payload_bytes(copy)
        if resolved_bytes is not None and stored != resolved_bytes:
            run.gaps["copy differs from the live row"] += 1
            lines.append("differs from the live row")
        return "\n".join(
            [*lines, run.block(caption, stored.decode("utf-8"), resolved_bytes), ""]
        )
    if kind in ("file", "preserved_output") and resolved_bytes is not None:
        if kind == "preserved_output":
            run.carried[pointer["digest"]] = resolved_bytes
        text = _text_or_none(resolved_bytes)
        if kind == "preserved_output" and (
            text is None or len(resolved_bytes) > INLINE_LIMIT
        ):
            lines.append(f"carried beside the dossier as {pointer['digest']}")
            return "\n".join([caption, *lines, ""])
        if text is None:
            lines.append("not UTF-8 text; not inlined")
            return "\n".join([caption, *lines, ""])
        return "\n".join([*lines, run.block(caption, text, resolved_bytes), ""])
    return "\n".join([caption, *lines, ""])


def _caption(run: _Run, kind: str, pointer: dict, citation: dict) -> str:
    if kind == "file":
        where = pointer.get("path")
        if pointer.get("lines"):
            where = f"{where}, lines {pointer['lines']}"
        if pointer.get("commit"):
            repo = _repo_name(run.ctx, str(pointer.get("path")))
            version = f"{repo}@{pointer['commit']}"
        else:
            version = "working tree"
        if pointer.get("dirty"):
            version += f", dirty {pointer.get('digest') or 'no digest'}"
        return f"Source: {where} ({version})"
    if kind == "journal_row":
        return (
            f"Source: {pointer.get('home')} journal, event {pointer.get('event_id')} "
            f"(payload copied {citation.get('attached_at')})"
        )
    if kind == "preserved_output":
        if not pointer.get("digest"):
            return f"Source: preserved output, not kept ({pointer.get('sub_kind')})"
        return (
            f"Source: preserved output {pointer.get('digest')} "
            f"({pointer.get('size')} bytes, {pointer.get('sub_kind')})"
        )
    if kind == "question_record":
        if "log" in pointer:
            return (
                f"Source: question record {pointer.get('log')}/{pointer.get('row_id')}"
            )
        return (
            f"Source: {pointer.get('home')} Question history, "
            f"row {pointer.get('row_id')}"
        )
    if kind == "determination":
        return f"Source: determination {pointer.get('home')}/{pointer.get('id')}"
    return f"Source: {kind} {pointer}"


# ---------------------------------------------------------------------------
# Certification items
# ---------------------------------------------------------------------------


def _ai_outputs(d: dict) -> list[dict]:
    return [
        c
        for c in d.get("citations") or []
        if isinstance(c, dict)
        and c.get("kind") == "preserved_output"
        and isinstance(c.get("pointer"), dict)
        and c["pointer"].get("sub_kind") == "ai_output"
    ]


def _checks(d: dict) -> dict[str, dict]:
    """The latest stored check of each kind, by its attach time."""
    found: dict[str, dict] = {}
    for c in d.get("citations") or []:
        if not (isinstance(c, dict) and c.get("kind") == "certification_check"):
            continue
        check = c.get("pointer")
        if isinstance(check, dict) and check.get("check") in _CHECKS:
            found[check["check"]] = check
    return found


def _check_cell(d: dict, check: str) -> str:
    if not _ai_outputs(d):
        return NO_AI_OUTPUT
    stored = _checks(d).get(check)
    if stored is None:
        return NOT_RECORDED
    return str(stored.get("result"))


def _certification(run: _Run, d: dict) -> list[str]:
    ai = _ai_outputs(d)
    if not ai:
        return [f"- Certification: {NO_AI_OUTPUT}"]
    prompts = [
        c
        for c in d.get("citations") or []
        if isinstance(c, dict)
        and c.get("kind") == "preserved_output"
        and isinstance(c.get("pointer"), dict)
        and c["pointer"].get("sub_kind") == "prompt"
    ]
    lines = [
        f"- Certification: AI output cited {len(ai)} time{'s' if len(ai) != 1 else ''}"
    ]
    usable = [p for p in prompts if not p.get("unresolved")]
    if usable:
        lines.append(
            f"  - prompt: {', '.join(p['pointer'].get('digest', '?') for p in usable)}"
        )
    else:
        run.gaps["prompt not preserved"] += 1
        reasons = [str(p["unresolved"]) for p in prompts if p.get("unresolved")]
        lines.append(
            "  - prompt: "
            + (
                reasons[0]
                if reasons
                else "not preserved: no prompt citation beside the AI output"
            )
        )
    stored = _checks(d)
    for check in _CHECKS:
        found = stored.get(check)
        if found is None:
            run.gaps["check not recorded"] += 1
            lines.append(f"  - {check}: {NOT_RECORDED}")
            continue
        result = str(found.get("result"))
        if result.startswith("not verified"):
            run.gaps["not verified"] += 1
        # A check nobody ran names no runner; a forbidden runner's names no access.
        ran = [f"{key} {found[key]}" for key in ("runner", "access") if key in found]
        line = f"  - {check}: {result}" + (f" ({', '.join(ran)})" if ran else "")
        if check in ("b2", "b3") and "runner" in found:
            line += f"; {_independence(found)}"
        lines.append(line)
    return lines


def _independence(check: dict) -> str:
    runner = check.get("runner")
    if runner in ("user", "tool"):
        return f"independent of the AI output (runner: {runner})"
    if runner == "model":
        return "not independent (runner: model)"
    return f"independence not derivable (runner: {runner})"


def _a4(d: dict) -> str:
    """What a human changed, by the rule that derives Contribution."""
    contribution = rr.contribution(d)
    return {
        "human-authored": "wrote their own answer",
        "human-ratified": "took the recommendation",
        "human-chosen": "picked an alternative not recommended, or several",
    }.get(contribution or "", "no human answer")


# ---------------------------------------------------------------------------
# Open tickets
# ---------------------------------------------------------------------------


def _open_tickets(
    record: rr.HomeRecord,
    effort_id: str | None,
    subject_prefix: str | None,
    lineages: list[tuple[str, list[dict]]],
) -> tuple[str, int]:
    in_range_ids = {d["id"] for _, chain in lineages for d in chain}
    open_tickets = [
        t
        for t in rr.by_time(list(record.tickets.values()), "opened_at")
        if rr.standing(record, t["id"]) != "closed"
        and (effort_id is None or t.get("effort") == effort_id)
    ]
    shown, untied = [], 0
    for t in open_tickets:
        if subject_prefix:
            subject = t.get("subject")
            tied = (
                isinstance(subject, dict)
                and str(subject.get("value") or "").startswith(subject_prefix)
            ) or _opener_id(t) in in_range_ids
            if not tied:
                untied += 1
                continue
        shown.append(t)
    lines = ["## Open tickets", ""]
    for t in shown:
        opener = _opener_id(t)
        tail = f" · opened by {opener}" if opener else ""
        text = str(t.get("text") or "").strip().splitlines()
        lines.append(
            f"- {t.get('kind')} {t['id']} · {rr.standing(record, t['id'])} · "
            f"{text[0] if text else ''}{tail}"
        )
    if not shown:
        lines.append("- none")
    if subject_prefix:
        lines.append(
            f"- {untied} open ticket{'s' if untied != 1 else ''} not tied to this range"
        )
    return "\n".join(lines) + "\n", len(shown)


def _opener_id(ticket: dict) -> str | None:
    opener = ticket.get("opener")
    if isinstance(opener, dict) and opener.get("kind") == "determination":
        return opener.get("id")
    return None


# ---------------------------------------------------------------------------
# Small renderings
# ---------------------------------------------------------------------------


def _gist(d: dict) -> str:
    text = str(d.get("answer") or "").strip().splitlines()
    first = text[0] if text else ""
    return first if len(first) <= 60 else first[:59] + "…"


def _subject_line(subject: Any) -> str:
    if not isinstance(subject, dict):
        return "none recorded"
    line = f"{subject.get('kind')} {subject.get('value')}"
    if subject.get("file") and subject.get("file") != subject.get("value"):
        line += f" (file {subject['file']})"
    return line


def _stamp_line(stamp: Any) -> str:
    if not isinstance(stamp, dict) or not stamp.get("commit"):
        return "not computed"
    dirty = " (dirty)" if stamp.get("dirty") else ""
    return f"{stamp.get('path')} at {stamp.get('commit')}{dirty}"


def _ai_stamp_line(stamp: Any) -> str:
    if not isinstance(stamp, dict):
        return "none recorded"
    models = ", ".join(str(m) for m in stamp.get("models") or []) or "none read"
    plugin = f"{stamp.get('plugin_version')} @ {stamp.get('plugin_commit')}"
    if stamp.get("plugin_dirty"):
        plugin += " (dirty)"
    return (
        f"models {models} · Claude Code {stamp.get('claude_code_version')} "
        f"· plugin {plugin}"
    )


def _text_or_none(data: bytes) -> str | None:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


# ---------------------------------------------------------------------------
# Commits
# ---------------------------------------------------------------------------


def _git(cwd: str, *args: str, timeout: float = _GIT_TIMEOUT_S) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout,
    ).stdout.strip()


def _commit_line(top: str) -> str:
    try:
        commit = _git(top, "rev-parse", "HEAD")
    except (OSError, subprocess.SubprocessError):
        return "not a checkout"
    try:
        dirty = bool(
            _git(
                top,
                "status",
                "--porcelain",
                "--untracked-files=no",
                timeout=_STATUS_TIMEOUT_S,
            )
        )
        return f"{commit} ({'dirty' if dirty else 'clean'})"
    except (OSError, subprocess.SubprocessError):
        return f"{commit} (dirty mark not computed)"


def _panther_commit(ctx: Any) -> str:
    """The outermost repository holding the workspace root: PANTHER's checkout."""
    root = getattr(ctx, "root", None)
    if not root:
        return "not a checkout"
    try:
        top = _git(root, "rev-parse", "--show-toplevel")
    except (OSError, subprocess.SubprocessError):
        return "not a checkout"
    for _ in range(8):
        try:
            outer = _git(top, "rev-parse", "--show-superproject-working-tree")
        except (OSError, subprocess.SubprocessError):
            break
        if not outer:
            break
        top = outer
    return _commit_line(top)


def _plugin_commit() -> str:
    root = os.environ.get("CLAUDE_PLUGIN_ROOT", "").strip()
    if not root:
        return "not visible to the engine (CLAUDE_PLUGIN_ROOT is unset)"
    # A session snapshot is no checkout: git there would name the repository around it.
    snapshot = snapshot_identity(root)
    if snapshot.is_snapshot:
        if snapshot.sha is None:
            return f"snapshot identity not read: {snapshot.problem}"
        return f"{snapshot.sha} (snapshot, clean)"
    return _commit_line(root)


def _repo_name(ctx: Any, path: str) -> str:
    folder = os.path.dirname(os.path.join(getattr(ctx, "root", None) or "", path))
    while folder and not os.path.isdir(folder):
        folder = os.path.dirname(folder)
    try:
        return os.path.basename(_git(folder or ".", "rev-parse", "--show-toplevel"))
    except (OSError, subprocess.SubprocessError):
        return "unknown repository"
