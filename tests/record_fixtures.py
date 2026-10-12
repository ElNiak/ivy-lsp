"""Hand-written records for the reader's tests.

The record action writes only ``model`` and ``tool`` determinations; a user's
is the question recorder's and a gate's the gate tally writer's, so those two
are written here as YAML in the shapes those writers produce. Every record
holds its shape's required fields (``record_schema.RECORD_SCHEMA``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

T0 = "2026-10-01T10:00:00+00:00"


def state(root: Path, home: str = "bgp") -> Path:
    return root / "protocol-testing" / home / ".panther-ivy"


def write(root: Path, directory: str, record: dict, home: str = "bgp") -> dict:
    folder = state(root, home) / directory
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{record['id']}.yaml").write_text(
        yaml.safe_dump(record, sort_keys=False)
    )
    return record


def determination(
    root: Path,
    did: str,
    *,
    decider: str = "model",
    subject: dict | None = None,
    question: str = "Which reading?",
    answer: str = "A",
    alternatives: list[dict] | None = None,
    timestamp: str = T0,
    history: list[dict] | None = None,
    citations: list[dict] | None = None,
    source_stamp: dict | None = None,
    home: str = "bgp",
    **extra: Any,
) -> dict:
    record = {
        "id": did,
        "timestamp": timestamp,
        "session_id": "s-1",
        "workflow": "refine",
        "phase": "verify",
        "subject": subject,
        "question": question,
        "alternatives": alternatives if alternatives is not None else [],
        "answer": answer,
        "rationale": "because",
        "decider": decider,
        "ai_stamp": None,
        "source_stamp": source_stamp or {"commit": None, "path": None, "dirty": None},
        "citations": citations if citations is not None else [],
        "history": history if history is not None else [],
    }
    record.update(extra)
    return write(root, "determinations", record, home)


def ticket(
    root: Path,
    tid: str,
    *,
    kind: str = "work",
    text: str = "a ticket",
    opened_at: str = T0,
    blockers: list[dict] | None = None,
    home: str = "bgp",
    **extra: Any,
) -> dict:
    record = {
        "id": tid,
        "kind": kind,
        "text": text,
        "opened_at": opened_at,
        "opened_by": "session",
        "blockers": blockers if blockers is not None else [],
        "notes": [],
        "history": [],
    }
    record.update(extra)
    return write(root, "tickets", record, home)


def effort(
    root: Path, eid: str, *, goal: str = "a goal", fog: str = "", home: str = "bgp"
) -> dict:
    record = {
        "id": eid,
        "goal": goal,
        "fog": fog,
        "notes": [],
        "opened_at": T0,
        "opened_by": "user",
        "opened_citations": [],
        "history": [],
    }
    return write(root, "efforts", record, home)


def close(
    word: str = "done", cites: list[str] | None = None, home: str = "bgp"
) -> dict:
    return {
        "by": "holder",
        "at": T0,
        "word": word,
        "citations": [
            {
                "kind": "determination",
                "pointer": {"home": home, "id": did},
                "attached_at": T0,
                "attached_by": None,
                "at_settling": True,
            }
            for did in cites or []
        ],
    }


def superseded_by(did: str, at: str = T0) -> dict:
    return {
        "kind": "supersession",
        "at": at,
        "by": None,
        "reason": "a better answer",
        "superseded_by": did,
    }


def withdrawal(at: str = T0) -> dict:
    return {"kind": "withdrawal", "at": at, "by": None, "reason": "taken back"}


def gate_verdict_citation(gate: str, verdict: str = "SOUND") -> dict:
    return {
        "kind": "journal_row",
        "pointer": {"home": "bgp", "event_id": "ev-1"},
        "attached_at": T0,
        "attached_by": None,
        "at_settling": True,
        "payload_copy": {"gate": gate, "verdict": verdict, "vote": "3-0"},
    }


def file_subject(path: str) -> dict:
    return {"kind": "file_symbol", "value": path, "file": path}


def tag_subject(tag: str, path: str | None = None) -> dict:
    subject = {"kind": "requirement_tag", "value": tag}
    if path is not None:
        subject["file"] = path
    return subject
