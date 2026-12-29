"""The record action's acts, and what they write under a protocol's folder."""

from __future__ import annotations

from pathlib import Path

import yaml

from tests.record_fixtures import state as state_folder

TAG = {"kind": "requirement_tag", "value": "rfc4271:4.1:marker"}


def stored_record(tmp_path: Path, kind_dir: str, rid: str, home: str = "bgp") -> dict:
    """Read the record *rid* from the folder of its kind.

    Args:
        tmp_path: The workspace root.
        kind_dir: The kind's folder, such as ``determinations``.
        rid: The record's id.
        home: The protocol the record is under.

    Returns:
        The record.
    """
    return yaml.safe_load(
        (state_folder(tmp_path, home) / kind_dir / f"{rid}.yaml").read_text()
    )


def determination_files(tmp_path: Path, home: str = "bgp") -> list[str]:
    """List the file names of the determinations stored under *home*.

    Args:
        tmp_path: The workspace root.
        home: The protocol.

    Returns:
        The names, sorted; empty when the folder does not exist.
    """
    directory = state_folder(tmp_path, home) / "determinations"
    return sorted(p.name for p in directory.iterdir()) if directory.exists() else []


def journal_rows(tmp_path: Path, home: str = "bgp") -> list[dict]:
    """Read the workflow journal of the protocol *home*.

    Args:
        tmp_path: The workspace root.
        home: The protocol.

    Returns:
        The journal's rows; empty when there is no journal.
    """
    journal = state_folder(tmp_path, home) / "workflow-journal.yaml"
    return yaml.safe_load(journal.read_text()) if journal.exists() else []


async def record_act(fn, act: str, protocol: str | None = "bgp", **state):
    """Call the record action with one act.

    Args:
        fn: The tool's handler.
        act: The act, such as ``determine``.
        protocol: The protocol the call names.
        **state: The act's fields.

    Returns:
        The tool's result.
    """
    return await fn(action="record", act=act, protocol=protocol, state=state)


def determine_fields(**over) -> dict:
    """Return the fields of a valid ``determine`` act.

    Args:
        **over: Fields to add or to put in place of the default ones.

    Returns:
        The fields.
    """
    fields = {
        "decider": "model",
        "question": "Which marker value does a well-formed header carry?",
        "answer": "All ones",
        "summary": "the marker is all ones",
        "subject": TAG,
    }
    fields.update(over)
    return fields


async def determine(fn, **over) -> dict:
    """Make a ``determine`` act that must succeed.

    Args:
        fn: The tool's handler.
        **over: As :func:`determine_fields` takes them.

    Returns:
        The tool's result.
    """
    result = await record_act(fn, "determine", **determine_fields(**over))
    assert result["success"] is True, result
    return result


def plant_determination(tmp_path: Path, decider: str, **extra) -> str:
    """Write a determination another writer made (the user's, a gate's).

    Args:
        tmp_path: The workspace root.
        decider: ``user`` or ``gate``.
        **extra: Fields to add or to put in place of the default ones.

    Returns:
        The determination's id.
    """
    did = "d-" + {"user": "aaaa", "gate": "bbbb"}[decider] + "00000000"
    directory = state_folder(tmp_path) / "determinations"
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "id": did,
        "timestamp": "2026-10-11T10:00:00+00:00",
        "session_id": "s-1",
        "workflow": None,
        "phase": None,
        "subject": TAG,
        "question": "q",
        "alternatives": [],
        "answer": "a",
        "rationale": "not given",
        "decider": decider,
        "ai_stamp": None,
        "source_stamp": {"commit": None, "path": None, "dirty": None},
        "citations": [],
        "history": [],
        **extra,
    }
    (directory / f"{did}.yaml").write_text(yaml.safe_dump(record))
    return did
