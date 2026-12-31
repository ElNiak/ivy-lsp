"""The record action stores a subject's file and a cited path from the Workspace root.

Every act of ``ivy_workflow_state(action="record")`` that writes a subject
(``determine``, ``open_ticket``, ``correct``, and the question a ``withdraw`` opens)
places its file through ``ivy_lsp/mcp/tools/workspace_file.py``, and every ``file``
citation it takes (a determination's, a ticket's sources, a close's ``cites``) is
placed through the pointer resolver, so the record keeps one form: relative to the
Workspace root under it, absolute outside it. The reply's warnings say what a file was
placed from. A correction stamps the new subject again and keeps the stamp it
displaced.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from tests.helpers.workflow_state_tool import MockToolContext, registered_workflow_state

REL = "protocol-testing/bgp/bgp_stack/hdr.ivy"
GIVEN = "bgp/bgp_stack/hdr.ivy"
NOTE = f"subject file placed from '{GIVEN}' as '{REL}'"
TAG = {"kind": "requirement_tag", "value": "rfc4271:4.1:marker"}
NULL_STAMP = {"commit": None, "path": None, "dirty": None}


@pytest.fixture
def tool(tmp_path):
    (tmp_path / "protocol-testing" / "bgp").mkdir(parents=True)
    ctx = MockToolContext(root=str(tmp_path))
    return registered_workflow_state(ctx), tmp_path


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(root: Path, rel: str = REL) -> str:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("#lang ivy1.7\n")
    _git(root, "init", "-q")
    _git(root, "add", rel)
    _git(root, "commit", "-q", "-m", "init")
    return _git(root, "rev-parse", "HEAD")


def _state(root: Path) -> Path:
    return root / "protocol-testing" / "bgp" / ".panther-ivy"


def _record(root: Path, directory: str, rid: str) -> dict:
    return yaml.safe_load((_state(root) / directory / f"{rid}.yaml").read_text())


def _rows(root: Path) -> list[dict]:
    journal = _state(root) / "workflow-journal.yaml"
    return yaml.safe_load(journal.read_text()) if journal.exists() else []


async def _act(fn, act: str, **state) -> dict:
    result = await fn(action="record", act=act, protocol="bgp", state=state)
    assert result["success"] is True, result
    return result


async def _determine(fn, **over) -> dict:
    fields = {
        "decider": "model",
        "question": "Which marker value does a well-formed header carry?",
        "answer": "All ones",
        "summary": "the marker is all ones",
        "subject": TAG,
    }
    fields.update(over)
    return await _act(fn, "determine", **fields)


async def test_a_determination_places_its_subjects_file_and_stamps_it(tool):
    fn, tmp = tool
    head = _commit(tmp)
    result = await _determine(
        fn, subject={**TAG, "file": GIVEN}, gaps=["which marker?"]
    )
    det = _record(tmp, "determinations", result["determination_id"])
    assert det["subject"] == {**TAG, "file": REL}
    assert det["source_stamp"] == {"commit": head, "path": REL, "dirty": False}
    assert NOTE in result["warnings"]
    (gap,) = result["gap_ticket_ids"]
    assert _record(tmp, "tickets", gap)["subject"] == {**TAG, "file": REL}


async def test_a_file_naming_nothing_is_written_as_given_and_the_reply_says_so(tool):
    fn, tmp = tool
    result = await _determine(fn, subject={**TAG, "file": "bgp/gone.ivy"})
    det = _record(tmp, "determinations", result["determination_id"])
    assert det["subject"]["file"] == "bgp/gone.ivy"
    assert det["source_stamp"] == NULL_STAMP
    warnings = result["warnings"]
    assert any(
        w.startswith("subject file not placed: no file at 'bgp/gone.ivy'")
        for w in warnings
    )
    assert any(w.startswith("source stamp not computed for ") for w in warnings)


async def test_a_correction_places_the_new_file_and_stamps_it_again(tool):
    fn, tmp = tool
    head = _commit(tmp)
    did = (await _determine(fn))["determination_id"]
    result = await _act(
        fn, "correct", determination_id=did, subject={**TAG, "file": GIVEN}
    )
    det = _record(tmp, "determinations", did)
    assert det["subject"] == {**TAG, "file": REL}
    assert det["source_stamp"] == {"commit": head, "path": REL, "dirty": False}
    (entry,) = det["history"]
    assert entry["displaced"] == TAG
    assert entry["displaced_source_stamp"] == NULL_STAMP
    assert NOTE in result["warnings"]


async def test_an_opened_tickets_subject_is_placed(tool):
    fn, tmp = tool
    _commit(tmp)
    result = await _act(
        fn,
        "open_ticket",
        kind="question",
        text="which?",
        subject={**TAG, "file": GIVEN},
    )
    assert _record(tmp, "tickets", result["ticket_id"])["subject"] == {
        **TAG,
        "file": REL,
    }
    assert NOTE in result["warnings"]


async def test_a_withdrawal_places_the_subject_of_the_question_it_opens(tool):
    fn, tmp = tool
    _commit(tmp)
    did = (await _determine(fn))["determination_id"]
    # A record written before placing existed keeps its form on disk;
    # the new ticket is placed.
    path = _state(tmp) / "determinations" / f"{did}.yaml"
    record = yaml.safe_load(path.read_text())
    record["subject"] = {**TAG, "file": GIVEN}
    path.write_text(yaml.safe_dump(record))
    result = await _act(fn, "withdraw", determination_id=did)
    ticket = _record(tmp, "tickets", result["question_ticket_id"])
    assert ticket["subject"] == {**TAG, "file": REL}
    assert _record(tmp, "determinations", did)["subject"] == {**TAG, "file": GIVEN}


async def test_a_file_citation_is_placed_through_the_resolver(tool):
    fn, tmp = tool
    _commit(tmp)
    result = await _determine(
        fn,
        citations=[
            {"kind": "file", "pointer": {"path": GIVEN}},
            {"kind": "file", "pointer": {"path": REL}},
        ],
    )
    det = _record(tmp, "determinations", result["determination_id"])
    assert [c["pointer"]["path"] for c in det["citations"]] == [REL, REL]
    assert not any("unresolved" in c for c in det["citations"])
    placed = [w for w in result.get("warnings", []) if "placed from" in w]
    assert placed == [f"citation 1 path placed from '{GIVEN}' as '{REL}'"]


async def test_a_source_at_its_commit_is_placed_at_that_commit(tool):
    fn, tmp = tool
    head = _commit(tmp)
    (tmp / REL).unlink()
    result = await _act(
        fn,
        "open_ticket",
        kind="work",
        text="from a source",
        citations=[{"kind": "file", "pointer": {"path": GIVEN, "commit": head}}],
    )
    (source,) = _record(tmp, "tickets", result["ticket_id"])["opened_citations"]
    assert source["pointer"] == {"path": REL, "commit": head}
    assert "unresolved" not in source


async def test_a_closes_cites_are_placed_and_its_row_carries_the_placed_path(tool):
    fn, tmp = tool
    findings = "protocol-testing/bgp/research/findings.md"
    (tmp / findings).parent.mkdir(parents=True)
    (tmp / findings).write_text("# findings\n")
    tid = (await _act(fn, "open_ticket", kind="research", text="what does FRR send?"))[
        "ticket_id"
    ]
    result = await _act(
        fn, "close", ticket_id=tid, word="done", cites=["bgp/research/findings.md"]
    )
    close = _record(tmp, "tickets", tid)["close"]
    (cite,) = close["citations"]
    assert cite["pointer"] == {"path": findings}
    assert "unresolved" not in cite
    (row,) = [r for r in _rows(tmp) if r["type"] == "ticket_closed"]
    assert row["payload"]["cites"] == [findings]
    assert (
        f"cite 1 path placed from 'bgp/research/findings.md' as '{findings}'"
        in result["warnings"]
    )
