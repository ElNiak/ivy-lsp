"""Tests for the record action's determinations and amendments.

``ivy_workflow_state(action="record", act="determine" | "withdraw" | "correct")``
writes the model's (or a tool's) determination into its home's
``determinations/`` directory, amends one in place with history, opens the
question tickets a determination's gaps or a withdrawal call for, and writes the
determination's pointer row. Every session field is written null, carrying the
act's timestamp, for the plugin's stamping hook to fill.
"""

from __future__ import annotations

import errno
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.helpers.access_denied import deny_entering, deny_listing, lock_file
from tests.helpers.broken_folder import BROKEN_FOLDERS, broken_folder, deny_writing
from tests.helpers.record_acts import (
    TAG,
    determination_files,
    determine,
    determine_fields,
    journal_rows,
    plant_determination,
    record_act,
    stored_record,
)
from tests.record_fixtures import state as state_folder

VERIFY_ROW = {
    "kind": "journal_row",
    "pointer": {"home": "bgp", "event_id": "0123abcd4567"},
}


@pytest.fixture
def tool(record_tool):
    """The workflow-state handler and its workspace root, under a short name."""
    return record_tool


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _repo_with(root: Path, rel: str) -> str:
    """Make ``root`` a repository holding ``rel`` committed; return HEAD."""
    _git(root, "init", "-q")
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("#lang ivy1.7\n")
    _git(root, "add", rel)
    _git(root, "commit", "-q", "-m", "init")
    return _git(root, "rev-parse", "HEAD")


# ---------------------------------------------------------------------------
# determine: the record and its pointer row
# ---------------------------------------------------------------------------


async def test_determine_writes_the_determination(tool):
    fn, tmp = tool
    result = await determine(
        fn,
        alternatives=[
            {"text": "All ones", "argument": "RFC 4271 says so", "recommended": True},
            {"text": "All zeros"},
        ],
        rationale="the RFC fixes it",
        citations=[VERIFY_ROW],
    )

    did = result["determination_id"]
    assert result["record_id"] == did and did.startswith("d-")
    assert result["act"] == "determine"
    assert "ticket_id" not in result
    det = stored_record(tmp, "determinations", did)
    assert det["id"] == did
    assert det["decider"] == "model"
    assert det["question"].startswith("Which marker")
    assert det["answer"] == "All ones"
    assert det["subject"] == TAG
    assert det["rationale"] == "the RFC fixes it"
    assert det["alternatives"][0] == {
        "text": "All ones",
        "argument": "RFC 4271 says so",
        "recommended": True,
    }
    assert det["alternatives"][1] == {"text": "All zeros"}
    assert det["history"] == []
    assert det["workflow"] is None and det["phase"] is None
    assert "open_discrepancy" not in det


async def test_determine_leaves_the_session_fields_null_at_the_acts_time(tool):
    """The stamping hook fills a null field whose timestamp is the act's ``at``."""
    fn, tmp = tool
    result = await determine(fn, citations=[VERIFY_ROW])

    det = stored_record(tmp, "determinations", result["determination_id"])
    assert det["timestamp"] == result["at"]
    assert det["session_id"] is None
    assert det["ai_stamp"] is None
    (citation,) = det["citations"]
    assert citation["kind"] == "journal_row"
    assert citation["pointer"] == VERIFY_ROW["pointer"]
    assert citation["attached_at"] == result["at"]
    assert citation["attached_by"] is None
    assert citation["at_settling"] is True


async def test_determine_reads_workflow_and_phase_from_the_homes_flag(tool):
    fn, tmp = tool
    await fn(action="set", workflow="refine", phase="4", protocol="bgp")
    result = await determine(fn)

    det = stored_record(tmp, "determinations", result["determination_id"])
    assert (det["workflow"], det["phase"]) == ("refine", "4")


async def test_determine_writes_the_pointer_row_after_the_determination(tool):
    fn, tmp = tool
    result = await determine(fn)

    rows = journal_rows(tmp)
    assert [r["event_id"] for r in rows] == result["journal_event_ids"]
    (row,) = rows
    assert row["type"] == "decision"
    assert row["session_id"] is None
    assert row["payload"] == {
        "summary": "the marker is all ones",
        "determination_id": result["determination_id"],
    }


async def test_determine_rationale_defaults_to_not_given(tool):
    fn, tmp = tool
    result = await determine(fn)
    det = stored_record(tmp, "determinations", result["determination_id"])
    assert det["rationale"] == "not given"


@pytest.mark.parametrize("key", ["rationale", "open_discrepancy"])
async def test_a_non_text_rationale_or_discrepancy_is_refused(tool, key):
    fn, tmp = tool
    result = await record_act(fn, "determine", **determine_fields(**{key: 3}))
    assert result["success"] is False
    assert key in result["message"]
    assert determination_files(tmp) == []


async def test_determine_keeps_the_open_discrepancy(tool):
    fn, tmp = tool
    result = await determine(fn, open_discrepancy="§4.1 and §6.1 disagree")
    det = stored_record(tmp, "determinations", result["determination_id"])
    assert det["open_discrepancy"] == "§4.1 and §6.1 disagree"


async def test_determine_without_a_subject_writes_a_null_subject(tool):
    fn, tmp = tool
    result = await determine(fn, subject=None)
    det = stored_record(tmp, "determinations", result["determination_id"])
    assert det["subject"] is None


# ---------------------------------------------------------------------------
# determine: what it refuses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("decider", "names"),
    [
        ("user", "question recorder"),
        ("gate", "gate tally writer"),
        ("oracle", "model"),
    ],
)
async def test_determine_refuses_a_decider_it_does_not_write(tool, decider, names):
    fn, tmp = tool
    result = await record_act(fn, "determine", **determine_fields(decider=decider))
    assert result["success"] is False
    assert names in result["message"]
    assert determination_files(tmp) == []
    assert journal_rows(tmp) == []


async def test_determine_made_for_the_user_is_refused(tool):
    fn, tmp = tool
    result = await record_act(
        fn, "determine", **determine_fields(by="user", record_id="0123456789ab")
    )
    assert result["success"] is False
    assert "determine refused" in result["message"]
    assert "question recorder" in result["message"]
    assert determination_files(tmp) == []


@pytest.mark.parametrize("missing", ["question", "answer", "summary"])
async def test_determine_needs_its_text_fields(tool, missing):
    fn, tmp = tool
    fields = determine_fields()
    del fields[missing]
    result = await record_act(fn, "determine", **fields)
    assert result["success"] is False
    assert missing in result["message"]
    assert determination_files(tmp) == []


@pytest.mark.parametrize(
    "citations",
    [
        [],
        [{"kind": "file", "pointer": {"path": "bgp/bgp_stack/x.ivy"}}],
    ],
)
async def test_a_tool_determination_without_its_settling_result_is_refused(
    tool, citations
):
    fn, tmp = tool
    result = await record_act(
        fn, "determine", **determine_fields(decider="tool", citations=citations)
    )
    assert result["success"] is False
    assert "journal_row" in result["message"]
    assert "preserved_output" in result["message"]
    assert determination_files(tmp) == []


@pytest.mark.parametrize(
    "settling",
    [
        VERIFY_ROW,
        {
            "kind": "preserved_output",
            "pointer": {"digest": "ab" * 32, "size": 10, "sub_kind": "tool_output"},
        },
    ],
)
async def test_a_tool_determination_citing_its_result_is_written(tool, settling):
    fn, tmp = tool
    result = await determine(fn, decider="tool", citations=[settling])
    det = stored_record(tmp, "determinations", result["determination_id"])
    assert det["decider"] == "tool"


@pytest.mark.parametrize(
    "citation",
    [
        {"kind": "rumour", "pointer": {}},
        {"kind": "journal_row", "pointer": {"home": "bgp"}},
        {
            "kind": "journal_row",
            "pointer": {"home": "bgp", "event_id": "x", "row": "3"},
        },
        {"kind": "determination", "pointer": {"home": "bgp", "id": "t-0123456789ab"}},
        {
            "kind": "preserved_output",
            "pointer": {"digest": "ab", "size": 1, "sub_kind": "x"},
        },
        {"kind": "file"},
        "bgp/x.ivy",
        {"kind": "journal_row", "pointer": {"home": "bgp", "event_id": ""}},
        {
            "kind": "preserved_output",
            "pointer": {"digest": "ab" * 32, "size": -1, "sub_kind": "tool_output"},
        },
        {"kind": "file", "pointer": {"path": "bgp/x.ivy"}, "note": 3},
    ],
)
async def test_a_malformed_citation_is_refused(tool, citation):
    fn, tmp = tool
    result = await record_act(fn, "determine", **determine_fields(citations=[citation]))
    assert result["success"] is False
    assert "determine refused" in result["message"]
    assert "citation" in result["message"]
    assert determination_files(tmp) == []


async def test_a_citation_keeps_its_note(tool):
    fn, tmp = tool
    cited = {
        "kind": "file",
        "pointer": {"path": "bgp/x.ivy", "commit": "abc", "lines": "3-9"},
        "note": "the marker check",
    }
    result = await determine(fn, citations=[cited])
    (citation,) = stored_record(tmp, "determinations", result["determination_id"])[
        "citations"
    ]
    assert citation["pointer"] == cited["pointer"]
    assert citation["note"] == "the marker check"


@pytest.mark.parametrize(
    "alternatives",
    [
        [{"text": "a", "recommended": True}, {"text": "b", "recommended": True}],
        [{"argument": "no text"}],
        [{"text": "a", "weight": 3}],
        "a, b",
    ],
)
async def test_malformed_alternatives_are_refused(tool, alternatives):
    fn, tmp = tool
    result = await record_act(
        fn, "determine", **determine_fields(alternatives=alternatives)
    )
    assert result["success"] is False
    assert "determine refused" in result["message"]
    assert "alternative" in result["message"]
    assert determination_files(tmp) == []


@pytest.mark.parametrize(
    "subject",
    [
        {"kind": "rfc", "value": "x"},
        {"kind": "requirement_tag"},
        {"kind": "requirement_tag", "value": "x", "line": 3},
        "rfc4271:4.1",
    ],
)
async def test_a_malformed_subject_is_refused(tool, subject):
    fn, tmp = tool
    result = await record_act(fn, "determine", **determine_fields(subject=subject))
    assert result["success"] is False
    assert "subject" in result["message"]
    assert determination_files(tmp) == []


# ---------------------------------------------------------------------------
# The source version stamp
# ---------------------------------------------------------------------------


async def test_the_source_stamp_names_the_subjects_commit_and_path(tool):
    fn, tmp = tool
    head = _repo_with(tmp, "protocol-testing/bgp/bgp_stack/hdr.ivy")
    subject = {**TAG, "file": "protocol-testing/bgp/bgp_stack/hdr.ivy"}
    result = await determine(fn, subject=subject)

    stamp = stored_record(tmp, "determinations", result["determination_id"])[
        "source_stamp"
    ]
    assert stamp == {
        "commit": head,
        "path": "protocol-testing/bgp/bgp_stack/hdr.ivy",
        "dirty": False,
    }


async def test_the_source_stamp_marks_a_changed_file_dirty(tool):
    fn, tmp = tool
    _repo_with(tmp, "protocol-testing/bgp/hdr.ivy")
    (tmp / "protocol-testing/bgp/hdr.ivy").write_text("#lang ivy1.7\n# edited\n")
    result = await determine(
        fn, subject={**TAG, "file": "protocol-testing/bgp/hdr.ivy"}
    )
    stamp = stored_record(tmp, "determinations", result["determination_id"])[
        "source_stamp"
    ]
    assert stamp["dirty"] is True


@pytest.mark.parametrize(
    ("subject", "why"),
    [
        (TAG, "names no file"),
        ({**TAG, "file": "protocol-testing/bgp/absent.ivy"}, "source stamp"),
        (None, "no subject"),
    ],
)
async def test_an_uncomputable_source_stamp_is_null_with_a_warning(tool, subject, why):
    fn, tmp = tool
    result = await determine(fn, subject=subject)
    stamp = stored_record(tmp, "determinations", result["determination_id"])[
        "source_stamp"
    ]
    assert stamp == {"commit": None, "path": None, "dirty": None}
    assert any(why in w for w in result["warnings"])


async def test_a_plugin_topic_is_stamped_with_the_plugins_commit(
    tool, tmp_path, monkeypatch
):
    fn, tmp = tool
    plugin = tmp_path / "plugin-repo"
    plugin.mkdir()
    head = _repo_with(plugin, "plugins/p/plugin.json")
    monkeypatch.setenv("CLAUDE_PLUGIN_ROOT", str(plugin / "plugins" / "p"))
    result = await determine(
        fn, subject={"kind": "plugin_topic", "value": "the record action"}
    )
    stamp = stored_record(tmp, "determinations", result["determination_id"])[
        "source_stamp"
    ]
    assert stamp == {"commit": head, "path": "plugins/p", "dirty": False}


SNAP_SHA = "dd29f8029f3058e83b1d94ac6b701e7cc936ab27"


def _snapshot_in_a_repository(tmp_path: Path, manifest: str) -> Path:
    """A session snapshot under an enclosing repository, as the launcher lays it out.

    The snapshot is an export, not a checkout: ``git`` run in it answers for the
    repository around it.
    """
    outer = tmp_path / "panther"
    outer.mkdir()
    _repo_with(outer, "README")
    root = outer / ".plugin-snapshots" / SNAP_SHA
    root.mkdir(parents=True)
    (root / ".session-snapshot.json").write_text(manifest)
    return root


async def test_a_plugin_topic_under_a_snapshot_names_the_snapshots_commit(
    tool, tmp_path, monkeypatch
):
    fn, tmp = tool
    root = _snapshot_in_a_repository(tmp_path, '{"sha": "%s"}' % SNAP_SHA)
    monkeypatch.setenv("CLAUDE_PLUGIN_ROOT", str(root))
    result = await determine(
        fn, subject={"kind": "plugin_topic", "value": "the record action"}
    )
    stamp = stored_record(tmp, "determinations", result["determination_id"])[
        "source_stamp"
    ]
    assert stamp == {
        "commit": SNAP_SHA,
        "path": "plugins/panther-ivy-plugin",
        "dirty": False,
    }


async def test_a_plugin_topic_under_an_unreadable_snapshot_is_null_with_a_warning(
    tool, tmp_path, monkeypatch
):
    fn, tmp = tool
    root = _snapshot_in_a_repository(tmp_path, "{not json")
    monkeypatch.setenv("CLAUDE_PLUGIN_ROOT", str(root))
    result = await determine(fn, subject={"kind": "plugin_topic", "value": "x"})
    stamp = stored_record(tmp, "determinations", result["determination_id"])[
        "source_stamp"
    ]
    assert stamp == {"commit": None, "path": None, "dirty": None}
    assert any(".session-snapshot.json" in w for w in result["warnings"])


async def test_an_absent_file_in_a_repository_is_not_stamped(tool):
    fn, tmp = tool
    _repo_with(tmp, "protocol-testing/bgp/hdr.ivy")
    result = await determine(
        fn, subject={**TAG, "file": "protocol-testing/bgp/gone.ivy"}
    )
    stamp = stored_record(tmp, "determinations", result["determination_id"])[
        "source_stamp"
    ]
    assert stamp == {"commit": None, "path": None, "dirty": None}
    assert any("gone.ivy" in w for w in result["warnings"])


async def test_a_plugin_topic_without_a_plugin_root_is_null(tool, monkeypatch):
    fn, tmp = tool
    monkeypatch.delenv("CLAUDE_PLUGIN_ROOT", raising=False)
    result = await determine(fn, subject={"kind": "plugin_topic", "value": "x"})
    stamp = stored_record(tmp, "determinations", result["determination_id"])[
        "source_stamp"
    ]
    assert stamp == {"commit": None, "path": None, "dirty": None}
    assert any("plugin root" in w for w in result["warnings"])


# ---------------------------------------------------------------------------
# Gap tickets
# ---------------------------------------------------------------------------


async def test_each_gap_opens_a_question_ticket(tool):
    fn, tmp = tool
    result = await determine(fn, gaps=["Is the length checked?", "Who sends it?"])

    did = result["determination_id"]
    tids = result["gap_ticket_ids"]
    assert len(tids) == 2
    for tid, text in zip(tids, ["Is the length checked?", "Who sends it?"]):
        ticket = stored_record(tmp, "tickets", tid)
        assert ticket["kind"] == "question"
        assert ticket["text"] == text
        assert ticket["opened_by"] == "determination_writer"
        assert ticket["opened_at"] == result["at"]
        assert ticket["opener"] == {"kind": "determination", "home": "bgp", "id": did}
        assert ticket["subject"] == TAG
        assert "claim" not in ticket and "close" not in ticket
    opened = [r for r in journal_rows(tmp) if r["type"] == "ticket_opened"]
    assert [r["payload"] for r in opened] == [
        {
            "ticket_id": tid,
            "home": "bgp",
            "kind": "question",
            "effort_id": None,
            "by": "determination_writer",
        }
        for tid in tids
    ]
    assert set(result["journal_event_ids"]) == {
        r["event_id"] for r in journal_rows(tmp)
    }


@pytest.mark.parametrize("gaps", [["", "x"], "one gap", [3]])
async def test_malformed_gaps_are_refused(tool, gaps):
    fn, tmp = tool
    result = await record_act(fn, "determine", **determine_fields(gaps=gaps))
    assert result["success"] is False
    assert "determine refused" in result["message"]
    assert "gap" in result["message"]
    assert determination_files(tmp) == []


# ---------------------------------------------------------------------------
# Supersession
# ---------------------------------------------------------------------------


async def test_a_supersession_writes_the_new_determination_and_marks_each_head(tool):
    fn, tmp = tool
    first = await determine(fn)
    second = await determine(fn, answer="All zeros", summary="zeros after all")
    third = await determine(
        fn,
        answer="All ones, again",
        summary="ones",
        supersedes=[first["determination_id"], second["determination_id"]],
        rationale="merged",
    )

    new = third["determination_id"]
    assert third["superseded_ids"] == [
        first["determination_id"],
        second["determination_id"],
    ]
    for old in third["superseded_ids"]:
        det = stored_record(tmp, "determinations", old)
        (entry,) = det["history"]
        assert entry["kind"] == "supersession"
        assert entry["superseded_by"] == new
        assert entry["at"] == third["at"]
        assert entry["by"] is None
        assert entry["reason"] == "merged"
        assert det["answer"] in ("All ones", "All zeros")
    assert stored_record(tmp, "determinations", new)["history"] == []
    pointer = [r for r in journal_rows(tmp) if r["type"] == "decision"][-1]
    assert pointer["payload"]["determination_id"] == new


async def test_a_superseded_determination_is_not_a_head(tool):
    fn, tmp = tool
    first = await determine(fn)
    await determine(fn, supersedes=[first["determination_id"]])
    before = determination_files(tmp)

    result = await record_act(
        fn, "determine", **determine_fields(supersedes=[first["determination_id"]])
    )
    assert result["success"] is False
    assert "head" in result["message"]
    assert determination_files(tmp) == before


async def test_a_withdrawn_determination_is_a_head(tool):
    fn, tmp = tool
    first = await determine(fn)
    await record_act(fn, "withdraw", determination_id=first["determination_id"])
    result = await determine(fn, supersedes=[first["determination_id"]])
    assert result["superseded_ids"] == [first["determination_id"]]


@pytest.mark.parametrize(
    ("target_decider", "new_decider", "extra"),
    [
        ("tool", "model", {}),
        ("model", "tool", {}),
        ("gate", "model", {}),
        ("user", "model", {}),
    ],
)
async def test_a_supersession_outside_the_authority_rule_is_refused(
    tool, target_decider, new_decider, extra
):
    fn, tmp = tool
    if target_decider in ("user", "gate"):
        target = plant_determination(tmp, target_decider, **extra)
    else:
        target = (await determine(fn, decider=target_decider, citations=[VERIFY_ROW]))[
            "determination_id"
        ]
    before = determination_files(tmp)

    result = await record_act(
        fn,
        "determine",
        **determine_fields(
            decider=new_decider, citations=[VERIFY_ROW], supersedes=[target]
        ),
    )
    assert result["success"] is False
    assert "may not supersede" in result["message"]
    assert determination_files(tmp) == before


async def test_the_model_may_supersede_an_answer_the_user_typed(tool):
    fn, tmp = tool
    target = plant_determination(tmp, "user", own_answer="decide it later yourself")
    result = await determine(fn, supersedes=[target])
    (entry,) = stored_record(tmp, "determinations", target)["history"]
    assert entry["superseded_by"] == result["determination_id"]


async def test_a_cross_home_target_is_refused(tool):
    fn, tmp = tool
    other = await record_act(fn, "determine", protocol="quic", **determine_fields())
    result = await record_act(
        fn,
        "determine",
        **determine_fields(
            supersedes=[{"home": "quic", "id": other["determination_id"]}]
        ),
    )
    assert result["success"] is False
    assert "another home" in result["message"]
    assert determination_files(tmp) == []


@pytest.mark.parametrize("named", [[], "twice"])
async def test_an_empty_or_repeated_supersedes_is_refused(tool, named):
    fn, tmp = tool
    first = (await determine(fn))["determination_id"]
    supersedes = [first, first] if named == "twice" else named
    before = determination_files(tmp)
    result = await record_act(
        fn, "determine", **determine_fields(supersedes=supersedes)
    )
    assert result["success"] is False
    assert "supersedes" in result["message"]
    assert determination_files(tmp) == before
    assert stored_record(tmp, "determinations", first)["history"] == []


async def test_an_unknown_target_is_refused_and_nothing_is_written(tool):
    fn, tmp = tool
    result = await record_act(
        fn, "determine", **determine_fields(supersedes=["d-0123456789ab"])
    )
    assert result["success"] is False
    assert "d-0123456789ab" in result["message"]
    assert determination_files(tmp) == []
    assert journal_rows(tmp) == []


# ---------------------------------------------------------------------------
# Withdrawal
# ---------------------------------------------------------------------------


async def test_a_withdrawal_records_its_entry_and_opens_a_question_ticket(tool):
    fn, tmp = tool
    first = await determine(fn)
    rows_before = len(journal_rows(tmp))
    did = first["determination_id"]

    result = await record_act(fn, "withdraw", determination_id=did, reason="wrong RFC")
    assert result["success"] is True, result
    assert result["record_id"] == did == result["determination_id"]
    (entry,) = stored_record(tmp, "determinations", did)["history"]
    assert entry == {
        "kind": "withdrawal",
        "at": result["at"],
        "by": None,
        "reason": "wrong RFC",
    }
    tid = result["question_ticket_id"]
    ticket = stored_record(tmp, "tickets", tid)
    assert ticket["kind"] == "question"
    assert ticket["text"] == first_question()
    assert ticket["opener"] == {"kind": "determination", "home": "bgp", "id": did}
    assert ticket["subject"] == TAG
    assert ticket["opened_by"] == "withdrawal_writer"
    new_rows = journal_rows(tmp)[rows_before:]
    assert [r["type"] for r in new_rows] == ["ticket_opened"]
    assert new_rows[0]["payload"]["by"] == "withdrawal_writer"
    assert "reopened" not in new_rows[0]["payload"]


def first_question() -> str:
    return determine_fields()["question"]


async def test_a_withdrawal_reopens_the_question_ticket_its_close_cited(tool):
    fn, tmp = tool
    first = await determine(fn)
    did = first["determination_id"]
    opened = await record_act(fn, "open_ticket", kind="question", text="Which marker?")
    tid = opened["ticket_id"]
    await record_act(fn, "claim", ticket_id=tid)
    await record_act(fn, "close", ticket_id=tid, word="done", cites=[did])

    result = await record_act(fn, "withdraw", determination_id=did)
    assert result["question_ticket_id"] == tid
    ticket = stored_record(tmp, "tickets", tid)
    assert "close" not in ticket and "claim" not in ticket
    entry = ticket["history"][-1]
    assert entry["kind"] == "reopen"
    assert entry["at"] == result["at"] and entry["by"] is None
    assert entry["displaced"]["close"]["word"] == "done"
    row = journal_rows(tmp)[-1]
    assert row["type"] == "ticket_opened"
    assert row["payload"] == {
        "ticket_id": tid,
        "home": "bgp",
        "kind": "question",
        "effort_id": None,
        "by": "withdrawal_writer",
        "reopened": True,
    }
    assert len(list((state_folder(tmp) / "tickets").iterdir())) == 1


async def _refused_withdrawal(fn, tmp: Path, did: str) -> str:
    """The message of a withdrawal that is refused and writes nothing."""
    before = _tree(tmp)

    result = await record_act(fn, "withdraw", determination_id=did)

    assert result["success"] is False, result
    assert _tree(tmp) == before
    return result["message"]


@BROKEN_FOLDERS
async def test_a_withdrawal_over_a_broken_tickets_folder_writes_nothing(
    tool, shape, fault, remedy
):
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    folder = state_folder(tmp) / "tickets"
    broken_folder(folder, shape)

    assert await _refused_withdrawal(fn, tmp, did) == (
        f"withdraw refused: {folder} {fault}, so whether a ticket's close cites "
        f"{did} is not known. {remedy}."
    )


async def test_a_withdrawal_where_no_ticket_can_be_listed_names_the_remedy(
    tool, monkeypatch
):
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    folder = state_folder(tmp) / "tickets"
    folder.mkdir()
    deny_listing(monkeypatch, folder)

    assert await _refused_withdrawal(fn, tmp, did) == (
        f"withdraw refused: {folder} cannot be read or entered, so whether a "
        f"ticket's close cites {did} is not known. Change its permissions."
    )


async def test_a_withdrawal_that_lists_no_ticket_for_another_cause_names_no_remedy(
    tool, monkeypatch
):
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    folder = state_folder(tmp) / "tickets"
    folder.mkdir()
    listdir = os.listdir

    def broken(path="."):
        if str(path) == str(folder):
            raise OSError(errno.EIO, "Input/output error", str(path))
        return listdir(path)

    monkeypatch.setattr(os, "listdir", broken)

    assert await _refused_withdrawal(fn, tmp, did) == (
        f"withdraw refused: {folder} cannot be listed ([Errno 5] Input/output "
        f"error: '{folder}'), so whether a ticket's close cites {did} is not known."
    )


def _tree(tmp_path: Path) -> dict[Path, bytes]:
    files = (p for p in state_folder(tmp_path).rglob("*") if p.is_file())
    return {path: path.read_bytes() for path in files}


@BROKEN_FOLDERS
async def test_a_determination_whose_gaps_cannot_be_filed_writes_nothing(
    tool, shape, fault, remedy
):
    fn, tmp = tool
    await determine(fn)
    folder = state_folder(tmp) / "tickets"
    broken_folder(folder, shape)
    before = _tree(tmp)
    fields = determine_fields(gaps=["Which port?"], ai_output="the model's text")

    result = await record_act(fn, "determine", **fields)

    assert result["success"] is False, result
    assert result["message"] == (
        f"determine refused: {folder} {fault}, so no ticket can be filed in the home "
        f"of protocol 'bgp'. {remedy}. Nothing was written."
    )
    assert _tree(tmp) == before


async def test_a_determination_with_no_gap_needs_no_tickets_folder(tool):
    fn, tmp = tool
    state_folder(tmp).mkdir()
    broken_folder(state_folder(tmp) / "tickets", "a link to nothing")
    await determine(fn)


@pytest.mark.parametrize("act", ["determine", "withdraw"])
@pytest.mark.parametrize("denied", ["tickets", ".panther-ivy"])
async def test_an_act_that_cannot_write_its_ticket_writes_nothing(
    tool, monkeypatch, act, denied
):
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    folder = state_folder(tmp)
    if denied == "tickets":
        folder = folder / "tickets"
        folder.mkdir()
    deny_writing(monkeypatch, folder)
    before = _tree(tmp)

    if act == "withdraw":
        result = await record_act(fn, act, determination_id=did)
    else:
        result = await record_act(
            fn, act, **determine_fields(gaps=["Which port?"], ai_output="x")
        )

    assert result["success"] is False, result
    start, what = f"{act} refused: ", "no ticket"
    if denied == ".panther-ivy":
        # Refused before any act: nothing at all can be filed there.
        start, what = "", "nothing"
    assert result["message"] == (
        f"{start}{folder} cannot be written to, so {what} can be filed in the home "
        "of protocol 'bgp'. Change its permissions or unlock it. Nothing was written."
    )
    assert _tree(tmp) == before


async def test_a_withdrawal_names_the_tickets_it_cannot_reopen(tool):
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    tids = []
    for text in ("reopened", "broken YAML", "citations", "id", "history", "no history"):
        opened = await record_act(fn, "open_ticket", kind="question", text=text)
        tids.append(opened["ticket_id"])
        await record_act(fn, "close", ticket_id=tids[-1], word="done", cites=[did])
    folder = state_folder(tmp) / "tickets"

    def spoil(tid: str, change) -> None:
        ticket = stored_record(tmp, "tickets", tid)
        change(ticket)
        (folder / f"{tid}.yaml").write_text(yaml.safe_dump(ticket))

    (folder / f"{tids[1]}.yaml").write_text("text: [unclosed\n")
    spoil(tids[2], lambda t: t["close"].update(citations="abc"))
    spoil(tids[3], lambda t: t.update(id=tids[0]))
    spoil(tids[4], lambda t: t.update(history="abc"))
    spoil(tids[5], lambda t: t.pop("history"))

    result = await record_act(fn, "withdraw", determination_id=did)

    assert result["success"] is True, result
    unusable = ", ".join(f"{tid}.yaml" for tid in sorted(tids[1:5]))
    assert (
        "4 ticket file(s) unreadable or of a wrong shape, not reopened for "
        f"{did}: {unusable}"
    ) in result["warnings"]
    assert "close" not in stored_record(tmp, "tickets", tids[0])
    assert "close" in stored_record(tmp, "tickets", tids[4])
    [entry] = stored_record(tmp, "tickets", tids[5])["history"]
    assert entry["kind"] == "reopen"


async def test_a_withdrawal_writes_no_pointer_row(tool):
    fn, tmp = tool
    first = await determine(fn)
    await record_act(fn, "withdraw", determination_id=first["determination_id"])
    assert [r["type"] for r in journal_rows(tmp)].count("decision") == 1


async def test_a_withdrawal_defaults_its_reason(tool):
    fn, tmp = tool
    first = await determine(fn)
    await record_act(fn, "withdraw", determination_id=first["determination_id"])
    entry = stored_record(tmp, "determinations", first["determination_id"])["history"][
        0
    ]
    assert entry["reason"] == "not given"


@pytest.mark.parametrize("decider", ["tool", "user", "gate"])
async def test_the_record_action_withdraws_only_the_models_determination(tool, decider):
    fn, tmp = tool
    if decider == "tool":
        target = (await determine(fn, decider="tool", citations=[VERIFY_ROW]))[
            "determination_id"
        ]
    else:
        target = plant_determination(tmp, decider)
    result = await record_act(fn, "withdraw", determination_id=target)
    assert result["success"] is False
    assert "may not withdraw" in result["message"]
    assert stored_record(tmp, "determinations", target)["history"] == []


async def test_a_second_withdrawal_is_refused(tool):
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    await record_act(fn, "withdraw", determination_id=did)
    result = await record_act(fn, "withdraw", determination_id=did)
    assert result["success"] is False
    assert "withdrawn" in result["message"]
    assert len(stored_record(tmp, "determinations", did)["history"]) == 1


async def test_a_superseded_determination_is_not_withdrawn(tool):
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    await determine(fn, supersedes=[did])
    result = await record_act(fn, "withdraw", determination_id=did)
    assert result["success"] is False
    assert "superseded" in result["message"]


# ---------------------------------------------------------------------------
# Correction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("decider", ["model", "tool"])
async def test_a_correction_replaces_the_subject_and_keeps_the_old_one(tool, decider):
    fn, tmp = tool
    did = (await determine(fn, decider=decider, citations=[VERIFY_ROW]))[
        "determination_id"
    ]
    stamp_before = stored_record(tmp, "determinations", did)["source_stamp"]
    rows_before = journal_rows(tmp)
    new_subject = {"kind": "requirement_tag", "value": "rfc4271:4.1:length"}

    result = await record_act(
        fn, "correct", determination_id=did, subject=new_subject, reason="typo"
    )
    assert result["success"] is True, result
    assert result["record_id"] == did
    det = stored_record(tmp, "determinations", did)
    assert det["subject"] == new_subject
    assert det["history"] == [
        {
            "kind": "correction",
            "at": result["at"],
            "by": None,
            "reason": "typo",
            "displaced": TAG,
            "displaced_source_stamp": stamp_before,
        }
    ]
    # Stamped again from the new subject, which names no file: null, as before.
    assert det["source_stamp"] == stamp_before
    assert journal_rows(tmp) == rows_before


@pytest.mark.parametrize("decider", ["user", "gate"])
async def test_a_correction_of_a_user_or_gate_determination_is_refused(tool, decider):
    fn, tmp = tool
    target = plant_determination(tmp, decider)
    result = await record_act(
        fn, "correct", determination_id=target, subject={**TAG, "value": "x"}
    )
    assert result["success"] is False
    assert "may not correct" in result["message"]
    assert stored_record(tmp, "determinations", target)["subject"] == TAG


@pytest.mark.parametrize("subject", [None, {"kind": "rfc", "value": "x"}])
async def test_a_correction_needs_a_well_formed_subject(tool, subject):
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    result = await record_act(fn, "correct", determination_id=did, subject=subject)
    assert result["success"] is False
    assert "subject" in result["message"]
    assert stored_record(tmp, "determinations", did)["history"] == []


async def test_an_amendment_of_an_unknown_determination_is_refused(tool):
    fn, tmp = tool
    for act in ("withdraw", "correct"):
        result = await record_act(
            fn, act, determination_id="d-0123456789ab", subject=TAG
        )
        assert result["success"] is False
        assert "d-0123456789ab" in result["message"]


# ---------------------------------------------------------------------------
# A record that cannot be written
# ---------------------------------------------------------------------------


@BROKEN_FOLDERS
async def test_a_broken_determinations_folder_is_named_before_the_output_is_kept(
    tool, shape, fault, remedy
):
    fn, tmp = tool
    await record_act(fn, "open_ticket", kind="work", text="an act that makes the lock")
    folder = state_folder(tmp) / "determinations"
    broken_folder(folder, shape)
    before = _tree(tmp)

    result = await record_act(
        fn, "determine", **determine_fields(ai_output="the model's text")
    )

    assert result["success"] is False, result
    assert result["message"] == (
        f"determine refused: {folder} {fault}, so no determination can be filed in "
        f"the home of protocol 'bgp'. {remedy}. Nothing was written."
    )
    assert _tree(tmp) == before


@pytest.mark.parametrize("act", ["determine", "withdraw", "correct", "attach"])
async def test_a_determination_that_cannot_be_replaced_is_named(tool, monkeypatch, act):
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    path = state_folder(tmp) / "determinations" / f"{did}.yaml"
    lock_file(monkeypatch, path)
    before = _tree(tmp)
    citation = {"kind": "determination", "pointer": {"home": "bgp", "id": did}}
    fields = {
        "determine": determine_fields(supersedes=[did], ai_output="the model's text"),
        "withdraw": {"determination_id": did},
        "correct": {"determination_id": did, "subject": TAG},
        "attach": {"determination_id": did, "citations": [citation]},
    }

    result = await record_act(fn, act, **fields[act])

    assert result["success"] is False, result
    assert result["message"] == (
        f"{act} refused: {path} is locked against any change, so determination {did} "
        "cannot be written again. Unlock the file. Nothing was written."
    )
    assert _tree(tmp) == before


@pytest.mark.parametrize("act", ["determine", "withdraw", "correct", "attach"])
async def test_an_act_names_the_closed_folder_of_the_determination_it_reads(
    tool, monkeypatch, act
):
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    folder = state_folder(tmp) / "determinations"
    before = _tree(tmp)
    fields = {"determination_id": did, "subject": TAG, "citations": []}
    if act == "determine":
        fields = determine_fields(supersedes=[did])
    with monkeypatch.context() as patch:
        deny_entering(patch, folder)
        result = await record_act(fn, act, **fields)

    assert result["success"] is False, result
    assert result["message"] == (
        f"{act} refused: {folder} cannot be written to, so no determination can be "
        "filed in the home of protocol 'bgp'. Change its permissions or unlock it. "
        "Nothing was written."
    )
    assert _tree(tmp) == before


async def _closed_question(fn, did: str) -> str:
    opened = await record_act(fn, "open_ticket", kind="question", text="Which marker?")
    tid = opened["ticket_id"]
    await record_act(fn, "close", ticket_id=tid, word="done", cites=[did])
    return tid


async def test_a_withdrawal_that_cannot_reopen_its_ticket_writes_nothing(
    tool, monkeypatch
):
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    tids = [await _closed_question(fn, did) for _ in range(2)]
    # The last of the two: the first alone would have been reopened by then.
    path = state_folder(tmp) / "tickets" / f"{max(tids)}.yaml"
    lock_file(monkeypatch, path)
    before = _tree(tmp)

    result = await record_act(fn, "withdraw", determination_id=did)

    assert result["success"] is False, result
    assert result["message"] == (
        f"withdraw refused: {path} is locked against any change, so ticket "
        f"{max(tids)} cannot be written again. Unlock the file. Nothing was written."
    )
    assert _tree(tmp) == before


async def test_a_withdrawal_reopens_a_ticket_whose_file_is_read_only(tool):
    """A rename replaces a file whatever the file's own permissions are."""
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    tid = await _closed_question(fn, did)
    (state_folder(tmp) / "tickets" / f"{tid}.yaml").chmod(0o444)

    result = await record_act(fn, "withdraw", determination_id=did)

    assert result["success"] is True, result
    assert "close" not in stored_record(tmp, "tickets", tid)


async def test_a_reopened_ticket_keeps_no_null_claim(tool):
    fn, tmp = tool
    did = (await determine(fn))["determination_id"]
    tid = await _closed_question(fn, did)
    path = state_folder(tmp) / "tickets" / f"{tid}.yaml"
    path.write_text(
        yaml.safe_dump({**stored_record(tmp, "tickets", tid), "claim": None})
    )

    await record_act(fn, "withdraw", determination_id=did)

    ticket = stored_record(tmp, "tickets", tid)
    assert "claim" not in ticket
    assert list(ticket["history"][-1]["displaced"]) == ["close"]
