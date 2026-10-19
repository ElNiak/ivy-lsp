"""Tests for the record action's determinations and amendments.

``ivy_workflow_state(action="record", act="determine" | "withdraw" | "correct")``
writes the model's (or a tool's) determination into its home's
``determinations/`` directory, amends one in place with history, opens the
question tickets a determination's gaps or a withdrawal call for, and writes the
determination's pointer row. Every session field is written null, carrying the
act's timestamp, for the plugin's stamping hook to fill.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from tests.test_tool_workflow_state import (  # noqa: E402
    MockToolContext,
    _register_and_capture,
)

TAG = {"kind": "requirement_tag", "value": "rfc4271:4.1:marker"}
VERIFY_ROW = {
    "kind": "journal_row",
    "pointer": {"home": "bgp", "event_id": "0123abcd4567"},
}


@pytest.fixture
def tool(tmp_path):
    for home in ("bgp", "quic"):
        (tmp_path / "protocol-testing" / home).mkdir(parents=True)
    ctx = MockToolContext(root=str(tmp_path))
    return _register_and_capture(ctx), tmp_path


def _state(tmp_path: Path, home: str = "bgp") -> Path:
    return tmp_path / "protocol-testing" / home / ".panther-ivy"


def _record(tmp_path: Path, kind_dir: str, rid: str, home: str = "bgp") -> dict:
    return yaml.safe_load(
        (_state(tmp_path, home) / kind_dir / f"{rid}.yaml").read_text()
    )


def _determinations(tmp_path: Path, home: str = "bgp") -> list[str]:
    directory = _state(tmp_path, home) / "determinations"
    return sorted(p.name for p in directory.iterdir()) if directory.exists() else []


def _rows(tmp_path: Path, home: str = "bgp") -> list[dict]:
    journal = _state(tmp_path, home) / "workflow-journal.yaml"
    return yaml.safe_load(journal.read_text()) if journal.exists() else []


async def _act(fn, act: str, protocol: str | None = "bgp", **state):
    return await fn(action="record", act=act, protocol=protocol, state=state)


def _fields(**over) -> dict:
    fields = {
        "decider": "model",
        "question": "Which marker value does a well-formed header carry?",
        "answer": "All ones",
        "summary": "the marker is all ones",
        "subject": TAG,
    }
    fields.update(over)
    return fields


async def _determine(fn, **over) -> dict:
    result = await _act(fn, "determine", **_fields(**over))
    assert result["success"] is True, result
    return result


def _plant(tmp_path: Path, decider: str, **extra) -> str:
    """Write a determination another writer made (the user's, a gate's)."""
    did = "d-" + {"user": "aaaa", "gate": "bbbb"}[decider] + "00000000"
    directory = _state(tmp_path) / "determinations"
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
    result = await _determine(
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
    det = _record(tmp, "determinations", did)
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
    result = await _determine(fn, citations=[VERIFY_ROW])

    det = _record(tmp, "determinations", result["determination_id"])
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
    result = await _determine(fn)

    det = _record(tmp, "determinations", result["determination_id"])
    assert (det["workflow"], det["phase"]) == ("refine", "4")


async def test_determine_writes_the_pointer_row_after_the_determination(tool):
    fn, tmp = tool
    result = await _determine(fn)

    rows = _rows(tmp)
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
    result = await _determine(fn)
    det = _record(tmp, "determinations", result["determination_id"])
    assert det["rationale"] == "not given"


@pytest.mark.parametrize("key", ["rationale", "open_discrepancy"])
async def test_a_non_text_rationale_or_discrepancy_is_refused(tool, key):
    fn, tmp = tool
    result = await _act(fn, "determine", **_fields(**{key: 3}))
    assert result["success"] is False
    assert key in result["message"]
    assert _determinations(tmp) == []


async def test_determine_keeps_the_open_discrepancy(tool):
    fn, tmp = tool
    result = await _determine(fn, open_discrepancy="§4.1 and §6.1 disagree")
    det = _record(tmp, "determinations", result["determination_id"])
    assert det["open_discrepancy"] == "§4.1 and §6.1 disagree"


async def test_determine_without_a_subject_writes_a_null_subject(tool):
    fn, tmp = tool
    result = await _determine(fn, subject=None)
    det = _record(tmp, "determinations", result["determination_id"])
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
    result = await _act(fn, "determine", **_fields(decider=decider))
    assert result["success"] is False
    assert names in result["message"]
    assert _determinations(tmp) == []
    assert _rows(tmp) == []


async def test_determine_made_for_the_user_is_refused(tool):
    fn, tmp = tool
    result = await _act(fn, "determine", **_fields(by="user", record_id="0123456789ab"))
    assert result["success"] is False
    assert "determine refused" in result["message"]
    assert "question recorder" in result["message"]
    assert _determinations(tmp) == []


@pytest.mark.parametrize("missing", ["question", "answer", "summary"])
async def test_determine_needs_its_text_fields(tool, missing):
    fn, tmp = tool
    fields = _fields()
    del fields[missing]
    result = await _act(fn, "determine", **fields)
    assert result["success"] is False
    assert missing in result["message"]
    assert _determinations(tmp) == []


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
    result = await _act(fn, "determine", **_fields(decider="tool", citations=citations))
    assert result["success"] is False
    assert "journal_row" in result["message"]
    assert "preserved_output" in result["message"]
    assert _determinations(tmp) == []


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
    result = await _determine(fn, decider="tool", citations=[settling])
    det = _record(tmp, "determinations", result["determination_id"])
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
    result = await _act(fn, "determine", **_fields(citations=[citation]))
    assert result["success"] is False
    assert "determine refused" in result["message"]
    assert "citation" in result["message"]
    assert _determinations(tmp) == []


async def test_a_citation_keeps_its_note(tool):
    fn, tmp = tool
    cited = {
        "kind": "file",
        "pointer": {"path": "bgp/x.ivy", "commit": "abc", "lines": "3-9"},
        "note": "the marker check",
    }
    result = await _determine(fn, citations=[cited])
    (citation,) = _record(tmp, "determinations", result["determination_id"])[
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
    result = await _act(fn, "determine", **_fields(alternatives=alternatives))
    assert result["success"] is False
    assert "determine refused" in result["message"]
    assert "alternative" in result["message"]
    assert _determinations(tmp) == []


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
    result = await _act(fn, "determine", **_fields(subject=subject))
    assert result["success"] is False
    assert "subject" in result["message"]
    assert _determinations(tmp) == []


# ---------------------------------------------------------------------------
# The source version stamp
# ---------------------------------------------------------------------------


async def test_the_source_stamp_names_the_subjects_commit_and_path(tool):
    fn, tmp = tool
    head = _repo_with(tmp, "protocol-testing/bgp/bgp_stack/hdr.ivy")
    subject = {**TAG, "file": "protocol-testing/bgp/bgp_stack/hdr.ivy"}
    result = await _determine(fn, subject=subject)

    stamp = _record(tmp, "determinations", result["determination_id"])["source_stamp"]
    assert stamp == {
        "commit": head,
        "path": "protocol-testing/bgp/bgp_stack/hdr.ivy",
        "dirty": False,
    }


async def test_the_source_stamp_marks_a_changed_file_dirty(tool):
    fn, tmp = tool
    _repo_with(tmp, "protocol-testing/bgp/hdr.ivy")
    (tmp / "protocol-testing/bgp/hdr.ivy").write_text("#lang ivy1.7\n# edited\n")
    result = await _determine(
        fn, subject={**TAG, "file": "protocol-testing/bgp/hdr.ivy"}
    )
    stamp = _record(tmp, "determinations", result["determination_id"])["source_stamp"]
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
    result = await _determine(fn, subject=subject)
    stamp = _record(tmp, "determinations", result["determination_id"])["source_stamp"]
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
    result = await _determine(
        fn, subject={"kind": "plugin_topic", "value": "the record action"}
    )
    stamp = _record(tmp, "determinations", result["determination_id"])["source_stamp"]
    assert stamp == {"commit": head, "path": "plugins/p", "dirty": False}


SNAP_SHA = "dd29f8029f3058e83b1d94ac6b701e7cc936ab27"


def _snapshot_in_a_repository(tmp_path: Path, manifest: str) -> Path:
    """A session snapshot under an enclosing repository, as the launcher lays it out.

    The snapshot is an export, not a checkout: ``git`` run in it answers for the repository
    around it.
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
    result = await _determine(
        fn, subject={"kind": "plugin_topic", "value": "the record action"}
    )
    stamp = _record(tmp, "determinations", result["determination_id"])["source_stamp"]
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
    result = await _determine(fn, subject={"kind": "plugin_topic", "value": "x"})
    stamp = _record(tmp, "determinations", result["determination_id"])["source_stamp"]
    assert stamp == {"commit": None, "path": None, "dirty": None}
    assert any(".session-snapshot.json" in w for w in result["warnings"])


async def test_an_absent_file_in_a_repository_is_not_stamped(tool):
    fn, tmp = tool
    _repo_with(tmp, "protocol-testing/bgp/hdr.ivy")
    result = await _determine(
        fn, subject={**TAG, "file": "protocol-testing/bgp/gone.ivy"}
    )
    stamp = _record(tmp, "determinations", result["determination_id"])["source_stamp"]
    assert stamp == {"commit": None, "path": None, "dirty": None}
    assert any("gone.ivy" in w for w in result["warnings"])


async def test_a_plugin_topic_without_a_plugin_root_is_null(tool, monkeypatch):
    fn, tmp = tool
    monkeypatch.delenv("CLAUDE_PLUGIN_ROOT", raising=False)
    result = await _determine(fn, subject={"kind": "plugin_topic", "value": "x"})
    stamp = _record(tmp, "determinations", result["determination_id"])["source_stamp"]
    assert stamp == {"commit": None, "path": None, "dirty": None}
    assert any("plugin root" in w for w in result["warnings"])


# ---------------------------------------------------------------------------
# Gap tickets
# ---------------------------------------------------------------------------


async def test_each_gap_opens_a_question_ticket(tool):
    fn, tmp = tool
    result = await _determine(fn, gaps=["Is the length checked?", "Who sends it?"])

    did = result["determination_id"]
    tids = result["gap_ticket_ids"]
    assert len(tids) == 2
    for tid, text in zip(tids, ["Is the length checked?", "Who sends it?"]):
        ticket = _record(tmp, "tickets", tid)
        assert ticket["kind"] == "question"
        assert ticket["text"] == text
        assert ticket["opened_by"] == "determination_writer"
        assert ticket["opened_at"] == result["at"]
        assert ticket["opener"] == {"kind": "determination", "home": "bgp", "id": did}
        assert ticket["subject"] == TAG
        assert "claim" not in ticket and "close" not in ticket
    opened = [r for r in _rows(tmp) if r["type"] == "ticket_opened"]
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
    assert set(result["journal_event_ids"]) == {r["event_id"] for r in _rows(tmp)}


@pytest.mark.parametrize("gaps", [["", "x"], "one gap", [3]])
async def test_malformed_gaps_are_refused(tool, gaps):
    fn, tmp = tool
    result = await _act(fn, "determine", **_fields(gaps=gaps))
    assert result["success"] is False
    assert "determine refused" in result["message"]
    assert "gap" in result["message"]
    assert _determinations(tmp) == []


# ---------------------------------------------------------------------------
# Supersession
# ---------------------------------------------------------------------------


async def test_a_supersession_writes_the_new_determination_and_marks_each_head(tool):
    fn, tmp = tool
    first = await _determine(fn)
    second = await _determine(fn, answer="All zeros", summary="zeros after all")
    third = await _determine(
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
        det = _record(tmp, "determinations", old)
        (entry,) = det["history"]
        assert entry["kind"] == "supersession"
        assert entry["superseded_by"] == new
        assert entry["at"] == third["at"]
        assert entry["by"] is None
        assert entry["reason"] == "merged"
        assert det["answer"] in ("All ones", "All zeros")
    assert _record(tmp, "determinations", new)["history"] == []
    pointer = [r for r in _rows(tmp) if r["type"] == "decision"][-1]
    assert pointer["payload"]["determination_id"] == new


async def test_a_superseded_determination_is_not_a_head(tool):
    fn, tmp = tool
    first = await _determine(fn)
    await _determine(fn, supersedes=[first["determination_id"]])
    before = _determinations(tmp)

    result = await _act(
        fn, "determine", **_fields(supersedes=[first["determination_id"]])
    )
    assert result["success"] is False
    assert "head" in result["message"]
    assert _determinations(tmp) == before


async def test_a_withdrawn_determination_is_a_head(tool):
    fn, tmp = tool
    first = await _determine(fn)
    await _act(fn, "withdraw", determination_id=first["determination_id"])
    result = await _determine(fn, supersedes=[first["determination_id"]])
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
        target = _plant(tmp, target_decider, **extra)
    else:
        target = (await _determine(fn, decider=target_decider, citations=[VERIFY_ROW]))[
            "determination_id"
        ]
    before = _determinations(tmp)

    result = await _act(
        fn,
        "determine",
        **_fields(decider=new_decider, citations=[VERIFY_ROW], supersedes=[target]),
    )
    assert result["success"] is False
    assert "may not supersede" in result["message"]
    assert _determinations(tmp) == before


async def test_the_model_may_supersede_an_answer_the_user_typed(tool):
    fn, tmp = tool
    target = _plant(tmp, "user", own_answer="decide it later yourself")
    result = await _determine(fn, supersedes=[target])
    (entry,) = _record(tmp, "determinations", target)["history"]
    assert entry["superseded_by"] == result["determination_id"]


async def test_a_cross_home_target_is_refused(tool):
    fn, tmp = tool
    other = await _act(fn, "determine", protocol="quic", **_fields())
    result = await _act(
        fn,
        "determine",
        **_fields(supersedes=[{"home": "quic", "id": other["determination_id"]}]),
    )
    assert result["success"] is False
    assert "another home" in result["message"]
    assert _determinations(tmp) == []


@pytest.mark.parametrize("named", [[], "twice"])
async def test_an_empty_or_repeated_supersedes_is_refused(tool, named):
    fn, tmp = tool
    first = (await _determine(fn))["determination_id"]
    supersedes = [first, first] if named == "twice" else named
    before = _determinations(tmp)
    result = await _act(fn, "determine", **_fields(supersedes=supersedes))
    assert result["success"] is False
    assert "supersedes" in result["message"]
    assert _determinations(tmp) == before
    assert _record(tmp, "determinations", first)["history"] == []


async def test_an_unknown_target_is_refused_and_nothing_is_written(tool):
    fn, tmp = tool
    result = await _act(fn, "determine", **_fields(supersedes=["d-0123456789ab"]))
    assert result["success"] is False
    assert "d-0123456789ab" in result["message"]
    assert _determinations(tmp) == []
    assert _rows(tmp) == []


# ---------------------------------------------------------------------------
# Withdrawal
# ---------------------------------------------------------------------------


async def test_a_withdrawal_records_its_entry_and_opens_a_question_ticket(tool):
    fn, tmp = tool
    first = await _determine(fn)
    rows_before = len(_rows(tmp))
    did = first["determination_id"]

    result = await _act(fn, "withdraw", determination_id=did, reason="wrong RFC")
    assert result["success"] is True, result
    assert result["record_id"] == did == result["determination_id"]
    (entry,) = _record(tmp, "determinations", did)["history"]
    assert entry == {
        "kind": "withdrawal",
        "at": result["at"],
        "by": None,
        "reason": "wrong RFC",
    }
    tid = result["question_ticket_id"]
    ticket = _record(tmp, "tickets", tid)
    assert ticket["kind"] == "question"
    assert ticket["text"] == first_question()
    assert ticket["opener"] == {"kind": "determination", "home": "bgp", "id": did}
    assert ticket["subject"] == TAG
    assert ticket["opened_by"] == "withdrawal_writer"
    new_rows = _rows(tmp)[rows_before:]
    assert [r["type"] for r in new_rows] == ["ticket_opened"]
    assert new_rows[0]["payload"]["by"] == "withdrawal_writer"
    assert "reopened" not in new_rows[0]["payload"]


def first_question() -> str:
    return _fields()["question"]


async def test_a_withdrawal_reopens_the_question_ticket_its_close_cited(tool):
    fn, tmp = tool
    first = await _determine(fn)
    did = first["determination_id"]
    opened = await _act(fn, "open_ticket", kind="question", text="Which marker?")
    tid = opened["ticket_id"]
    await _act(fn, "claim", ticket_id=tid)
    await _act(fn, "close", ticket_id=tid, word="done", cites=[did])

    result = await _act(fn, "withdraw", determination_id=did)
    assert result["question_ticket_id"] == tid
    ticket = _record(tmp, "tickets", tid)
    assert "close" not in ticket and "claim" not in ticket
    entry = ticket["history"][-1]
    assert entry["kind"] == "reopen"
    assert entry["at"] == result["at"] and entry["by"] is None
    assert entry["displaced"]["close"]["word"] == "done"
    row = _rows(tmp)[-1]
    assert row["type"] == "ticket_opened"
    assert row["payload"] == {
        "ticket_id": tid,
        "home": "bgp",
        "kind": "question",
        "effort_id": None,
        "by": "withdrawal_writer",
        "reopened": True,
    }
    assert len(list((_state(tmp) / "tickets").iterdir())) == 1


async def test_a_withdrawal_writes_no_pointer_row(tool):
    fn, tmp = tool
    first = await _determine(fn)
    await _act(fn, "withdraw", determination_id=first["determination_id"])
    assert [r["type"] for r in _rows(tmp)].count("decision") == 1


async def test_a_withdrawal_defaults_its_reason(tool):
    fn, tmp = tool
    first = await _determine(fn)
    await _act(fn, "withdraw", determination_id=first["determination_id"])
    entry = _record(tmp, "determinations", first["determination_id"])["history"][0]
    assert entry["reason"] == "not given"


@pytest.mark.parametrize("decider", ["tool", "user", "gate"])
async def test_the_record_action_withdraws_only_the_models_determination(tool, decider):
    fn, tmp = tool
    if decider == "tool":
        target = (await _determine(fn, decider="tool", citations=[VERIFY_ROW]))[
            "determination_id"
        ]
    else:
        target = _plant(tmp, decider)
    result = await _act(fn, "withdraw", determination_id=target)
    assert result["success"] is False
    assert "may not withdraw" in result["message"]
    assert _record(tmp, "determinations", target)["history"] == []


async def test_a_second_withdrawal_is_refused(tool):
    fn, tmp = tool
    did = (await _determine(fn))["determination_id"]
    await _act(fn, "withdraw", determination_id=did)
    result = await _act(fn, "withdraw", determination_id=did)
    assert result["success"] is False
    assert "withdrawn" in result["message"]
    assert len(_record(tmp, "determinations", did)["history"]) == 1


async def test_a_superseded_determination_is_not_withdrawn(tool):
    fn, tmp = tool
    did = (await _determine(fn))["determination_id"]
    await _determine(fn, supersedes=[did])
    result = await _act(fn, "withdraw", determination_id=did)
    assert result["success"] is False
    assert "superseded" in result["message"]


# ---------------------------------------------------------------------------
# Correction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("decider", ["model", "tool"])
async def test_a_correction_replaces_the_subject_and_keeps_the_old_one(tool, decider):
    fn, tmp = tool
    did = (await _determine(fn, decider=decider, citations=[VERIFY_ROW]))[
        "determination_id"
    ]
    stamp_before = _record(tmp, "determinations", did)["source_stamp"]
    rows_before = _rows(tmp)
    new_subject = {"kind": "requirement_tag", "value": "rfc4271:4.1:length"}

    result = await _act(
        fn, "correct", determination_id=did, subject=new_subject, reason="typo"
    )
    assert result["success"] is True, result
    assert result["record_id"] == did
    det = _record(tmp, "determinations", did)
    assert det["subject"] == new_subject
    assert det["history"] == [
        {
            "kind": "correction",
            "at": result["at"],
            "by": None,
            "reason": "typo",
            "displaced": TAG,
        }
    ]
    assert det["source_stamp"] == stamp_before
    assert _rows(tmp) == rows_before


@pytest.mark.parametrize("decider", ["user", "gate"])
async def test_a_correction_of_a_user_or_gate_determination_is_refused(tool, decider):
    fn, tmp = tool
    target = _plant(tmp, decider)
    result = await _act(
        fn, "correct", determination_id=target, subject={**TAG, "value": "x"}
    )
    assert result["success"] is False
    assert "may not correct" in result["message"]
    assert _record(tmp, "determinations", target)["subject"] == TAG


@pytest.mark.parametrize("subject", [None, {"kind": "rfc", "value": "x"}])
async def test_a_correction_needs_a_well_formed_subject(tool, subject):
    fn, tmp = tool
    did = (await _determine(fn))["determination_id"]
    result = await _act(fn, "correct", determination_id=did, subject=subject)
    assert result["success"] is False
    assert "subject" in result["message"]
    assert _record(tmp, "determinations", did)["history"] == []


async def test_an_amendment_of_an_unknown_determination_is_refused(tool):
    fn, tmp = tool
    for act in ("withdraw", "correct"):
        result = await _act(fn, act, determination_id="d-0123456789ab", subject=TAG)
        assert result["success"] is False
        assert "d-0123456789ab" in result["message"]
