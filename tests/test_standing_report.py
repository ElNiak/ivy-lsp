"""Tests for the Standing report: ``ivy_workflow_state(action="standing")``.

For one home, optionally narrowed to one effort, the report says what is still
undecided, what is still to do, and who decided the rest. It is derived afresh
on every call and never kept, and it never writes.
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ivy_lsp.mcp.tools import record_reader as rr
from ivy_lsp.mcp.tools import standing_report
from tests import record_fixtures as fx
from tests.helpers.access_denied import CLOSED_STORES
from tests.helpers.broken_folder import BROKEN_FOLDERS, broken_folder
from tests.helpers.workflow_state_tool import MockToolContext

_FOOTER = (
    "Cannot see: questions asked without a framing · determinations refused for "
    "naming no home · questions dismissed in a session that ended without its end "
    "hook · rulings and gate verdicts from before the record began"
)


@pytest.fixture
def tool(record_tool):
    """The workflow-state handler and its workspace root, under a short name."""
    return record_tool


async def _standing(fn, protocol="bgp", **kw):
    result = await fn(action="standing", protocol=protocol, **kw)
    assert result.get("success") is True, result
    return result


def _lines(result) -> list[str]:
    return result["report"].splitlines()


def _line_with(result, needle: str) -> str:
    found = [line for line in _lines(result) if needle in line]
    assert len(found) == 1, (needle, result["report"])
    return found[0]


# ---------------------------------------------------------------------------
# Shape
# ---------------------------------------------------------------------------


async def test_an_empty_home_reports_three_empty_sections_and_the_footer(tool):
    fn, _ = tool
    result = await _standing(fn)
    lines = _lines(result)
    assert lines[0] == "Standing report — home bgp (no effort filter)"
    assert any(
        line.startswith("Still undecided — 0 question tickets") for line in lines
    )
    assert any(line.startswith("Still to do — 0 work tickets") for line in lines)
    assert any(
        line.startswith("Who decided the rest — 0 current heads") for line in lines
    )
    assert _FOOTER in " ".join(line.strip() for line in lines)
    assert lines[-1] == "Store: 0 bytes in this home"
    assert result["left_out"] == {}


async def test_the_result_names_no_act_and_writes_nothing(tool):
    fn, root = tool
    fx.ticket(root, "t-000000000001")
    before = sorted(p.relative_to(root) for p in root.rglob("*"))
    result = await _standing(fn)
    assert "act" not in result and "record_id" not in result
    assert sorted(p.relative_to(root) for p in root.rglob("*")) == before


async def test_a_protocol_naming_no_home_is_refused(tool):
    fn, _ = tool
    result = await fn(action="standing", protocol="nosuch")
    assert result.get("success") is not True
    assert "nosuch" in result["message"]


async def test_an_unreadable_record_is_counted_and_warned(tool):
    fn, root = tool
    fx.ticket(root, "t-000000000001")
    (fx.state(root) / "tickets" / "t-000000000002.yaml").write_text("[bad\n")
    result = await _standing(fn)
    assert result["counts"]["unreadable"] == 1
    assert any("t-000000000002" in w for w in result["warnings"])


@BROKEN_FOLDERS
async def test_a_report_names_what_stands_in_the_state_folders_place(
    tool, shape, fault, remedy
):
    fn, root = tool
    broken_folder(fx.state(root), shape)
    result = await fn(action="standing", protocol="bgp")
    assert result["success"] is False, result
    assert result["message"] == (
        f"{fx.state(root)} {fault}, so nothing in the home of protocol 'bgp' can be "
        f"read. {remedy}."
    )


async def test_a_broken_state_folder_is_named_before_an_unknown_effort(tool):
    fn, root = tool
    broken_folder(fx.state(root), "a file")
    result = await fn(action="standing", protocol="bgp", effort_id="e-0000000000ff")
    assert result["success"] is False, result
    assert result["message"].startswith(f"{fx.state(root)} is not a folder, ")


async def test_an_unreadable_record_folder_is_not_counted_as_one_record(tool):
    fn, root = tool
    fx.ticket(root, "t-000000000001")
    (fx.state(root) / "tickets" / "t-000000000002.yaml").write_text("[bad\n")
    for folder in ("efforts", "determinations"):
        (fx.state(root) / folder).symlink_to(root / "gone")
    counts = (await _standing(fn))["counts"]
    assert (counts["unreadable"], counts["unreadable_folders"]) == (1, 2)


@pytest.mark.parametrize("action", ["standing", "dossier"])
@pytest.mark.parametrize("unreadable", ["folder", "effort"])
async def test_a_report_on_an_effort_it_cannot_read_says_so(tool, action, unreadable):
    fn, root = tool
    eid = "e-000000000001"
    efforts = fx.state(root) / "efforts"
    if unreadable == "folder":
        efforts.parent.mkdir()
        efforts.symlink_to(root / "gone")
        reason = (
            f"every effort: unreadable: {efforts} is a link that leads nowhere. "
            "Repair or remove the link."
        )
    else:
        fx.effort(root, "e-000000000002")
        (efforts / f"{eid}.yaml").write_text("- not a mapping\n")
        reason = f"effort {eid}: unreadable: not a mapping"
    result = await fn(action=action, protocol="bgp", effort_id=eid)
    assert result["success"] is False
    assert result["message"].startswith(
        f"effort '{eid}' of home 'bgp' cannot be read; {reason}"
    )


@pytest.mark.parametrize("action", ["standing", "dossier"])
async def test_a_report_on_an_effort_the_home_does_not_hold_says_so(tool, action):
    fn, root = tool
    fx.effort(root, "e-000000000001")
    (fx.state(root) / "efforts" / "e-000000000002.yaml").write_text("[bad\n")
    (fx.state(root) / "tickets").symlink_to(root / "gone")
    result = await fn(action=action, protocol="bgp", effort_id="e-0000000000ff")
    assert result["message"] == (
        "no effort 'e-0000000000ff' in home 'bgp'. 'effort_id' takes the id of an "
        "effort that home holds."
    )
    assert result["outcome"]["reason"] == "invalid_argument"


# ---------------------------------------------------------------------------
# Still undecided, still to do
# ---------------------------------------------------------------------------


async def test_ticket_sections_count_and_mark_standing(tool):
    fn, root = tool
    fx.ticket(root, "t-000000000001", kind="question", text="which reading?")
    fx.ticket(
        root,
        "t-000000000002",
        kind="research",
        text="what does X do?",
        claim={"session_id": "s", "at": "2026-10-01T10:00:00+00:00"},
    )
    fx.ticket(
        root,
        "t-000000000003",
        kind="work",
        text="finding 11",
        blockers=[{"home": "bgp", "id": "t-000000000004"}],
    )
    fx.ticket(root, "t-000000000004", kind="work", text="teardown")
    fx.ticket(
        root, "t-000000000005", kind="work", text="done already", close=fx.close()
    )
    fx.ticket(root, "t-000000000006", kind="question", text="settled", close=fx.close())
    result = await _standing(fn)
    counts = result["counts"]
    assert counts["undecided"] == {
        "question": 1,
        "research": 1,
        "frontier": 1,
        "fog": 0,
    }
    assert counts["to_do"] == {"work": 2, "frontier": 1, "blocked": 1}
    assert "open · frontier" in _line_with(result, "which reading?")
    assert "claimed" in _line_with(result, "what does X do?")
    assert "work  blocked by bgp/t-000000000004 (open)  finding 11" in _line_with(
        result, "finding 11"
    )
    assert "done already" not in result["report"]
    assert "settled" not in result["report"]


def test_a_claim_shows_its_age(tool):
    _, root = tool
    fx.ticket(
        root,
        "t-000000000001",
        text="held",
        claim={"session_id": "s", "at": "2026-10-01T10:00:00+00:00"},
    )
    record = rr.read_home(MockToolContext(root=str(root)), "bgp")
    report = standing_report.render(
        record, now=datetime(2026, 10, 3, 12, tzinfo=timezone.utc)
    )
    assert "claimed 2d" in _line_with({"report": report.text}, "held")
    later = standing_report.render(
        record, now=datetime(2026, 10, 1, 13, 30, tzinfo=timezone.utc)
    )
    assert "claimed 3h" in _line_with({"report": later.text}, "held")


async def test_a_deferred_work_ticket_shows_its_date(tool):
    fn, root = tool
    fx.ticket(
        root,
        "t-000000000001",
        text="later",
        deferral={"on": "2026-10-05", "citations": []},
    )
    assert "deferred 2026-10-05" in _line_with(await _standing(fn), "later")


async def test_a_blocker_in_another_home_shows_its_standing_only(tool):
    fn, root = tool
    fx.ticket(root, "t-0000000000a1", home="quic", text="quic work")
    fx.ticket(
        root,
        "t-000000000001",
        text="waits on quic",
        blockers=[{"home": "quic", "id": "t-0000000000a1"}],
    )
    result = await _standing(fn)
    assert "blocked by quic/t-0000000000a1 (open)" in _line_with(
        result, "waits on quic"
    )
    assert "quic work" not in result["report"]


async def test_tickets_group_under_their_effort_and_loose(tool):
    fn, root = tool
    fx.effort(root, "e-000000000001", goal="collision handling", fog="topology?")
    fx.ticket(root, "t-000000000001", text="in the effort", effort="e-000000000001")
    fx.ticket(root, "t-000000000002", text="on its own")
    lines = _lines(await _standing(fn))
    effort_line = lines.index(
        next(
            line
            for line in lines
            if "effort e-000000000001 — collision handling" in line
        )
    )
    loose_line = lines.index("  loose")
    assert effort_line < lines.index(next(x for x in lines if "in the effort" in x))
    assert loose_line < lines.index(next(x for x in lines if "on its own" in x))


async def test_an_open_efforts_fog_is_still_undecided(tool):
    fn, root = tool
    fx.effort(root, "e-000000000001", goal="g", fog="the topology is unclear")
    result = await _standing(fn)
    assert result["counts"]["undecided"]["fog"] == 1
    assert "fog: the topology is unclear" in result["report"]


# ---------------------------------------------------------------------------
# Who decided the rest
# ---------------------------------------------------------------------------


async def test_current_answers_are_counted_by_decider_and_contribution(tool):
    fn, root = tool
    alts = [{"text": "3-speaker", "recommended": True}, {"text": "2-speaker"}]
    tag = fx.tag_subject("rfc4271:6.8")
    fx.determination(
        root,
        "d-000000000001",
        decider="user",
        subject=tag,
        answer="2-speaker",
        alternatives=alts,
        history=[fx.superseded_by("d-000000000002")],
    )
    fx.determination(
        root,
        "d-000000000002",
        decider="user",
        subject=tag,
        answer="3-speaker",
        alternatives=alts,
        timestamp="2026-10-02T10:00:00+00:00",
    )
    fx.determination(
        root,
        "d-000000000003",
        decider="model",
        subject=fx.tag_subject("rfc4271:4.2"),
        answer="hold timer 90",
        history=[fx.withdrawal()],
    )
    result = await _standing(fn)
    decided = result["counts"]["decided"]
    assert decided["heads"] == 1 and decided["subjects"] == 1
    assert decided["by_decider"] == {"user": 1}
    assert decided["by_contribution"] == {"human-ratified": 1}
    line = _line_with(result, "d-000000000002")
    assert "3-speaker" in line and "user" in line and "human-ratified" in line
    assert "2nd answer" in line and "2026-10-02" in line
    assert "d-000000000001" not in result["report"]
    assert "hold timer 90" not in result["report"]


async def test_two_current_answers_on_one_subject_get_the_pairs_prompt(tool):
    fn, root = tool
    tag = fx.tag_subject("rfc4271:6.8")
    fx.determination(root, "d-000000000001", subject=tag, answer="topology")
    fx.determination(root, "d-000000000002", subject=tag, answer="clause scope")
    result = await _standing(fn)
    assert (
        "2 current answers on this subject; check that none answers the same "
        "question twice" in _line_with(result, "rfc4271:6.8")
    )


async def test_gates_show_the_latest_per_subject_and_gate_with_earlier_count(tool):
    fn, root = tool
    subject = fx.file_subject("bgp_stack/bgp_fsm.ivy")
    for n, ts in enumerate(
        ["2026-10-01T10:00:00+00:00", "2026-10-02T10:00:00+00:00"], 1
    ):
        fx.determination(
            root,
            f"d-00000000000{n}",
            decider="gate",
            subject=subject,
            answer="UNSOUND" if n == 2 else "SOUND",
            timestamp=ts,
            citations=[fx.gate_verdict_citation("G2")],
        )
    fx.determination(
        root,
        "d-000000000003",
        decider="gate",
        subject=None,
        answer="SOUND",
        citations=[fx.gate_verdict_citation("G4")],
    )
    result = await _standing(fn)
    line = _line_with(result, "d-000000000002")
    assert "G2 UNSOUND" in line and "(1 earlier)" in line
    assert "d-000000000001" not in result["report"]
    none_line = _line_with(result, "d-000000000003")
    assert "G4 SOUND" in none_line and rr.OLDER_VERSION not in none_line
    assert result["counts"]["decided"]["by_decider"] == {"gate": 2}


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


async def test_a_gate_on_a_changed_file_reads_on_an_older_version(tool):
    fn, root = tool
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.org")
    _git(root, "config", "user.name", "t")
    rel = "protocol-testing/bgp/bgp_fsm.ivy"
    (root / rel).write_text("action a\n")
    _git(root, "add", rel)
    _git(root, "commit", "-q", "-m", "one")
    commit = _git(root, "rev-parse", "HEAD")
    fx.determination(
        root,
        "d-000000000001",
        decider="gate",
        subject=fx.file_subject(rel),
        answer="SOUND",
        source_stamp={"commit": commit, "path": rel, "dirty": False},
        citations=[fx.gate_verdict_citation("G2")],
    )
    assert rr.OLDER_VERSION not in _line_with(await _standing(fn), "d-000000000001")
    (root / rel).write_text("action b\n")
    assert rr.OLDER_VERSION in _line_with(await _standing(fn), "d-000000000001")


# ---------------------------------------------------------------------------
# Narrowed to an effort
# ---------------------------------------------------------------------------


async def test_an_effort_narrows_tickets_and_reaches_answers_through_its_closes(tool):
    fn, root = tool
    fx.effort(root, "e-000000000001", goal="collision handling", fog="topology?")
    fx.determination(root, "d-000000000001", answer="reached via close")
    fx.determination(root, "d-000000000002", answer="not reached")
    fx.ticket(
        root,
        "t-000000000001",
        kind="question",
        text="closed in effort",
        effort="e-000000000001",
        close=fx.close(cites=["d-000000000001"]),
    )
    fx.ticket(root, "t-000000000002", text="open in effort", effort="e-000000000001")
    fx.ticket(
        root,
        "t-000000000003",
        text="dropped",
        effort="e-000000000001",
        close=dict(fx.close(word="out of scope"), detail="past the destination"),
    )
    fx.ticket(root, "t-000000000004", text="outside the effort")
    result = await _standing(fn, effort_id="e-000000000001")
    report = result["report"]
    assert _lines(result)[0] == "Standing report — home bgp, effort e-000000000001"
    assert "Goal: collision handling" in report and "Fog: topology?" in report
    assert "Out of scope: t-000000000003 dropped — past the destination" in report
    assert "open in effort" in report and "outside the effort" not in report
    assert "reached via close" in report and "not reached" not in report


async def test_an_unknown_effort_is_refused(tool):
    fn, _ = tool
    result = await fn(action="standing", protocol="bgp", effort_id="e-0000000000ff")
    assert result.get("success") is not True
    assert "e-0000000000ff" in result["message"]


# ---------------------------------------------------------------------------
# Size
# ---------------------------------------------------------------------------


async def test_a_limit_says_how_many_lines_it_left_out_and_from_where(tool):
    fn, root = tool
    for n in range(1, 6):
        fx.ticket(
            root,
            f"t-00000000000{n}",
            text=f"work {n}",
            opened_at=f"2026-10-0{n}T10:00:00+00:00",
        )
    result = await _standing(fn, limit=2)
    assert result["left_out"] == {"to_do": 3}
    assert "work 1" in result["report"] and "work 3" not in result["report"]
    assert "3 lines left out of Still to do" in result["report"]
    assert result["counts"]["to_do"]["work"] == 5


async def test_a_limit_below_one_is_refused(tool):
    fn, _ = tool
    result = await fn(action="standing", protocol="bgp", limit=0)
    assert result.get("success") is not True


async def test_the_footer_states_the_stores_size(tool):
    fn, root = tool
    store = fx.state(root) / "preserved" / "tool_output"
    store.mkdir(parents=True)
    (store / ("a" * 64)).write_bytes(b"x" * 1234)
    assert _lines(await _standing(fn))[-1] == "Store: 1,234 bytes in this home"


@CLOSED_STORES
async def test_a_report_says_that_the_store_was_not_counted(
    tool, monkeypatch, deny, closed
):
    fn, root = tool
    folder = fx.state(root) / "preserved" / "ai_output"
    folder.mkdir(parents=True)
    (folder / ("a" * 64)).write_bytes(b"x" * 10)
    counted = await _standing(fn)
    deny(monkeypatch, fx.state(root) / closed)

    result = await _standing(fn)

    assert "Store: 10 bytes in this home" in _lines(counted)
    assert "warnings" not in counted
    why = (
        f"not counted, {fx.state(root) / closed} cannot be read or entered. "
        "Change its permissions."
    )
    assert _line_with(result, "Store: ") == f"Store: {why}"
    assert result["warnings"] == [f"store {why}"]
