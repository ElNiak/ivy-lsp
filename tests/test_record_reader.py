"""Tests for the one reader of a home's derived state.

The Standing report and the Derivation dossier read a home's records through
:mod:`ivy_lsp.mcp.tools.record_reader`, so the two views cannot disagree about
a ticket's standing, a determination's current answer or its Contribution.
Nothing it derives is stored.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ivy_lsp.mcp.tools import record_reader as rr
from tests import record_fixtures as fx


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for home in ("bgp", "quic"):
        (tmp_path / "protocol-testing" / home).mkdir(parents=True)
    return tmp_path


def _ctx(root: Path) -> SimpleNamespace:
    return SimpleNamespace(root=str(root), active_workspace=None)


def _read(root: Path, home: str = "bgp") -> rr.HomeRecord:
    return rr.read_home(_ctx(root), home)


# ---------------------------------------------------------------------------
# Reading a home
# ---------------------------------------------------------------------------


def test_read_home_takes_only_record_names(root):
    fx.ticket(root, "t-000000000001")
    tickets = fx.state(root) / "tickets"
    (tickets / ".t-000000000002.yaml.123.tmp").write_text("id: t-000000000002\n")
    (tickets / "notes.yaml").write_text("id: t-000000000003\n")
    record = _read(root)
    assert list(record.tickets) == ["t-000000000001"]
    assert record.unreadable == ()


def test_read_home_counts_an_unreadable_record_and_reads_the_rest(root):
    fx.ticket(root, "t-000000000001")
    (fx.state(root) / "tickets" / "t-000000000002.yaml").write_text("[unclosed\n")
    record = _read(root)
    assert list(record.tickets) == ["t-000000000001"]
    assert len(record.unreadable) == 1
    assert "t-000000000002" in record.unreadable[0]


def test_read_home_of_a_home_with_no_record(root):
    record = _read(root)
    assert (record.determinations, record.tickets, record.efforts) == ({}, {}, {})


def test_read_home_names_no_home_for_an_unknown_protocol(root):
    with pytest.raises(rr.NoHome):
        rr.read_home(_ctx(root), "nosuch")


# ---------------------------------------------------------------------------
# Contribution (derived by one table, never stored)
# ---------------------------------------------------------------------------

_ALTS = [{"text": "A", "recommended": True}, {"text": "B"}]


@pytest.mark.parametrize(
    "decider, answer, alternatives, extra, expected",
    [
        ("user", "my own words", _ALTS, {"own_answer": True}, "human-authored"),
        ("user", "B", _ALTS, {}, "human-chosen"),
        ("user", "A", [{"text": "A"}, {"text": "B"}], {}, "human-chosen"),
        ("user", "A", _ALTS, {}, "human-ratified"),
        ("user", "A, B", _ALTS, {}, "human-chosen"),
        ("model", "A", _ALTS, {}, "AI-settled"),
        ("gate", "SOUND", [], {}, "AI-settled"),
        ("tool", "PASS", [], {}, "tool-settled"),
    ],
)
def test_contribution_by_the_table(
    root, decider, answer, alternatives, extra, expected
):
    d = fx.determination(
        root,
        "d-000000000001",
        decider=decider,
        answer=answer,
        alternatives=alternatives,
        **extra,
    )
    assert rr.contribution(d) == expected


def test_contribution_of_an_unknown_decider_is_none(root):
    d = fx.determination(root, "d-000000000001", decider="oracle")
    assert rr.contribution(d) is None


# ---------------------------------------------------------------------------
# Current answers and chains
# ---------------------------------------------------------------------------


def test_a_superseded_or_withdrawn_determination_is_not_a_current_answer(root):
    fx.determination(
        root, "d-000000000001", history=[fx.superseded_by("d-000000000002")]
    )
    fx.determination(root, "d-000000000002")
    fx.determination(root, "d-000000000003", history=[fx.withdrawal()])
    record = _read(root)
    assert [d["id"] for d in rr.current_answers(record)] == ["d-000000000002"]


def test_chain_length_counts_the_supersessions_behind_a_head(root):
    fx.determination(
        root, "d-000000000001", history=[fx.superseded_by("d-000000000002")]
    )
    fx.determination(
        root, "d-000000000002", history=[fx.superseded_by("d-000000000003")]
    )
    fx.determination(root, "d-000000000003")
    fx.determination(root, "d-000000000004")
    record = _read(root)
    assert rr.chain_length(record, "d-000000000003") == 3
    assert rr.chain_length(record, "d-000000000004") == 1
    assert [d["id"] for d in rr.chain(record, "d-000000000003")] == [
        "d-000000000001",
        "d-000000000002",
        "d-000000000003",
    ]


def test_current_answers_leave_out_gate_determinations(root):
    fx.determination(
        root,
        "d-000000000001",
        decider="gate",
        citations=[fx.gate_verdict_citation("G2")],
    )
    assert rr.current_answers(_read(root)) == []


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


def test_gate_of_reads_the_cited_gate_verdict_row(root):
    d = fx.determination(
        root,
        "d-000000000001",
        decider="gate",
        question="Is x sound under G9 (made up)?",
        citations=[fx.gate_verdict_citation("G2")],
    )
    assert rr.gate_of(d) == "G2"


def test_gate_of_without_a_gate_verdict_citation_is_none(root):
    d = fx.determination(root, "d-000000000001", decider="gate")
    assert rr.gate_of(d) is None


def test_gate_lines_keep_the_latest_per_subject_and_gate(root):
    subject = fx.file_subject("bgp_stack/bgp_fsm.ivy")
    for n, (gate, ts) in enumerate(
        [
            ("G2", "2026-10-01T10:00:00+00:00"),
            ("G2", "2026-10-02T10:00:00+00:00"),
            ("G2", "2026-10-03T10:00:00+00:00"),
            ("G3", "2026-10-01T10:00:00+00:00"),
        ],
        start=1,
    ):
        fx.determination(
            root,
            f"d-00000000000{n}",
            decider="gate",
            subject=subject,
            timestamp=ts,
            citations=[fx.gate_verdict_citation(gate)],
        )
    lines = rr.gate_lines(_read(root))
    assert [(g.gate, g.latest["id"], g.earlier) for g in lines] == [
        ("G2", "d-000000000003", 2),
        ("G3", "d-000000000004", 0),
    ]


# ---------------------------------------------------------------------------
# Ticket standing, blockers and the frontier
# ---------------------------------------------------------------------------


def test_ticket_standing(root):
    fx.ticket(root, "t-000000000001", close=fx.close())
    fx.ticket(root, "t-000000000002", claim={"session_id": "s", "at": fx.T0})
    fx.ticket(
        root, "t-000000000003", blockers=[{"home": "bgp", "id": "t-000000000004"}]
    )
    fx.ticket(root, "t-000000000004")
    fx.ticket(
        root, "t-000000000005", blockers=[{"home": "bgp", "id": "t-000000000001"}]
    )
    record = _read(root)
    standing = {tid: rr.standing(record, tid) for tid in record.tickets}
    assert standing == {
        "t-000000000001": "closed",
        "t-000000000002": "claimed",
        "t-000000000003": "blocked",
        "t-000000000004": "open",
        "t-000000000005": "open",
    }
    assert rr.frontier(record) == ["t-000000000004", "t-000000000005"]


def test_an_efforts_frontier_holds_only_its_own_tickets(root):
    fx.effort(root, "e-000000000001")
    fx.ticket(root, "t-000000000001", effort="e-000000000001")
    fx.ticket(root, "t-000000000002")
    assert rr.frontier(_read(root), "e-000000000001") == ["t-000000000001"]


def test_a_blocker_in_another_home_is_read_for_its_standing(root):
    fx.ticket(root, "t-0000000000a1", home="quic", close=fx.close(home="quic"))
    fx.ticket(
        root, "t-000000000001", blockers=[{"home": "quic", "id": "t-0000000000a1"}]
    )
    fx.ticket(
        root, "t-000000000002", blockers=[{"home": "quic", "id": "t-0000000000a2"}]
    )
    record = _read(root)
    assert rr.standing(record, "t-000000000001") == "open"
    assert rr.standing(record, "t-000000000002") == "blocked"
    assert rr.blockers(record, "t-000000000002") == [
        ("quic", "t-0000000000a2", "unreadable")
    ]
    assert "t-0000000000a1" not in record.tickets


def test_a_deferred_work_ticket_carries_its_date(root):
    fx.ticket(root, "t-000000000001", deferral={"on": "2026-10-05", "citations": []})
    record = _read(root)
    assert rr.deferred_on(record.tickets["t-000000000001"]) == "2026-10-05"


# ---------------------------------------------------------------------------
# An effort's reach
# ---------------------------------------------------------------------------


def test_an_effort_reaches_determinations_through_its_question_tickets_closes(root):
    fx.effort(root, "e-000000000001")
    fx.determination(
        root, "d-000000000001", history=[fx.superseded_by("d-000000000002")]
    )
    fx.determination(root, "d-000000000002")
    fx.determination(root, "d-000000000003")
    fx.ticket(
        root,
        "t-000000000001",
        kind="question",
        effort="e-000000000001",
        close=fx.close(cites=["d-000000000001"]),
    )
    fx.ticket(
        root,
        "t-000000000002",
        kind="question",
        close=fx.close(cites=["d-000000000003"]),
    )
    record = _read(root)
    reached = rr.effort_answers(record, "e-000000000001")
    assert [d["id"] for d in reached] == ["d-000000000002"]


def test_an_effort_does_not_reach_a_same_id_determination_cited_in_another_home(root):
    fx.effort(root, "e-000000000001")
    fx.determination(root, "d-000000000001")
    fx.ticket(
        root,
        "t-000000000001",
        kind="question",
        effort="e-000000000001",
        close=fx.close(cites=["d-000000000001"], home="quic"),
    )
    assert rr.effort_heads(_read(root), "e-000000000001") == []


def test_effort_heads_keep_a_withdrawn_head_that_effort_answers_drop(root):
    fx.effort(root, "e-000000000001")
    fx.determination(root, "d-000000000001", history=[fx.withdrawal()])
    fx.ticket(
        root,
        "t-000000000001",
        kind="question",
        effort="e-000000000001",
        close=fx.close(cites=["d-000000000001"]),
    )
    record = _read(root)
    assert [d["id"] for d in rr.effort_heads(record, "e-000000000001")] == [
        "d-000000000001"
    ]
    assert rr.effort_answers(record, "e-000000000001") == []


def test_reopened_for_finds_a_reopened_and_an_opened_ticket(root):
    fx.determination(root, "d-000000000001", history=[fx.withdrawal()])
    fx.ticket(
        root,
        "t-000000000001",
        kind="question",
        history=[
            {
                "kind": "reopen",
                "at": fx.T0,
                "by": None,
                "reason": "withdrawn",
                "displaced": {"close": fx.close(cites=["d-000000000001"])},
            }
        ],
    )
    fx.ticket(
        root,
        "t-000000000002",
        kind="question",
        opened_by="withdrawal_writer",
        opener={"kind": "determination", "home": "bgp", "id": "d-000000000001"},
    )
    fx.ticket(root, "t-000000000003", kind="question")
    assert rr.reopened_for(_read(root), "d-000000000001") == [
        "t-000000000001",
        "t-000000000002",
    ]


# ---------------------------------------------------------------------------
# On an older version
# ---------------------------------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(root):
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.org")
    _git(root, "config", "user.name", "t")
    model = root / "protocol-testing" / "bgp" / "bgp_fsm.ivy"
    model.write_text("action a\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "one")
    return root, _git(root, "rev-parse", "HEAD"), model


def _stamped(root, commit, dirty=False, did="d-000000000001"):
    rel = "protocol-testing/bgp/bgp_fsm.ivy"
    return fx.determination(
        root,
        did,
        subject=fx.file_subject(rel),
        source_stamp={"commit": commit, "path": rel, "dirty": dirty},
    )


def test_version_mark_is_none_while_the_file_is_unchanged(repo):
    root, commit, _ = repo
    assert rr.version_mark(_ctx(root), _stamped(root, commit)) is None


def test_version_mark_reads_older_once_the_files_bytes_change(repo):
    root, commit, model = repo
    model.write_text("action b\n")
    assert rr.version_mark(_ctx(root), _stamped(root, commit)) == rr.OLDER_VERSION


def test_version_mark_ignores_a_commit_that_left_the_file_alone(repo):
    root, commit, _ = repo
    (root / "other.txt").write_text("x\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "two")
    assert rr.version_mark(_ctx(root), _stamped(root, commit)) is None


def test_version_mark_of_a_stamp_taken_dirty_is_not_compared(repo):
    root, commit, _ = repo
    stamp = _stamped(root, commit, dirty=True)
    assert rr.version_mark(_ctx(root), stamp) == rr.DIRTY_NOT_COMPARED


def test_version_mark_of_a_null_stamp_or_a_topic_is_none(repo):
    root, commit, _ = repo
    null = fx.determination(root, "d-000000000002", subject=fx.file_subject("x.ivy"))
    topic = fx.determination(
        root,
        "d-000000000003",
        subject={"kind": "plugin_topic", "value": "hooks"},
        source_stamp={"commit": commit, "path": ".", "dirty": False},
    )
    assert rr.version_mark(_ctx(root), null) is None
    assert rr.version_mark(_ctx(root), topic) is None


# ---------------------------------------------------------------------------
# The store's size
# ---------------------------------------------------------------------------


def test_store_size_sums_preserved_outputs_and_skips_temporaries(root):
    store = fx.state(root) / "preserved"
    (store / "tool_output").mkdir(parents=True)
    (store / "prompt").mkdir(parents=True)
    (store / "tool_output" / ("a" * 64)).write_bytes(b"x" * 10)
    (store / "prompt" / ("b" * 64)).write_bytes(b"y" * 5)
    (store / "prompt" / f".{'c' * 64}.42.tmp").write_bytes(b"z" * 100)
    assert rr.store_size(_read(root)) == 15
