"""Tests for the one reader of a home's derived state.

The Standing report and the Derivation dossier read a home's records through
:mod:`ivy_lsp.mcp.tools.record_reader`, so the two views cannot disagree about
a ticket's standing, a determination's current answer or its Contribution.
Nothing it derives is stored.
"""

from __future__ import annotations

import errno
import io
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ivy_lsp.infra.utils.closed_path import closed_fault
from ivy_lsp.infra.utils.serialization import dump_record, load_record
from ivy_lsp.mcp.tools import record_reader as rr
from tests import record_fixtures as fx
from tests.helpers.access_denied import deny_entering, deny_listing, deny_reading
from tests.helpers.broken_folder import broken_folder
from tests.helpers.unreadable_yaml import UNREADABLE_VALUES, kind_said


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


@UNREADABLE_VALUES
def test_read_home_counts_a_record_yaml_cannot_build(root, value):
    fx.ticket(root, "t-000000000001")
    path = fx.state(root) / "tickets" / "t-000000000002.yaml"
    path.write_bytes(b"text: " + value)
    record = _read(root)
    assert list(record.tickets) == ["t-000000000001"]
    [line] = record.unreadable
    said = kind_said(value)
    assert line.startswith(f"ticket t-000000000002: unreadable: {said}")


@pytest.mark.parametrize("held", [None, "t-000000000001", ["t-000000000002"]])
def test_read_home_leaves_out_a_record_that_is_not_the_one_its_name_says(root, held):
    """Every reader takes the id for granted, and one record without it ended them."""
    fx.ticket(root, "t-000000000001")
    fx.ticket(root, "t-000000000002")
    path = fx.state(root) / "tickets" / "t-000000000002.yaml"
    record = yaml.safe_load(path.read_text())
    record["id"] = held
    path.write_text(yaml.safe_dump(record))

    read = _read(root)

    assert list(read.tickets) == ["t-000000000001"]
    assert read.unreadable == (
        "ticket t-000000000002: unreadable: its 'id' is missing or is not the one in "
        "the file's name",
    )


@pytest.mark.parametrize("name", ["question", "answer", "rationale"])
@pytest.mark.parametrize("held", [["a"], {"a": "b"}, 7, True])
def test_read_home_leaves_out_a_record_whose_texts_are_none(root, name, held):
    """The dossier and the standing report cut and print them as texts."""
    fx.determination(root, "d-000000000001")
    fx.determination(root, "d-000000000002", **{name: held})

    read = _read(root)

    assert list(read.determinations) == ["d-000000000001"]
    assert read.unreadable == (
        f"determination d-000000000002: unreadable: its {name!r} is not text",
    )


def test_read_home_takes_a_record_without_an_answer_or_a_rationale(root):
    fx.determination(root, "d-000000000001", answer=None, rationale=None)

    assert list(_read(root).determinations) == ["d-000000000001"]


#: 300 bytes that a dossier would print as ten million lines.
_BOMB = "a: &a [x, x, x, x, x, x, x, x, x, x]\n" + "".join(
    f"{name}: &{name} [{', '.join([f'*{before}'] * 10)}]\n"
    for before, name in zip("abcdef", "bcdefg", strict=True)
)


def test_read_home_leaves_out_a_record_with_an_alias(root):
    fx.ticket(root, "t-000000000001")
    path = fx.state(root) / "tickets" / "t-000000000002.yaml"
    path.write_text("id: t-000000000002\ntext: small\n" + _BOMB)

    read = _read(root)

    assert list(read.tickets) == ["t-000000000001"]
    [line] = read.unreadable
    assert "it has a YAML alias (*name), which a record may not hold" in line


def test_what_a_record_is_written_with_can_be_read_back():
    """One object in two places of a record would be written as an alias."""
    citation = {"kind": "file", "pointer": {"path": "a.ivy"}}
    record = {"id": "t-000000000001", "citations": [citation, citation]}
    text = io.StringIO()

    dump_record(record, text)

    assert load_record(io.StringIO(text.getvalue())) == record


def test_read_home_names_a_record_it_may_not_read_and_its_remedy(root, monkeypatch):
    fx.ticket(root, "t-000000000001")
    fx.ticket(root, "t-000000000002")
    path = fx.state(root) / "tickets" / "t-000000000002.yaml"
    deny_reading(monkeypatch, path)
    record = _read(root)
    assert list(record.tickets) == ["t-000000000001"]
    assert record.unreadable == (
        f"ticket t-000000000002: unreadable: {path} cannot be read or entered. "
        "Change its permissions.",
    )


@pytest.mark.parametrize("tickets", ["a link to nothing", "a file"])
def test_read_home_names_a_record_folder_it_cannot_read(root, tickets):
    fx.effort(root, "e-000000000001")
    folder = fx.state(root) / "tickets"
    if tickets == "a file":
        folder.write_text("")
    else:
        folder.symlink_to(root / "gone")
    record = _read(root)
    assert (record.tickets, list(record.efforts)) == ({}, ["e-000000000001"])
    what = {
        "a link to nothing": "is a link that leads nowhere. Repair or remove the link.",
        "a file": "is not a folder. Move or remove it.",
    }[tickets]
    assert record.unreadable == (f"every ticket: unreadable: {folder} {what}",)


def test_read_home_names_a_record_folder_it_may_not_list(root, monkeypatch):
    fx.ticket(root, "t-000000000001")
    folder = fx.state(root) / "tickets"
    deny_listing(monkeypatch, folder)
    record = _read(root)
    assert record.tickets == {}
    assert record.unreadable == (
        f"every ticket: unreadable: {folder} cannot be read or entered. "
        "Change its permissions.",
    )


def test_read_home_gives_the_systems_words_for_another_failed_listing(
    root, monkeypatch
):
    def failed(path):
        raise OSError(5, "Input/output error", path)

    monkeypatch.setattr(rr.os, "listdir", failed)
    folder = fx.state(root) / "tickets"
    assert (
        f"every ticket: unreadable: [Errno 5] Input/output error: '{folder}'"
        in _read(root).unreadable
    )


def test_read_home_names_a_state_folder_link_that_leads_nowhere(root):
    fx.state(root).symlink_to(root / "gone")
    lines = _read(root).unreadable
    assert [line.split(":")[0] for line in lines] == [
        "every determination",
        "every ticket",
        "every effort",
    ]


def test_read_home_of_a_home_with_no_record(root):
    record = _read(root)
    assert (record.determinations, record.tickets, record.efforts) == ({}, {}, {})
    assert record.unreadable == ()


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


def test_store_size_counts_neither_a_folder_nor_a_link_to_nothing(root):
    store = fx.state(root) / "preserved" / "tool_output"
    (store / "a-folder").mkdir(parents=True)
    (store / "a-link").symlink_to(store / "gone")
    (store / ("d" * 64)).write_bytes(b"x" * 10)
    assert rr.store_size(_read(root)) == 10


def test_a_store_behind_a_link_names_the_closed_folder_it_leads_through(
    root, monkeypatch
):
    away = fx.state(root) / "away"
    (away / "kept").mkdir(parents=True)
    (fx.state(root) / "preserved").symlink_to(away / "kept")
    record = _read(root)
    deny_entering(monkeypatch, away)

    line = rr.store_line(record, [])

    assert line == (
        f"Store: not counted, {away} cannot be read or entered. Change its permissions."
    )


def test_a_store_that_fails_for_another_cause_names_no_remedy(root, monkeypatch):
    record = _read(root)

    def _broken(folder):
        raise OSError(errno.EIO, "Input/output error", folder)

    monkeypatch.setattr(os, "listdir", _broken)
    warnings: list[str] = []

    line = rr.store_line(record, warnings)

    folder = fx.state(root) / "preserved" / "prompt"
    why = f"not counted, [Errno 5] Input/output error: '{folder}'."
    assert (line, warnings) == (f"Store: {why}", [f"store {why}"])


@pytest.mark.parametrize(
    "exc",
    [
        PermissionError(errno.EPERM, "Operation not permitted", "/home/t.yaml"),
        PermissionError(errno.EACCES, "Permission denied"),
    ],
    ids=["a-lock-on-the-file", "no-path-named"],
)
def test_a_refusal_with_no_folder_to_open_is_no_closed_fault(exc):
    assert closed_fault(exc) is None


@pytest.mark.parametrize("shape", ["a file", "a link to itself", "a link to nothing"])
def test_a_store_that_is_no_folder_holds_no_bytes(root, shape):
    fx.state(root).mkdir()
    broken_folder(fx.state(root) / "preserved", shape)
    assert rr.store_size(_read(root)) == 0


def test_a_store_that_may_not_be_read_is_not_an_empty_one(root, monkeypatch):
    record = _read(root)

    def _denied(folder):
        raise PermissionError(errno.EACCES, "Permission denied", folder)

    # The folder is not there: os.path.isdir gives the same answer, False, for one
    # inside a folder that may not be entered.
    monkeypatch.setattr(os, "listdir", _denied)
    with pytest.raises(PermissionError):
        rr.store_size(record)


# ---------------------------------------------------------------------------
# A ticket's close
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ticket, closed",
    [
        ({}, False),
        ({"close": None}, False),
        ({"close": "settled by hand"}, False),
        ({"close": {}}, True),
        ({"close": {"word": "done"}}, True),
    ],
)
def test_a_ticket_is_closed_only_by_a_close_that_is_a_mapping(ticket, closed):
    assert rr.is_closed(ticket) is closed


@pytest.mark.parametrize("close", [None, "settled by hand"])
def test_a_ticket_with_no_close_that_counts_stands_open(root, close):
    fx.ticket(root, "t-000000000001", close=close)
    record = _read(root)
    assert rr.standing(record, "t-000000000001") == "open"


@pytest.mark.parametrize("closed_at", [None, ""])
def test_an_effort_with_no_closing_time_is_open(closed_at):
    assert rr.is_open_effort({"closed_at": closed_at})
    assert rr.is_open_effort({})
    assert not rr.is_open_effort({"closed_at": "2026-10-11T10:00:00+00:00"})


@pytest.mark.parametrize("claim", [None, "taken by hand"])
def test_a_ticket_with_no_claim_that_counts_is_not_claimed(root, claim):
    assert not rr.is_claimed({"claim": claim})
    assert rr.is_claimed({"claim": {"session_id": None}})
    fx.ticket(root, "t-000000000001", claim=claim)
    assert rr.standing(_read(root), "t-000000000001") == "open"
