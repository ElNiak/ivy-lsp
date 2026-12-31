"""Tests for the record action's ticket and effort acts.

``ivy_workflow_state(action="record", act=..., protocol=..., state={...})``
writes a home's lifecycle record: one YAML file per ticket or effort under
``<home>/.panther-ivy/``, each write under the home's record lock, and a ticket
act's journal row appended inside that hold. The engine has no session
identity: every session field is written null for the stamping hook to fill.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools.record_schema import RECORD_VALUE_ENUMS
from tests.helpers.access_denied import deny_entering, deny_reading, lock_file
from tests.helpers.broken_folder import BROKEN_FOLDERS, broken_folder, deny_writing
from tests.helpers.record_acts import journal_rows as _rows
from tests.helpers.record_acts import record_act as _act
from tests.helpers.record_acts import stored_record as _record
from tests.helpers.unreadable_yaml import UNREADABLE_VALUES, kind_said
from tests.helpers.workflow_state_tool import MockToolContext
from tests.record_fixtures import state as _state

QREC = "q-0123456789ab"


@pytest.fixture
def tool(record_tool):
    """The workflow-state handler and its workspace root, under a short name."""
    return record_tool


def _set_close(tmp_path: Path, tid: str, close: object) -> Path:
    """Write *close* into a ticket by hand, whatever its shape; the ticket's file."""
    path = _state(tmp_path) / "tickets" / f"{tid}.yaml"
    path.write_text(
        yaml.safe_dump({**_record(tmp_path, "tickets", tid), "close": close})
    )
    return path


#: Runs a test once per ``close`` that closes nothing: null, and a text.
CLOSES_NOTHING = pytest.mark.parametrize("close", [None, "settled by hand"])


async def _open(fn, kind: str = "work", text: str = "a ticket", **state) -> str:
    result = await _act(fn, "open_ticket", kind=kind, text=text, **state)
    assert result["success"] is True, result
    return result["ticket_id"]


# ---------------------------------------------------------------------------
# open_ticket
# ---------------------------------------------------------------------------


async def test_open_ticket_writes_the_ticket_file(tool):
    fn, tmp = tool
    result = await _act(fn, "open_ticket", kind="question", text="Which marker?")

    assert result["success"] is True
    tid = result["ticket_id"]
    assert result["record_id"] == tid
    assert result["act"] == "open_ticket"
    ticket = _record(tmp, "tickets", tid)
    assert ticket["id"] == tid and tid.startswith("t-")
    assert ticket["kind"] == "question"
    assert ticket["text"] == "Which marker?"
    assert ticket["opened_by"] == "session"
    assert (
        ticket["blockers"] == [] and ticket["notes"] == [] and ticket["history"] == []
    )
    assert ticket["opened_at"]
    assert "claim" not in ticket and "close" not in ticket


async def test_open_ticket_appends_its_journal_row(tool):
    fn, tmp = tool
    result = await _act(fn, "open_ticket", kind="work", text="Scaffold the layer")

    rows = _rows(tmp)
    assert [r["event_id"] for r in rows] == result["journal_event_ids"]
    row = rows[0]
    assert row["type"] == "ticket_opened"
    assert row["session_id"] is None
    assert row["payload"] == {
        "ticket_id": result["ticket_id"],
        "home": "bgp",
        "kind": "work",
        "effort_id": None,
        "by": "session",
    }


@BROKEN_FOLDERS
async def test_a_ticket_is_not_opened_over_a_broken_tickets_folder(
    tool, shape, fault, remedy
):
    fn, tmp = tool
    folder = _state(tmp) / "tickets"
    folder.parent.mkdir()
    broken_folder(folder, shape)

    result = await _act(fn, "open_ticket", kind="work", text="x")

    assert result["success"] is False, result
    assert result["message"] == (
        f"open_ticket refused: {folder} {fault}, so no ticket can be filed in the "
        f"home of protocol 'bgp'. {remedy}. Nothing was written."
    )
    assert _rows(tmp) == []


@pytest.mark.parametrize("permission", [os.W_OK, os.X_OK], ids=["write", "enter"])
@pytest.mark.parametrize("denied", ["tickets", ".panther-ivy"])
async def test_a_ticket_is_not_opened_where_none_can_be_written(
    tool, monkeypatch, denied, permission
):
    fn, tmp = tool
    folder = _state(tmp)
    if denied == "tickets":
        folder = folder / "tickets"
        folder.mkdir(parents=True)
    deny_writing(monkeypatch, folder, permission)

    result = await _act(fn, "open_ticket", kind="work", text="x")

    assert result["success"] is False, result
    assert result["message"] == (
        f"open_ticket refused: {folder} cannot be written to, so no ticket can be "
        "filed in the home of protocol 'bgp'. Change its permissions or unlock it. "
        "Nothing was written."
    )
    assert list(_state(tmp).rglob("*.yaml")) == []


@BROKEN_FOLDERS
async def test_a_ticket_in_an_effort_names_a_broken_efforts_folder(
    tool, shape, fault, remedy
):
    fn, tmp = tool
    folder = _state(tmp) / "efforts"
    folder.parent.mkdir()
    broken_folder(folder, shape)

    eid = "e-000000000001"
    result = await _act(fn, "open_ticket", kind="work", text="x", effort=eid)

    assert result["success"] is False, result
    assert result["message"] == (
        f"open_ticket refused: {folder} {fault}, so effort {eid} cannot be read. "
        f"{remedy}."
    )
    assert _rows(tmp) == []


@pytest.mark.parametrize("closed", ["efforts", "efforts/e-000000000001.yaml"])
async def test_a_ticket_in_an_effort_names_what_is_closed(tool, monkeypatch, closed):
    """The folder that may not be entered, never a path below it; else the file."""
    fn, tmp = tool
    path = _state(tmp) / "efforts" / "e-000000000001.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("id: e-000000000001\n")
    if closed == "efforts":
        deny_entering(monkeypatch, path.parent)
    else:
        deny_reading(monkeypatch, path)

    result = await _act(fn, "open_ticket", kind="work", text="x", effort=path.stem)

    assert result["success"] is False, result
    assert result["message"] == (
        f"open_ticket refused: {_state(tmp) / closed} cannot be read or entered, so "
        f"effort {path.stem} cannot be read. Change its permissions."
    )
    assert _rows(tmp) == []


async def test_open_ticket_without_protocol_is_refused(tool):
    fn, tmp = tool
    result = await _act(fn, "open_ticket", protocol=None, kind="work", text="x")
    assert result["success"] is False
    assert "protocol" in result["message"]


async def test_open_ticket_with_an_unknown_kind_is_refused(tool):
    fn, tmp = tool
    result = await _act(fn, "open_ticket", kind="chore", text="x")
    assert result["success"] is False
    assert "question" in result["message"] and "work" in result["message"]
    assert not (_state(tmp) / "tickets").exists()


async def test_open_ticket_without_text_is_refused(tool):
    fn, tmp = tool
    result = await _act(fn, "open_ticket", kind="work", text="")
    assert result["success"] is False


async def test_open_ticket_in_an_unknown_effort_is_refused(tool):
    fn, tmp = tool
    result = await _act(
        fn, "open_ticket", kind="work", text="x", effort="e-000000000000"
    )
    assert result["success"] is False
    assert "e-000000000000" in result["message"]


async def test_a_user_act_without_its_question_record_is_refused(tool):
    fn, tmp = tool
    result = await _act(fn, "open_ticket", kind="work", text="x", by="user")
    assert result["success"] is False
    assert "record_id" in result["message"]
    assert not (_state(tmp) / "tickets").exists()


async def test_a_user_open_cites_its_question_record(tool):
    fn, tmp = tool
    tid = await _open(fn, by="user", record_id=QREC)

    ticket = _record(tmp, "tickets", tid)
    assert ticket["opened_by"] == "user"
    [cite] = ticket["opened_citations"]
    assert cite["kind"] == "question_record"
    assert cite["pointer"] == {"row_id": QREC}
    assert cite["at_settling"] is True and cite["attached_by"] == "user"
    assert _rows(tmp)[0]["payload"]["record_id"] == QREC
    assert _rows(tmp)[0]["payload"]["by"] == "user"


async def test_an_unknown_by_is_refused(tool):
    fn, tmp = tool
    result = await _act(fn, "open_ticket", kind="work", text="x", by="model")
    assert result["success"] is False
    assert "session" in result["message"] and "user" in result["message"]


async def test_only_the_user_opens_a_ticket_already_deferred(tool):
    fn, tmp = tool
    refused = await _act(fn, "open_ticket", kind="work", text="x", deferred=True)
    assert refused["success"] is False

    tid = await _open(fn, deferred=True, by="user", record_id=QREC)
    deferral = _record(tmp, "tickets", tid)["deferral"]
    assert deferral["on"]
    assert deferral["citations"][0]["pointer"] == {"row_id": QREC}


# ---------------------------------------------------------------------------
# open_ticket: the subject and the source citations
# ---------------------------------------------------------------------------

SOURCE = "protocol-testing/bgp/build-state.yaml"
SUBJECT = {
    "kind": "file_symbol",
    "value": "bgp_fsm",
    "file": "protocol-testing/bgp/bgp_stack/bgp_fsm.ivy",
}


def _committed(root: Path, rel: str, text: str) -> str:
    """Commit one file at ``rel`` in a git repository at ``root``; return the commit."""
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c"]
    git += ["commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    for args in (["init", "-q"], ["add", rel], ["commit", "-q", "-m", "sources"]):
        subprocess.run([*git, *args], cwd=root, check=True, capture_output=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _source(commit: str, **extra) -> dict:
    return {"kind": "file", "pointer": {"path": SOURCE, "commit": commit, **extra}}


async def test_open_ticket_writes_its_subject(tool):
    fn, tmp = tool
    tid = await _open(fn, subject=SUBJECT)

    assert _record(tmp, "tickets", tid)["subject"] == SUBJECT


async def test_a_ticket_opened_without_subject_or_sources_has_neither(tool):
    fn, tmp = tool
    ticket = _record(tmp, "tickets", await _open(fn))

    assert "subject" not in ticket and "opened_citations" not in ticket


@pytest.mark.parametrize(
    "subject, phrase",
    [
        ({"kind": "file_symbol"}, "{kind, value[, file]}"),
        ({"kind": "layer", "value": "bgp_fsm"}, "'subject' kind must be one of"),
    ],
    ids=["no value", "unknown kind"],
)
async def test_a_malformed_subject_is_refused(tool, subject, phrase):
    fn, tmp = tool
    result = await _act(fn, "open_ticket", kind="work", text="x", subject=subject)

    assert result["success"] is False
    assert phrase in result["message"]
    assert not (_state(tmp) / "tickets").exists()


async def test_a_session_open_cites_its_source_files_at_their_commit(tool):
    fn, tmp = tool
    commit = _committed(tmp, SOURCE, "tracks:\n  - one\n  - two\n")
    result = await _act(
        fn,
        "open_ticket",
        kind="work",
        text="Migrate the tracks",
        citations=[
            _source(commit),
            {**_source(commit, lines="2-3"), "note": "the tracks block"},
        ],
    )

    assert result["success"] is True, result
    assert "warnings" not in result
    whole, lines = _record(tmp, "tickets", result["ticket_id"])["opened_citations"]
    assert whole["kind"] == "file"
    assert whole["pointer"] == {"path": SOURCE, "commit": commit}
    assert lines["pointer"] == {"path": SOURCE, "commit": commit, "lines": "2-3"}
    assert lines["note"] == "the tracks block"
    for cite in (whole, lines):
        assert cite["at_settling"] is True and cite["attached_by"] is None
        assert "unresolved" not in cite


async def test_a_user_open_cites_its_sources_beside_its_question_record(tool):
    fn, tmp = tool
    commit = _committed(tmp, SOURCE, "tracks: []\n")
    tid = await _open(fn, by="user", record_id=QREC, citations=[_source(commit)])

    sources, answer = _record(tmp, "tickets", tid)["opened_citations"]
    assert sources["kind"] == "file" and sources["attached_by"] == "user"
    assert sources["pointer"] == {"path": SOURCE, "commit": commit}
    assert answer["kind"] == "question_record"
    assert answer["pointer"] == {"row_id": QREC}


async def test_a_source_that_does_not_resolve_is_kept_unresolved(tool):
    fn, tmp = tool
    commit = _committed(tmp, SOURCE, "tracks: []\n")
    missing = {
        "kind": "file",
        "pointer": {"path": "protocol-testing/bgp/gone.yaml", "commit": commit},
    }
    result = await _act(fn, "open_ticket", kind="work", text="x", citations=[missing])

    assert result["success"] is True, result
    [cite] = _record(tmp, "tickets", result["ticket_id"])["opened_citations"]
    assert "gone.yaml" in cite["unresolved"]
    assert any(w.startswith("citation 1 (file)") for w in result["warnings"])


@pytest.mark.parametrize(
    "citations, phrase",
    [
        ([{"kind": "file", "pointer": {"path": SOURCE}}], "names its commit"),
        ([_source("0" * 40, dirty=True)], "'dirty'"),
        ([_source("0" * 40, digest="0" * 64)], "'digest'"),
        (
            [
                {
                    "kind": "determination",
                    "pointer": {"home": "bgp", "id": "d-0123456789ab"},
                }
            ],
            "cites only file citations",
        ),
        (
            [{"kind": "certification_check", "pointer": {"check": "b1"}}],
            "cites only file citations",
        ),
        ("protocol-testing/bgp/build-state.yaml", "'citations' must be a list"),
        ([{"kind": "file"}], "{kind, pointer[, note]}"),
    ],
    ids=[
        "no commit",
        "dirty",
        "digest",
        "a determination",
        "a certification check",
        "not a list",
        "no pointer",
    ],
)
async def test_a_source_citation_open_ticket_does_not_take_is_refused(
    tool, citations, phrase
):
    fn, tmp = tool
    result = await _act(fn, "open_ticket", kind="work", text="x", citations=citations)

    assert result["success"] is False
    assert phrase in result["message"]
    assert not (_state(tmp) / "tickets").exists()


async def test_the_record_act_description_names_open_tickets_new_fields(tmp_path):
    app = create_mcp_app(ToolContext(root=str(tmp_path)))
    [tool] = [t for t in await app.list_tools() if t.name == "ivy_workflow_state"]
    text = tool.inputSchema["properties"]["act"]["description"]
    clause = text[text.index("open_ticket takes") : text.index("claim takes")]

    assert "`subject`" in clause and "{kind, value[, file]}" in clause
    assert "`citations`" in clause and "{path, commit[, lines]}" in clause


async def test_every_subject_the_record_act_describes_names_its_kinds(tmp_path):
    app = create_mcp_app(ToolContext(root=str(tmp_path)))
    [tool] = [t for t in await app.list_tools() if t.name == "ivy_workflow_state"]
    text = tool.inputSchema["properties"]["act"]["description"]
    shape = "`subject` ({kind, value[, file]}"
    kinds = "kind one of " + ", ".join(RECORD_VALUE_ENUMS["subject.kind"])
    starts = [i for i in range(len(text)) if text.startswith(shape, i)]

    assert len(starts) == 2, "open_ticket's subject and determine's"
    for start in starts:
        assert text[start + len(shape) :].startswith(", " + kinds + ")")


async def test_a_ticket_file_is_written_through_a_tmp_temporary(tool, monkeypatch):
    fn, tmp = tool
    renamed: list[str] = []
    real_replace = os.replace

    def spy(src, dst, *args, **kwargs):
        renamed.append(os.path.basename(src))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", spy)
    await _open(fn)
    assert renamed and all(name.endswith(".tmp") for name in renamed)


async def test_a_blocker_names_its_home_and_id(tool):
    fn, tmp = tool
    first = await _open(fn)
    result = await _act(fn, "open_ticket", kind="work", text="x", blockers=["no-home"])
    assert result["success"] is False

    second = await _open(fn, blockers=[{"home": "bgp", "id": first}])
    assert _record(tmp, "tickets", second)["blockers"] == [{"home": "bgp", "id": first}]


# ---------------------------------------------------------------------------
# claim
# ---------------------------------------------------------------------------


async def test_claim_writes_an_unstamped_claim_and_its_row(tool):
    fn, tmp = tool
    tid = await _open(fn)
    result = await _act(fn, "claim", ticket_id=tid)

    assert result["success"] is True and result["ticket_id"] == tid
    claim = _record(tmp, "tickets", tid)["claim"]
    assert claim["session_id"] is None and claim["at"]
    row = _rows(tmp)[-1]
    assert row["type"] == "ticket_claimed"
    assert row["payload"] == {"ticket_id": tid, "home": "bgp"}
    assert result["journal_event_ids"] == [row["event_id"]]


async def test_a_second_claim_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn)
    await _act(fn, "claim", ticket_id=tid)
    before = _record(tmp, "tickets", tid)

    result = await _act(fn, "claim", ticket_id=tid)
    assert result["success"] is False
    assert "claimed" in result["message"]
    assert _record(tmp, "tickets", tid) == before
    assert [r["type"] for r in _rows(tmp)].count("ticket_claimed") == 1


async def test_a_claim_of_a_blocked_ticket_is_refused(tool):
    fn, tmp = tool
    blocker = await _open(fn)
    tid = await _open(fn, blockers=[{"home": "bgp", "id": blocker}])

    result = await _act(fn, "claim", ticket_id=tid)
    assert result["success"] is False
    assert blocker in result["message"]
    assert "claim" not in _record(tmp, "tickets", tid)


async def test_a_claim_is_taken_once_every_blocker_is_closed(tool):
    fn, tmp = tool
    blocker = await _open(fn)
    tid = await _open(fn, blockers=[{"home": "bgp", "id": blocker}])
    await _act(fn, "close", ticket_id=blocker, word="abandoned")

    result = await _act(fn, "claim", ticket_id=tid)
    assert result["success"] is True


@CLOSES_NOTHING
async def test_a_blocker_whose_close_is_no_mapping_blocks(tool, close):
    fn, tmp = tool
    blocker = await _open(fn)
    tid = await _open(fn, blockers=[{"home": "bgp", "id": blocker}])
    _set_close(tmp, blocker, close)

    result = await _act(fn, "claim", ticket_id=tid)

    assert result["success"] is False, result
    assert (
        result["message"] == f"claim refused: ticket {tid} is blocked by bgp/{blocker}"
    )


async def test_a_blocker_in_another_home_is_read(tool):
    fn, tmp = tool
    other = await _act(fn, "open_ticket", protocol="quic", kind="work", text="q")
    oid = other["ticket_id"]
    tid = await _open(fn, blockers=[{"home": "quic", "id": oid}])

    refused = await _act(fn, "claim", ticket_id=tid)
    assert refused["success"] is False and oid in refused["message"]

    await _act(fn, "close", protocol="quic", ticket_id=oid, word="abandoned")
    assert (await _act(fn, "claim", ticket_id=tid))["success"] is True


async def test_a_blocker_that_cannot_be_read_blocks(tool):
    fn, tmp = tool
    tid = await _open(fn, blockers=[{"home": "bgp", "id": "t-000000000000"}])
    result = await _act(fn, "claim", ticket_id=tid)
    assert result["success"] is False
    assert "t-000000000000" in result["message"]


async def test_a_claim_of_a_closed_ticket_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn)
    await _act(fn, "close", ticket_id=tid, word="abandoned")
    result = await _act(fn, "claim", ticket_id=tid)
    assert result["success"] is False
    assert "closed" in result["message"]


@CLOSES_NOTHING
async def test_a_ticket_whose_close_is_no_mapping_is_claimed_and_released(tool, close):
    fn, tmp = tool
    tid = await _open(fn)
    _set_close(tmp, tid, close)

    claimed = await _act(fn, "claim", ticket_id=tid)
    assert claimed["success"] is True, claimed
    released = await _act(fn, "release", ticket_id=tid, note="n")
    assert released["success"] is True, released
    assert _record(tmp, "tickets", tid)["close"] == close


async def test_the_user_does_not_claim(tool):
    fn, tmp = tool
    tid = await _open(fn)
    result = await _act(fn, "claim", ticket_id=tid, by="user", record_id=QREC)
    assert result["success"] is False
    assert "claim" not in _record(tmp, "tickets", tid)


async def test_an_act_on_an_unknown_ticket_is_refused(tool):
    fn, tmp = tool
    result = await _act(fn, "claim", ticket_id="t-000000000000")
    assert result["success"] is False
    assert "t-000000000000" in result["message"]
    assert not (_state(tmp) / "tickets" / "t-000000000000.yaml").exists()


async def test_a_malformed_ticket_id_is_refused(tool):
    fn, tmp = tool
    result = await _act(fn, "claim", ticket_id="../escape")
    assert result["success"] is False


# ---------------------------------------------------------------------------
# release
# ---------------------------------------------------------------------------


def _stamp_claim(tmp: Path, tid: str, session_id: str) -> None:
    path = _state(tmp) / "tickets" / f"{tid}.yaml"
    ticket = yaml.safe_load(path.read_text())
    ticket["claim"]["session_id"] = session_id
    path.write_text(yaml.safe_dump(ticket))


async def test_a_release_without_a_note_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn)
    await _act(fn, "claim", ticket_id=tid)
    result = await _act(fn, "release", ticket_id=tid)
    assert result["success"] is False
    assert "note" in result["message"]
    assert "claim" in _record(tmp, "tickets", tid)


async def test_a_release_returns_the_ticket_and_keeps_the_claim_in_history(tool):
    fn, tmp = tool
    tid = await _open(fn)
    await _act(fn, "claim", ticket_id=tid)
    _stamp_claim(tmp, tid, "sess-a")

    result = await _act(
        fn, "release", ticket_id=tid, note="landed the schema; tests left"
    )
    assert result["success"] is True

    ticket = _record(tmp, "tickets", tid)
    assert "claim" not in ticket
    assert ticket["notes"][-1]["text"] == "landed the schema; tests left"
    assert ticket["notes"][-1]["by"] is None
    entry = ticket["history"][-1]
    assert entry["kind"] == "release"
    assert entry["displaced"]["session_id"] == "sess-a"
    assert entry["reason"] == "landed the schema; tests left"
    row = _rows(tmp)[-1]
    assert row["type"] == "ticket_released"
    assert row["payload"] == {
        "ticket_id": tid,
        "home": "bgp",
        "by": "holder",
        "holder_session_id": "sess-a",
    }


async def test_a_release_of_an_unclaimed_ticket_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn)
    result = await _act(fn, "release", ticket_id=tid, note="n")
    assert result["success"] is False
    assert "not claimed" in result["message"]


async def test_a_release_of_a_closed_ticket_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn)
    await _act(fn, "claim", ticket_id=tid)
    await _act(fn, "close", ticket_id=tid, word="abandoned")
    result = await _act(fn, "release", ticket_id=tid, note="n")
    assert result["success"] is False
    assert "closed" in result["message"]


async def test_the_users_release_cites_the_question_record(tool):
    fn, tmp = tool
    tid = await _open(fn)
    await _act(fn, "claim", ticket_id=tid)
    _stamp_claim(tmp, tid, "sess-b")

    refused = await _act(fn, "release", ticket_id=tid, note="n", by="user")
    assert refused["success"] is False

    result = await _act(
        fn, "release", ticket_id=tid, note="n", by="user", record_id=QREC
    )
    assert result["success"] is True
    assert _record(tmp, "tickets", tid)["notes"][-1]["by"] == "user"
    payload = _rows(tmp)[-1]["payload"]
    assert payload["by"] == "user" and payload["record_id"] == QREC
    assert payload["holder_session_id"] == "sess-b"


# ---------------------------------------------------------------------------
# close
# ---------------------------------------------------------------------------


async def test_close_writes_the_close_and_its_row(tool):
    fn, tmp = tool
    tid = await _open(fn)
    result = await _act(
        fn, "close", ticket_id=tid, word="out of scope", detail="beyond the map"
    )
    assert result["success"] is True

    close = _record(tmp, "tickets", tid)["close"]
    assert close["by"] == "holder" and close["word"] == "out of scope"
    assert close["detail"] == "beyond the map" and close["at"]
    assert close["citations"] == []
    row = _rows(tmp)[-1]
    assert row["type"] == "ticket_closed"
    assert row["payload"] == {
        "ticket_id": tid,
        "home": "bgp",
        "word": "out_of_scope",
        "by": "holder",
        "cites": [],
    }


@UNREADABLE_VALUES
async def test_an_act_on_an_unreadable_ticket_is_refused(tool, value):
    fn, tmp = tool
    tid = await _open(fn)
    path = _state(tmp) / "tickets" / f"{tid}.yaml"
    path.write_bytes(b"text: " + value)
    result = await _act(fn, "close", ticket_id=tid, word="done")
    assert result["success"] is False
    refusal = f"close refused: ticket {tid} is unreadable: {kind_said(value)}"
    assert refusal in result["message"]
    assert path.read_bytes() == b"text: " + value


async def test_an_act_on_a_ticket_with_an_alias_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn)
    path = _state(tmp) / "tickets" / f"{tid}.yaml"
    path.write_text(path.read_text() + "more: [&a x, *a]\n")
    before = path.read_text()

    result = await _act(fn, "close", ticket_id=tid, word="done")

    assert result["success"] is False
    assert "a YAML alias (*name), which a record may not hold" in result["message"]
    assert path.read_text() == before


async def test_an_act_on_a_ticket_that_holds_another_id_is_refused(tool):
    """A person may have copied the file; its journal row would name the other one."""
    fn, tmp = tool
    tid = await _open(fn)
    path = _state(tmp) / "tickets" / "t-000000000009.yaml"
    path.write_text((_state(tmp) / "tickets" / f"{tid}.yaml").read_text())
    result = await _act(fn, "close", ticket_id="t-000000000009", word="done")
    assert result["success"] is False
    assert "its 'id' is missing or is not the one in" in result["message"]


async def test_an_act_on_a_ticket_behind_a_link_to_nothing_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn)
    link = _state(tmp) / "tickets" / f"{tid}.yaml"
    link.rename(tmp / "kept")
    link.symlink_to("gone")

    result = await _act(fn, "note", ticket_id=tid, text="x")

    assert result["success"] is False
    refusal = f"note refused: ticket {tid} is unreadable: [Errno 2] "
    assert result["message"].startswith(refusal)
    assert str(link) in result["message"]


async def test_an_act_on_a_ticket_the_home_does_not_hold_is_refused(tool):
    fn, _ = tool
    tid = "t-0000000000ff"
    result = await _act(fn, "note", ticket_id=tid, text="x")
    assert result["message"] == f"note refused: no ticket {tid} in this home"


@pytest.mark.parametrize("close", ["settled by hand", "", ["done"], False])
async def test_a_close_that_is_no_mapping_is_not_replaced(tool, close):
    fn, tmp = tool
    tid = await _open(fn)
    path = _set_close(tmp, tid, close)
    before, rows = path.read_bytes(), _rows(tmp)

    result = await _act(fn, "close", ticket_id=tid, word="done")

    assert result["success"] is False, result
    assert result["message"] == (
        f"close refused: ticket {tid} holds a 'close' that is not a mapping, and it "
        "is not replaced: correct or remove it in the ticket's file"
    )
    assert path.read_bytes() == before
    assert _rows(tmp) == rows


async def test_a_close_with_an_unknown_word_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn)
    result = await _act(fn, "close", ticket_id=tid, word="finished")
    assert result["success"] is False
    assert "done" in result["message"] and "abandoned" in result["message"]


async def test_a_done_question_close_without_a_citation_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn, kind="question")
    result = await _act(fn, "close", ticket_id=tid, word="done")
    assert result["success"] is False
    assert "close" not in _record(tmp, "tickets", tid)


async def test_a_done_research_close_without_a_citation_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn, kind="research")
    result = await _act(fn, "close", ticket_id=tid, word="done")
    assert result["success"] is False


async def test_a_done_work_close_needs_no_citation(tool):
    fn, tmp = tool
    tid = await _open(fn, kind="work")
    result = await _act(fn, "close", ticket_id=tid, word="done")
    assert result["success"] is True


async def test_close_citations_are_citation_objects_and_the_row_keeps_the_strings(tool):
    fn, tmp = tool
    tid = await _open(fn, kind="question")
    cites = ["d-0123456789ab", "research/findings.md"]
    result = await _act(fn, "close", ticket_id=tid, word="done", cites=cites)
    assert result["success"] is True

    determination, findings = _record(tmp, "tickets", tid)["close"]["citations"]
    assert determination["kind"] == "determination"
    assert determination["pointer"] == {"home": "bgp", "id": "d-0123456789ab"}
    assert findings["kind"] == "file"
    assert findings["pointer"] == {"path": "research/findings.md"}
    assert all(c["at_settling"] is True for c in (determination, findings))
    assert _rows(tmp)[-1]["payload"]["cites"] == cites


async def test_a_ticket_or_effort_id_has_no_citation_kind(tool):
    fn, tmp = tool
    tid = await _open(fn, kind="work")
    result = await _act(
        fn, "close", ticket_id=tid, word="done", cites=["t-0123456789ab"]
    )
    assert result["success"] is True
    assert _record(tmp, "tickets", tid)["close"]["citations"] == []
    assert any("t-0123456789ab" in w for w in result["warnings"])


async def test_a_second_close_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn)
    await _act(fn, "close", ticket_id=tid, word="abandoned")
    result = await _act(fn, "close", ticket_id=tid, word="done")
    assert result["success"] is False
    assert _record(tmp, "tickets", tid)["close"]["word"] == "abandoned"


async def test_the_users_close_cites_the_question_record(tool):
    fn, tmp = tool
    tid = await _open(fn)
    result = await _act(
        fn, "close", ticket_id=tid, word="abandoned", by="user", record_id=QREC
    )
    assert result["success"] is True
    close = _record(tmp, "tickets", tid)["close"]
    assert close["by"] == "user"
    assert [c["pointer"] for c in close["citations"]] == [{"row_id": QREC}]
    payload = _rows(tmp)[-1]["payload"]
    assert payload["by"] == "user" and payload["record_id"] == QREC


# ---------------------------------------------------------------------------
# note, amend_ticket, defer
# ---------------------------------------------------------------------------


async def test_a_note_is_appended_with_no_row(tool):
    fn, tmp = tool
    tid = await _open(fn)
    rows_before = len(_rows(tmp))
    result = await _act(fn, "note", ticket_id=tid, text="found the marker")
    assert result["success"] is True and result["journal_event_ids"] == []

    note = _record(tmp, "tickets", tid)["notes"][-1]
    assert note["text"] == "found the marker" and note["by"] is None and note["at"]
    assert len(_rows(tmp)) == rows_before


async def test_an_empty_note_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn)
    assert (await _act(fn, "note", ticket_id=tid, text=""))["success"] is False


async def test_amending_the_text_keeps_the_old_text_in_history(tool):
    fn, tmp = tool
    tid = await _open(fn, text="old text")
    result = await _act(
        fn, "amend_ticket", ticket_id=tid, text="new text", reason="sharper"
    )
    assert result["success"] is True

    ticket = _record(tmp, "tickets", tid)
    assert ticket["text"] == "new text"
    entry = ticket["history"][-1]
    assert entry["kind"] == "text" and entry["displaced"] == "old text"
    assert entry["reason"] == "sharper" and entry["by"] is None


async def test_amending_the_blockers_keeps_the_old_list_in_history(tool):
    fn, tmp = tool
    first = await _open(fn)
    tid = await _open(fn, blockers=[{"home": "bgp", "id": first}])
    await _act(fn, "amend_ticket", ticket_id=tid, blockers=[])

    ticket = _record(tmp, "tickets", tid)
    assert ticket["blockers"] == []
    entry = ticket["history"][-1]
    assert entry["kind"] == "blockers"
    assert entry["displaced"] == [{"home": "bgp", "id": first}]
    assert entry["reason"] == "not given"


async def test_an_amendment_that_changes_nothing_is_refused(tool):
    fn, tmp = tool
    tid = await _open(fn)
    assert (await _act(fn, "amend_ticket", ticket_id=tid))["success"] is False


async def test_only_the_user_defers_a_work_ticket(tool):
    fn, tmp = tool
    tid = await _open(fn, kind="work")
    assert (await _act(fn, "defer", ticket_id=tid))["success"] is False

    result = await _act(fn, "defer", ticket_id=tid, by="user", record_id=QREC)
    assert result["success"] is True
    deferral = _record(tmp, "tickets", tid)["deferral"]
    assert deferral["on"] and deferral["citations"][0]["kind"] == "question_record"


async def test_a_question_ticket_is_not_deferred(tool):
    fn, tmp = tool
    tid = await _open(fn, kind="question")
    result = await _act(fn, "defer", ticket_id=tid, by="user", record_id=QREC)
    assert result["success"] is False
    assert "work" in result["message"]


# ---------------------------------------------------------------------------
# efforts
# ---------------------------------------------------------------------------


async def _open_effort(fn, goal: str = "Land the BGP model") -> str:
    result = await _act(fn, "open_effort", goal=goal, by="user", record_id=QREC)
    assert result["success"] is True, result
    return result["record_id"]


async def test_only_the_user_opens_an_effort(tool):
    fn, tmp = tool
    assert (await _act(fn, "open_effort", goal="g"))["success"] is False
    assert (await _act(fn, "open_effort", goal="g", by="user"))["success"] is False
    assert not (_state(tmp) / "efforts").exists()


async def test_open_effort_writes_the_effort_and_no_row(tool):
    fn, tmp = tool
    result = await _act(fn, "open_effort", goal="Land BGP", by="user", record_id=QREC)
    assert result["success"] is True and result["journal_event_ids"] == []
    eid = result["record_id"]
    assert eid.startswith("e-") and "ticket_id" not in result

    effort = _record(tmp, "efforts", eid)
    assert effort["goal"] == "Land BGP" and effort["fog"] == ""
    assert effort["notes"] == [] and effort["history"] == []
    assert effort["opened_by"] == "user"
    assert effort["opened_citations"][0]["pointer"] == {"row_id": QREC}
    assert _rows(tmp) == []


async def test_a_ticket_filed_into_an_effort_names_it(tool):
    fn, tmp = tool
    eid = await _open_effort(fn)
    tid = await _open(fn, effort=eid)
    assert _record(tmp, "tickets", tid)["effort"] == eid
    assert _rows(tmp)[-1]["payload"]["effort_id"] == eid


async def test_an_effort_with_open_tickets_does_not_close(tool):
    fn, tmp = tool
    eid = await _open_effort(fn)
    tid = await _open(fn, effort=eid)

    refused = await _act(fn, "close_effort", effort_id=eid, by="user", record_id=QREC)
    assert refused["success"] is False and tid in refused["message"]
    assert "closed_at" not in _record(tmp, "efforts", eid)

    await _act(fn, "close", ticket_id=tid, word="done")
    result = await _act(fn, "close_effort", effort_id=eid, by="user", record_id=QREC)
    assert result["success"] is True
    effort = _record(tmp, "efforts", eid)
    assert effort["closed_at"] and effort["closed_by"] == "user"
    assert effort["closed_citations"][0]["pointer"] == {"row_id": QREC}


async def test_a_ticket_whose_close_is_null_keeps_its_effort_open(tool):
    fn, tmp = tool
    eid = await _open_effort(fn)
    tid = await _open(fn, effort=eid)
    _set_close(tmp, tid, None)
    closing = {"effort_id": eid, "by": "user", "record_id": QREC}

    refused = await _act(fn, "close_effort", **closing)

    assert refused["success"] is False, refused
    assert f"still holds open tickets {tid}: close each" in refused["message"]
    assert "closed_at" not in _record(tmp, "efforts", eid)
    closed = await _act(fn, "close", ticket_id=tid, word="done")
    assert closed["success"] is True, closed
    assert (await _act(fn, "close_effort", **closing))["success"] is True


async def _close_effort_over(tool, tickets: str) -> tuple[str, str, dict]:
    """Close an effort over tickets that cannot be read; its id, message and record."""
    fn, tmp = tool
    eid = await _open_effort(fn)
    folder = _state(tmp) / "tickets"
    if tickets == "a file in the folder's place":
        folder.write_text("")
    elif tickets == "a folder link to nothing":
        folder.symlink_to(tmp / "gone")
    else:
        done = await _open(fn, effort=eid)
        await _act(fn, "close", ticket_id=done, word="done")
        ticket = folder / "t-0000000000aa.yaml"
        if tickets == "a ticket link to nothing":
            ticket.symlink_to(tmp / "gone")
        else:
            ticket.write_text("text: [unclosed\n")
    result = await _act(fn, "close_effort", effort_id=eid, by="user", record_id=QREC)
    assert result["success"] is False
    return eid, result["message"], _record(tmp, "efforts", eid)


@pytest.mark.parametrize(
    "tickets, fault",
    [
        ("a file in the folder's place", "is not a folder. Move or remove it."),
        (
            "a folder link to nothing",
            "is a link that leads nowhere. Repair or remove the link.",
        ),
    ],
    ids=["a-file", "a-link-to-nothing"],
)
async def test_an_effort_does_not_close_over_an_unreadable_tickets_folder(
    tool, tickets, fault
):
    eid, message, effort = await _close_effort_over(tool, tickets)
    assert message == (
        f"close_effort refused: effort {eid} may still hold open tickets that "
        f"cannot be read: every ticket: unreadable: {_state(tool[1]) / 'tickets'} "
        f"{fault}"
    )
    assert "closed_at" not in effort


@pytest.mark.parametrize("ticket", ["a ticket link to nothing", "broken YAML"])
async def test_an_effort_does_not_close_over_an_unreadable_ticket(tool, ticket):
    eid, message, effort = await _close_effort_over(tool, ticket)
    assert message.startswith(
        f"close_effort refused: effort {eid} may still hold open tickets that "
        "cannot be read: ticket t-0000000000aa: unreadable: "
    )
    assert "closed_at" not in effort


async def test_a_refused_close_of_an_effort_names_every_unreadable_ticket(tool):
    fn, tmp = tool
    eid = await _open_effort(fn)
    tids = [await _open(fn), await _open(fn)]
    for tid in tids:
        (_state(tmp) / "tickets" / f"{tid}.yaml").write_text("[bad\n")
    result = await _act(fn, "close_effort", effort_id=eid, by="user", record_id=QREC)
    assert result["success"] is False
    assert [tid in result["message"] for tid in tids] == [True, True], result


async def test_an_effort_closes_in_a_home_with_no_tickets_folder(tool):
    fn, tmp = tool
    eid = await _open_effort(fn)
    result = await _act(fn, "close_effort", effort_id=eid, by="user", record_id=QREC)
    assert result["success"] is True, result
    assert _record(tmp, "efforts", eid)["closed_at"]
    assert not (_state(tmp) / "tickets").exists()


async def test_only_the_user_closes_an_effort(tool):
    fn, tmp = tool
    eid = await _open_effort(fn)
    assert (await _act(fn, "close_effort", effort_id=eid))["success"] is False


async def test_a_closed_effort_does_not_close_again(tool):
    fn, tmp = tool
    eid = await _open_effort(fn)
    await _act(fn, "close_effort", effort_id=eid, by="user", record_id=QREC)
    again = await _act(fn, "close_effort", effort_id=eid, by="user", record_id=QREC)
    assert again["success"] is False


async def test_only_the_user_sets_the_goal_and_the_old_goal_is_kept(tool):
    fn, tmp = tool
    eid = await _open_effort(fn, goal="old goal")
    assert (await _act(fn, "set_goal", effort_id=eid, goal="x"))["success"] is False

    await _act(
        fn, "set_goal", effort_id=eid, goal="new goal", by="user", record_id=QREC
    )
    effort = _record(tmp, "efforts", eid)
    assert effort["goal"] == "new goal"
    entry = effort["history"][-1]
    assert entry["kind"] == "goal" and entry["displaced"] == "old goal"
    assert entry["by"] == "user"
    assert entry["citations"][0]["pointer"] == {"row_id": QREC}


async def test_any_session_amends_the_fog_and_the_notes(tool):
    fn, tmp = tool
    eid = await _open_effort(fn)
    result = await _act(
        fn, "amend_effort", effort_id=eid, fog="the TLS side", note="started"
    )
    assert result["success"] is True and result["journal_event_ids"] == []

    effort = _record(tmp, "efforts", eid)
    assert effort["fog"] == "the TLS side"
    assert (
        effort["notes"][-1]["text"] == "started" and effort["notes"][-1]["by"] is None
    )
    entry = effort["history"][-1]
    assert entry["kind"] == "fog" and entry["displaced"] == ""


async def test_an_effort_amendment_that_changes_nothing_is_refused(tool):
    fn, tmp = tool
    eid = await _open_effort(fn)
    assert (await _act(fn, "amend_effort", effort_id=eid))["success"] is False


async def test_an_act_on_an_unknown_effort_is_refused(tool):
    fn, tmp = tool
    result = await _act(fn, "amend_effort", effort_id="e-000000000000", fog="f")
    assert result["success"] is False
    assert "e-000000000000" in result["message"]


# ---------------------------------------------------------------------------
# the action itself, the lock order, a failed row
# ---------------------------------------------------------------------------


async def test_an_unknown_act_is_refused(tool):
    fn, tmp = tool
    result = await _act(fn, "teleport")
    assert result["success"] is False
    assert "open_ticket" in result["message"]


async def test_a_state_that_is_not_an_object_is_refused(tool):
    fn, tmp = tool
    result = await fn(action="record", act="note", protocol="bgp", state="[1, 2]")
    assert result["success"] is False


def _wait_for(predicate, seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_a_ticket_row_is_appended_inside_the_record_lock(tmp_path):
    """While the act waits for the journal's lock, it still holds the record lock."""
    from ivy_lsp.mcp.tools.journal_locking import journal_lock, record_lock
    from ivy_lsp.mcp.tools.record import handle_record

    (tmp_path / "protocol-testing" / "bgp").mkdir(parents=True)
    ctx = MockToolContext(root=str(tmp_path))
    state = _state(tmp_path)
    state.mkdir()
    results: dict = {}
    rival_has_record_lock = threading.Event()

    def act() -> None:
        results["act"] = handle_record(
            ctx, "bgp", "open_ticket", {"kind": "work", "text": "x"}
        )

    def rival() -> None:
        with record_lock(str(state)):
            rival_has_record_lock.set()

    actor = threading.Thread(target=act, daemon=True)
    contender = threading.Thread(target=rival, daemon=True)
    with journal_lock(str(state / "workflow-journal.yaml")):
        actor.start()
        assert _wait_for(lambda: any((state / "tickets").glob("t-*.yaml")))
        contender.start()
        assert not rival_has_record_lock.wait(0.5)
        assert _rows(tmp_path) == []
    actor.join(10)
    contender.join(10)
    assert rival_has_record_lock.is_set()
    assert results["act"]["success"] is True
    assert [r["type"] for r in _rows(tmp_path)] == ["ticket_opened"]


async def test_a_failed_row_does_not_undo_the_act(tool):
    fn, tmp = tool
    # The journal's lock sidecar is a directory, so the row's append cannot open it.
    (_state(tmp) / "workflow-journal.yaml.lock").mkdir(parents=True)

    result = await _act(fn, "open_ticket", kind="work", text="x")
    assert result["success"] is True
    assert result["journal_event_ids"] == []
    assert any("ticket_opened journal row not written" in w for w in result["warnings"])
    assert _record(tmp, "tickets", result["ticket_id"])["text"] == "x"


async def test_a_directory_read_skips_a_stray_temporary(tool):
    fn, tmp = tool
    eid = await _open_effort(fn)
    tid = await _open(fn, effort=eid)
    await _act(fn, "close", ticket_id=tid, word="done")
    stray = _state(tmp) / "tickets" / f".{tid}.yaml.abc123.tmp"
    stray.write_text("effort: " + eid + "\n")

    result = await _act(fn, "close_effort", effort_id=eid, by="user", record_id=QREC)
    assert result["success"] is True


# ---------------------------------------------------------------------------
# the act's timestamp, returned for the stamping hook
# ---------------------------------------------------------------------------


async def test_every_ticket_act_returns_the_timestamp_it_wrote(tool):
    fn, tmp = tool
    opened = await _act(fn, "open_ticket", kind="question", text="Which marker?")
    tid = opened["ticket_id"]
    assert opened["at"] == _record(tmp, "tickets", tid)["opened_at"]

    claimed = await _act(fn, "claim", ticket_id=tid)
    assert claimed["at"] == _record(tmp, "tickets", tid)["claim"]["at"]

    noted = await _act(fn, "note", ticket_id=tid, text="read the spec")
    assert noted["at"] == _record(tmp, "tickets", tid)["notes"][-1]["at"]

    amended = await _act(fn, "amend_ticket", ticket_id=tid, text="Which tag?")
    assert amended["at"] == _record(tmp, "tickets", tid)["history"][-1]["at"]

    released = await _act(fn, "release", ticket_id=tid, note="half done")
    ticket = _record(tmp, "tickets", tid)
    assert released["at"] == ticket["notes"][-1]["at"] == ticket["history"][-1]["at"]

    await _act(fn, "claim", ticket_id=tid)
    closed = await _act(
        fn, "close", ticket_id=tid, word="done", cites=["d-0123456789ab"]
    )
    close = _record(tmp, "tickets", tid)["close"]
    assert closed["at"] == close["at"] == close["citations"][0]["attached_at"]


async def test_every_effort_act_returns_the_timestamp_it_wrote(tool):
    fn, tmp = tool
    opened = await _act(fn, "open_effort", goal="g", by="user", record_id=QREC)
    eid = opened["record_id"]
    assert opened["at"] == _record(tmp, "efforts", eid)["opened_at"]

    amended = await _act(fn, "amend_effort", effort_id=eid, fog="f", note="n")
    effort = _record(tmp, "efforts", eid)
    assert amended["at"] == effort["notes"][-1]["at"] == effort["history"][-1]["at"]

    goal = await _act(
        fn, "set_goal", effort_id=eid, goal="h", by="user", record_id=QREC
    )
    assert goal["at"] == _record(tmp, "efforts", eid)["history"][-1]["at"]

    closed = await _act(fn, "close_effort", effort_id=eid, by="user", record_id=QREC)
    assert closed["at"] == _record(tmp, "efforts", eid)["closed_at"]


async def test_a_refused_act_returns_no_timestamp(tool):
    fn, _tmp = tool
    refused = await _act(fn, "claim", ticket_id="t-000000000000")
    assert refused["success"] is False
    assert "at" not in refused


# ---------------------------------------------------------------------------
# A folder, a claim or a closing time that cannot be used
# ---------------------------------------------------------------------------


@BROKEN_FOLDERS
async def test_an_effort_is_not_opened_over_a_broken_efforts_folder(
    tool, shape, fault, remedy
):
    fn, tmp = tool
    folder = _state(tmp) / "efforts"
    folder.parent.mkdir()
    broken_folder(folder, shape)

    result = await _act(fn, "open_effort", goal="g", by="user", record_id=QREC)

    assert result["success"] is False, result
    assert result["message"] == (
        f"open_effort refused: {folder} {fault}, so no effort can be filed in the "
        f"home of protocol 'bgp'. {remedy}. Nothing was written."
    )


@BROKEN_FOLDERS
async def test_an_act_on_a_ticket_names_the_broken_tickets_folder(
    tool, shape, fault, remedy
):
    fn, tmp = tool
    tid = await _open(fn)
    folder = _state(tmp) / "tickets"
    folder.rename(tmp / "kept")
    broken_folder(folder, shape)

    result = await _act(fn, "note", ticket_id=tid, text="x")

    assert result["success"] is False, result
    assert result["message"] == (
        f"note refused: {folder} {fault}, so no ticket can be filed in the home of "
        f"protocol 'bgp'. {remedy}. Nothing was written."
    )


@pytest.mark.parametrize(
    "act, fields",
    [
        ("claim", {}),
        ("close", {"word": "done"}),
        ("note", {"text": "a note"}),
        ("amend_ticket", {"text": "other"}),
    ],
)
async def test_an_act_names_the_folder_its_ticket_cannot_be_written_in(
    tool, monkeypatch, act, fields
):
    fn, tmp = tool
    tid = await _open(fn)
    folder = _state(tmp) / "tickets"
    before, rows = (folder / f"{tid}.yaml").read_bytes(), _rows(tmp)
    deny_writing(monkeypatch, folder)

    result = await _act(fn, act, ticket_id=tid, **fields)

    assert result["success"] is False, result
    assert result["message"] == (
        f"{act} refused: {folder} cannot be written to, so no ticket can be filed in "
        "the home of protocol 'bgp'. Change its permissions or unlock it. Nothing "
        "was written."
    )
    assert (folder / f"{tid}.yaml").read_bytes() == before
    assert _rows(tmp) == rows


@pytest.mark.parametrize(
    "act, fields",
    [
        ("close_effort", {"by": "user", "record_id": QREC}),
        ("set_goal", {"goal": "h", "by": "user", "record_id": QREC}),
        ("amend_effort", {"fog": "f"}),
    ],
)
async def test_an_act_names_the_effort_file_it_cannot_replace(
    tool, monkeypatch, act, fields
):
    fn, tmp = tool
    eid = await _open_effort(fn)
    path = _state(tmp) / "efforts" / f"{eid}.yaml"
    before = path.read_bytes()
    lock_file(monkeypatch, path)

    result = await _act(fn, act, effort_id=eid, **fields)

    assert result["success"] is False, result
    assert result["message"] == (
        f"{act} refused: {path} is locked against any change, so effort {eid} cannot "
        "be written again. Unlock the file. Nothing was written."
    )
    assert path.read_bytes() == before


def _spoil(path: Path, **values: object) -> bytes:
    """Write *values* into a record by hand, whatever their shape; its new bytes."""
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **values}))
    return path.read_bytes()


async def test_a_null_claim_is_no_claim(tool):
    fn, tmp = tool
    tid = await _open(fn)
    path = _state(tmp) / "tickets" / f"{tid}.yaml"
    before, rows = _spoil(path, claim=None), _rows(tmp)

    released = await _act(fn, "release", ticket_id=tid, note="stop here")

    assert released["success"] is False, released
    assert released["message"] == f"release refused: ticket {tid} is not claimed"
    assert (path.read_bytes(), _rows(tmp)) == (before, rows)
    claimed = await _act(fn, "claim", ticket_id=tid)
    assert claimed["success"] is True, claimed
    assert _record(tmp, "tickets", tid)["claim"]["at"] == claimed["at"]


@pytest.mark.parametrize("act", ["claim", "release"])
@pytest.mark.parametrize("claim", ["taken by hand", "", ["s-1"], False])
async def test_a_claim_that_is_no_mapping_is_not_replaced(tool, act, claim):
    fn, tmp = tool
    tid = await _open(fn)
    path = _state(tmp) / "tickets" / f"{tid}.yaml"
    before, rows = _spoil(path, claim=claim), _rows(tmp)
    fields = {"note": "stop here"} if act == "release" else {}

    result = await _act(fn, act, ticket_id=tid, **fields)

    assert result["success"] is False, result
    assert result["message"] == (
        f"{act} refused: ticket {tid} holds a 'claim' that is not a mapping, and it "
        "is not replaced: correct or remove it in the ticket's file"
    )
    assert (path.read_bytes(), _rows(tmp)) == (before, rows)


async def test_an_effort_whose_closing_time_is_null_is_open_and_closes(tool):
    fn, tmp = tool
    eid = await _open_effort(fn)
    _spoil(_state(tmp) / "efforts" / f"{eid}.yaml", closed_at=None)

    result = await _act(fn, "close_effort", effort_id=eid, by="user", record_id=QREC)

    assert result["success"] is True, result
    assert _record(tmp, "efforts", eid)["closed_at"] == result["at"]


@pytest.mark.parametrize(
    "closed_at, why",
    [
        ("", "holds a 'closed_at' that is not a time, and it is not replaced"),
        (False, "holds a 'closed_at' that is not a time, and it is not replaced"),
        ("in the spring", "is already closed"),
        (datetime(2026, 10, 11, 10), "is already closed"),
    ],
    ids=["empty", "false", "text", "unquoted-time"],
)
async def test_a_closing_time_that_is_there_is_not_replaced(tool, closed_at, why):
    fn, tmp = tool
    eid = await _open_effort(fn)
    path = _state(tmp) / "efforts" / f"{eid}.yaml"
    before = _spoil(path, closed_at=closed_at)

    result = await _act(fn, "close_effort", effort_id=eid, by="user", record_id=QREC)

    assert result["success"] is False, result
    assert result["message"].startswith(f"close_effort refused: effort {eid} {why}")
    assert path.read_bytes() == before
