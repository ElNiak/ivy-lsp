"""Tests for the record action resolving each citation's pointer at write time.

A pointer that does not resolve when the act writes it (no such journal row in
the named home or its archive, no such preserved output, determination or file)
is kept, marked ``unresolved`` with the reason, the record is still written, and
the act warns. A journal-row citation carries a copy of the row's payload taken
when it was cited. A citation already marked unresolved by its writer, a check
with no pointer, and a user's question-record citation the engine cannot name a
session for are left as written.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

from ivy_lsp.mcp.tools.record_schema import PRESERVED_DIR
from tests.test_tool_workflow_state import (  # noqa: E402
    MockToolContext,
    _register_and_capture,
)

TAG = {"kind": "requirement_tag", "value": "rfc4271:4.1:marker"}
PAYLOAD = {"status": "PASS", "isolate": "this"}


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


def _journal(tmp_path: Path, event_id: str, payload: dict, home: str = "bgp"):
    state = _state(tmp_path, home)
    state.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": "2026-10-01T10:00:00+00:00",
        "type": "verify_result",
        "workflow": None,
        "phase": None,
        "payload": payload,
        "event_id": event_id,
        "session_id": None,
    }
    (state / "workflow-journal.yaml").write_text(yaml.safe_dump([row]))


def _preserved(tmp_path: Path, sub_kind: str, content: bytes) -> dict:
    digest = hashlib.sha256(content).hexdigest()
    folder = _state(tmp_path) / PRESERVED_DIR / sub_kind
    folder.mkdir(parents=True, exist_ok=True)
    (folder / digest).write_bytes(content)
    return {"digest": digest, "size": len(content), "sub_kind": sub_kind}


async def _act(fn, act: str, protocol: str = "bgp", **state):
    return await fn(action="record", act=act, protocol=protocol, state=state)


async def _determine(fn, citations: list[dict], **over) -> dict:
    fields = {
        "decider": "model",
        "question": "Which marker value does a well-formed header carry?",
        "answer": "All ones",
        "summary": "the marker is all ones",
        "subject": TAG,
        "citations": citations,
    }
    fields.update(over)
    result = await _act(fn, "determine", **fields)
    assert result["success"] is True, result
    return result


def _cited(record: dict, kind: str) -> list[dict]:
    return [c for c in record["citations"] if c["kind"] == kind]


# ---------------------------------------------------------------------------
# A determination's citations
# ---------------------------------------------------------------------------


async def test_a_missing_journal_row_is_kept_marked_unresolved_and_warned(tool):
    fn, tmp_path = tool
    pointer = {"home": "bgp", "event_id": "0123abcd4567"}
    result = await _determine(fn, [{"kind": "journal_row", "pointer": pointer}])

    [cite] = _cited(
        _record(tmp_path, "determinations", result["record_id"]), "journal_row"
    )
    assert cite["pointer"] == pointer
    assert cite["unresolved"].startswith("no event 0123abcd4567 in the bgp journal")
    assert "payload_copy" not in cite
    assert any(
        "journal_row" in w and "cited unresolved" in w and "no event 0123abcd4567" in w
        for w in result["warnings"]
    ), result


async def test_a_journal_row_that_resolves_carries_a_copy_of_its_payload(tool):
    fn, tmp_path = tool
    _journal(tmp_path, "aaaaaaaaaaaa", PAYLOAD)
    pointer = {"home": "bgp", "event_id": "aaaaaaaaaaaa"}
    result = await _determine(fn, [{"kind": "journal_row", "pointer": pointer}])

    [cite] = _cited(
        _record(tmp_path, "determinations", result["record_id"]), "journal_row"
    )
    assert "unresolved" not in cite
    assert cite["payload_copy"] == PAYLOAD
    assert not any("cited unresolved" in w for w in result.get("warnings", []))


async def test_a_journal_row_is_resolved_in_the_home_its_pointer_names(tool):
    fn, tmp_path = tool
    _journal(tmp_path, "bbbbbbbbbbbb", PAYLOAD, home="quic")
    pointer = {"home": "quic", "event_id": "bbbbbbbbbbbb"}
    result = await _determine(fn, [{"kind": "journal_row", "pointer": pointer}])

    [cite] = _cited(
        _record(tmp_path, "determinations", result["record_id"]), "journal_row"
    )
    assert cite["payload_copy"] == PAYLOAD


async def test_a_file_resolves_as_given_and_a_missing_one_is_marked(tool):
    fn, tmp_path = tool
    (tmp_path / "notes.md").write_text("one\ntwo\n")
    result = await _determine(
        fn,
        [
            {"kind": "file", "pointer": {"path": "notes.md", "lines": "2"}},
            {"kind": "file", "pointer": {"path": "gone.md"}},
        ],
    )

    present, missing = _cited(
        _record(tmp_path, "determinations", result["record_id"]), "file"
    )
    assert "unresolved" not in present
    assert present["pointer"] == {"path": "notes.md", "lines": "2"}
    assert missing["unresolved"] == "no file gone.md"


async def test_a_determination_citation_is_resolved_in_its_home(tool):
    fn, tmp_path = tool
    first = await _determine(fn, [])
    result = await _determine(
        fn,
        [
            {
                "kind": "determination",
                "pointer": {"home": "bgp", "id": first["record_id"]},
            },
            {
                "kind": "determination",
                "pointer": {"home": "bgp", "id": "d-00000000beef"},
            },
        ],
    )

    present, missing = _cited(
        _record(tmp_path, "determinations", result["record_id"]), "determination"
    )
    assert "unresolved" not in present
    assert missing["unresolved"] == "no determination d-00000000beef in home bgp"


async def test_a_preserved_output_is_checked_against_the_store(tool):
    fn, tmp_path = tool
    kept = _preserved(tmp_path, "tool_output", b"PASS\n")
    absent = {"digest": "f" * 64, "size": 3, "sub_kind": "tool_output"}
    result = await _determine(
        fn,
        [
            {"kind": "preserved_output", "pointer": kept},
            {"kind": "preserved_output", "pointer": absent},
        ],
    )

    present, missing = _cited(
        _record(tmp_path, "determinations", result["record_id"]), "preserved_output"
    )
    assert "unresolved" not in present
    assert missing["unresolved"] == f"no preserved tool_output {'f' * 64} in home bgp"


async def test_a_checks_unresolvable_pointer_is_marked_on_its_citation(tool):
    fn, tmp_path = tool
    rests_on = {
        "kind": "preserved_output",
        "pointer": {"digest": "e" * 64, "size": 9, "sub_kind": "tool_output"},
    }
    check = {
        "check": "b1",
        "result": "compiled",
        "runner": "tool",
        "access": "full",
        "method": "ivy_compile",
        "pointer": rests_on,
        "names": ["bgp_header.ivy"],
    }
    result = await _determine(
        fn,
        [{"kind": "certification_check", "pointer": check}],
        ai_output="type marker = bv[128]",
    )

    record = _record(tmp_path, "determinations", result["record_id"])
    [b1] = [
        c
        for c in _cited(record, "certification_check")
        if c["pointer"]["check"] == "b1"
    ]
    assert b1["unresolved"] == (
        f"its pointer: no preserved tool_output {'e' * 64} in home bgp"
    )
    assert b1["pointer"] == check
    assert any(
        "certification_check" in w and "cited unresolved" in w
        for w in result["warnings"]
    )


async def test_what_a_writer_already_marked_unresolved_is_left_as_written(tool):
    fn, tmp_path = tool
    result = await _determine(fn, [], ai_output="type marker = bv[128]")

    record = _record(tmp_path, "determinations", result["record_id"])
    [prompt] = [
        c
        for c in _cited(record, "preserved_output")
        if c["pointer"]["sub_kind"] == "prompt"
    ]
    assert prompt["unresolved"] == "not preserved: the record action holds no prompt"
    assert prompt["pointer"] == {"sub_kind": "prompt"}
    not_run = [c for c in _cited(record, "certification_check")]
    assert len(not_run) == 5
    assert all("unresolved" not in c for c in not_run)


# ---------------------------------------------------------------------------
# The other acts that write citations
# ---------------------------------------------------------------------------


async def test_a_withdrawals_citation_is_resolved(tool):
    fn, tmp_path = tool
    target = await _determine(fn, [])
    result = await _act(
        fn,
        "withdraw",
        determination_id=target["record_id"],
        reason="the reading was wrong",
        citations=[{"kind": "file", "pointer": {"path": "gone.md"}}],
    )
    assert result["success"] is True, result

    entry = _record(tmp_path, "determinations", target["record_id"])["history"][-1]
    assert entry["citations"][0]["unresolved"] == "no file gone.md"


async def test_late_evidence_is_resolved_when_attached(tool):
    fn, tmp_path = tool
    target = await _determine(fn, [])
    result = await _act(
        fn,
        "attach",
        determination_id=target["record_id"],
        citations=[
            {
                "kind": "journal_row",
                "pointer": {"home": "bgp", "event_id": "0123abcd4567"},
            }
        ],
    )
    assert result["success"] is True, result

    [cite] = _cited(
        _record(tmp_path, "determinations", target["record_id"]), "journal_row"
    )
    assert cite["at_settling"] is False
    assert cite["unresolved"].startswith("no event 0123abcd4567")


async def test_a_close_cites_resolved_and_a_missing_findings_path_is_marked(tool):
    fn, tmp_path = tool
    target = await _determine(fn, [])
    opened = await _act(fn, "open_ticket", kind="research", text="what does 4.1 say?")
    result = await _act(
        fn,
        "close",
        ticket_id=opened["ticket_id"],
        word="done",
        cites=[target["record_id"], "research/missing-findings.md"],
    )
    assert result["success"] is True, result

    close = _record(tmp_path, "tickets", opened["ticket_id"])["close"]
    determination, findings = close["citations"]
    assert "unresolved" not in determination
    assert findings["unresolved"] == "no file research/missing-findings.md"
    assert any("cited unresolved" in w for w in result["warnings"])


async def test_a_question_row_cited_by_id_alone_is_left_for_the_stamping_hook(tool):
    fn, tmp_path = tool
    result = await _determine(
        fn, [{"kind": "question_record", "pointer": {"row_id": "q0123456789a"}}]
    )

    [cite] = _cited(
        _record(tmp_path, "determinations", result["record_id"]), "question_record"
    )
    assert cite["pointer"] == {"row_id": "q0123456789a"}
    assert "unresolved" not in cite
    assert not any("cited unresolved" in w for w in result.get("warnings", []))


async def test_a_users_question_record_citation_is_left_for_the_stamping_hook(tool):
    fn, tmp_path = tool
    target = await _determine(fn, [])
    result = await _act(
        fn,
        "attach",
        by="user",
        record_id="q0123456789a",
        determination_id=target["record_id"],
        citations=[{"kind": "file", "pointer": {"path": "gone.md"}}],
    )
    assert result["success"] is True, result

    record = _record(tmp_path, "determinations", target["record_id"])
    [question] = _cited(record, "question_record")
    assert question["pointer"] == {"row_id": "q0123456789a"}
    assert "unresolved" not in question
    assert not any("question_record" in w for w in result.get("warnings", []))
