"""Tests for the record action's AI-output citation and certification checks.

``determine`` takes the text the model produced as ``ai_output``, keeps it in
the home's preserved-output store and cites it. A determination that cites a
preserved AI output carries all five certification checks, b1 to b5: each the
outcome a caller cited, or ``not verified`` with its reason, under each check's
fixed runners; and a prompt citation beside the AI output, or one marked not
preserved. ``attach`` appends late evidence to a determination already written.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tests.test_record_determinations import tool  # noqa: F401 -- the fixture
from tests.test_record_determinations import (  # noqa: E402
    _act,
    _determinations,
    _determine,
    _fields,
    _plant,
    _record,
    _rows,
    _state,
)

CHECKS = ("b1", "b2", "b3", "b4", "b5")
NOT_RUN_AT_SETTLING = "not verified: not run at settling"
OUTPUT = "action send_open = {\n    require established;\n}\n"
VERIFY_ROW = {
    "kind": "journal_row",
    "pointer": {"home": "bgp", "event_id": "0123abcd4567"},
}


def _outcome(which: str, by: str, **over) -> dict:
    pointer = {
        "check": which,
        "result": "PASS",
        "runner": by,
        "access": "full",
        "method": "ivy_compile on the changed file",
        "pointer": VERIFY_ROW,
        "names": ["protocol-testing/bgp/bgp_stack/bgp_connection.ivy"],
    }
    pointer.update(over)
    return {"kind": "certification_check", "pointer": pointer}


def _checks(det: dict) -> dict[str, dict]:
    return {
        c["pointer"]["check"]: c["pointer"]
        for c in det["citations"]
        if c["kind"] == "certification_check"
    }


def _sub_kind(det: dict, sub_kind: str) -> list[dict]:
    return [
        c
        for c in det["citations"]
        if c["kind"] == "preserved_output" and c["pointer"].get("sub_kind") == sub_kind
    ]


# ---------------------------------------------------------------------------
# The AI output
# ---------------------------------------------------------------------------


async def test_determine_keeps_the_ai_output_and_cites_it_by_digest(tool):
    fn, tmp = tool
    result = await _determine(fn, ai_output=OUTPUT)
    det = _record(tmp, "determinations", result["determination_id"])
    [ai] = _sub_kind(det, "ai_output")
    digest = hashlib.sha256(OUTPUT.encode("utf-8")).hexdigest()
    assert ai["pointer"] == {
        "digest": digest,
        "size": len(OUTPUT.encode("utf-8")),
        "sub_kind": "ai_output",
    }
    assert "unresolved" not in ai
    stored = _state(tmp) / "preserved" / "ai_output" / digest
    assert stored.read_bytes() == OUTPUT.encode("utf-8")


async def test_an_ai_output_the_store_cannot_keep_is_cited_unresolved(tool):
    fn, tmp = tool
    blocker = _state(tmp) / "preserved" / "ai_output"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("a file where the folder goes")
    result = await _determine(fn, ai_output=OUTPUT)
    det = _record(tmp, "determinations", result["determination_id"])
    [ai] = _sub_kind(det, "ai_output")
    assert ai["pointer"] == {"sub_kind": "ai_output"}
    assert ai["unresolved"].startswith("not preserved: ")
    assert any("AI output" in w and "not preserved" in w for w in result["warnings"])
    assert set(_checks(det)) == set(CHECKS)


async def test_an_empty_ai_output_refuses_the_act(tool):
    fn, tmp = tool
    result = await _act(fn, "determine", **_fields(ai_output="  "))
    assert result["success"] is False
    assert "'ai_output'" in result["message"]
    assert _determinations(tmp) == []


# ---------------------------------------------------------------------------
# The five checks and the prompt
# ---------------------------------------------------------------------------


async def test_a_cited_ai_output_carries_five_checks_not_run_at_settling(tool):
    fn, tmp = tool
    result = await _determine(fn, ai_output=OUTPUT)
    det = _record(tmp, "determinations", result["determination_id"])
    checks = _checks(det)
    assert sorted(checks) == list(CHECKS)
    for check in CHECKS:
        assert checks[check] == {"check": check, "result": NOT_RUN_AT_SETTLING}
    for c in det["citations"]:
        assert c["attached_at"] == result["at"]
        assert c["attached_by"] is None
        assert c["at_settling"] is True


async def test_a_passed_ai_output_citation_carries_the_checks_too(tool):
    fn, tmp = tool
    ai = {
        "kind": "preserved_output",
        "pointer": {"digest": "ab" * 32, "size": 10, "sub_kind": "ai_output"},
    }
    result = await _determine(fn, citations=[ai])
    det = _record(tmp, "determinations", result["determination_id"])
    assert set(_checks(det)) == set(CHECKS)


async def test_a_determination_citing_no_ai_output_carries_no_check(tool):
    fn, tmp = tool
    result = await _determine(fn, citations=[VERIFY_ROW])
    det = _record(tmp, "determinations", result["determination_id"])
    assert _checks(det) == {}
    assert _sub_kind(det, "prompt") == []


async def test_a_given_outcome_is_kept_and_the_other_four_filled(tool):
    fn, tmp = tool
    b2 = _outcome("b2", "model", result="traced", names=["bgp_connection.ivy:42"])
    result = await _determine(fn, ai_output=OUTPUT, citations=[b2])
    det = _record(tmp, "determinations", result["determination_id"])
    checks = _checks(det)
    assert checks["b2"] == b2["pointer"]
    for check in ("b1", "b3", "b4", "b5"):
        assert checks[check]["result"] == NOT_RUN_AT_SETTLING
    assert len([c for c in det["citations"] if c["kind"] == "certification_check"]) == 5


async def test_a_missing_prompt_is_cited_as_not_preserved(tool):
    fn, tmp = tool
    result = await _determine(fn, ai_output=OUTPUT)
    det = _record(tmp, "determinations", result["determination_id"])
    [prompt] = _sub_kind(det, "prompt")
    assert prompt["pointer"] == {"sub_kind": "prompt"}
    assert prompt["unresolved"] == "not preserved: the record action holds no prompt"


async def test_a_passed_prompt_citation_stands_instead(tool):
    fn, tmp = tool
    text = b"verify the marker"
    digest = hashlib.sha256(text).hexdigest()
    stored = _state(tmp) / "preserved" / "prompt" / digest
    stored.parent.mkdir(parents=True)
    stored.write_bytes(text)
    prompt = {
        "kind": "preserved_output",
        "pointer": {"digest": digest, "size": len(text), "sub_kind": "prompt"},
    }
    result = await _determine(fn, ai_output=OUTPUT, citations=[prompt])
    det = _record(tmp, "determinations", result["determination_id"])
    [kept] = _sub_kind(det, "prompt")
    assert kept["pointer"] == prompt["pointer"]
    assert "unresolved" not in kept


# ---------------------------------------------------------------------------
# The runner rule and malformed checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "check, runner, allowed",
    [("b1", "model", "tool"), ("b4", "gate", "user"), ("b5", "user", "tool")],
)
async def test_a_forbidden_runner_reads_not_verified_and_warns(
    tool, check, runner, allowed
):
    fn, tmp = tool
    claim = _outcome(check, runner)
    result = await _determine(fn, ai_output=OUTPUT, citations=[claim])
    det = _record(tmp, "determinations", result["determination_id"])
    assert _checks(det)[check] == {
        "check": check,
        "result": f"not verified: {runner} may not run {check}",
        "runner": runner,
    }
    warning = next(w for w in result["warnings"] if f"may not run {check}" in w)
    assert allowed in warning


@pytest.mark.parametrize(
    "check, runner", [("b2", "model"), ("b3", "gate"), ("b4", "user")]
)
async def test_an_allowed_runner_is_kept(tool, check, runner):
    fn, tmp = tool
    claim = _outcome(check, runner)
    result = await _determine(fn, ai_output=OUTPUT, citations=[claim])
    det = _record(tmp, "determinations", result["determination_id"])
    assert _checks(det)[check] == claim["pointer"]


@pytest.mark.parametrize(
    "over, named",
    [
        ({"check": "b6"}, "check must be one of b1"),
        ({"runner": "critic"}, "runner must be one of user"),
        ({"access": "some"}, "access must be one of full"),
        ({"result": ""}, "result is a non-empty string"),
        ({"names": "one file"}, "names is a non-empty list"),
        (
            {"pointer": {"kind": "journal_row", "pointer": {}}},
            "journal_row citation's pointer",
        ),
        (
            {"pointer": {"kind": "certification_check", "pointer": {}}},
            "pointer is one citation",
        ),
        ({"surplus": 1}, "takes no surplus"),
    ],
)
async def test_a_malformed_check_refuses_the_act(tool, over, named):
    fn, tmp = tool
    claim = _outcome("b2", "model", **over)
    result = await _act(fn, "determine", **_fields(ai_output=OUTPUT, citations=[claim]))
    assert result["success"] is False
    assert named in result["message"]
    assert _determinations(tmp) == []


@pytest.mark.parametrize("missing", ["runner", "access", "method", "pointer"])
async def test_an_outcome_without_all_its_fields_refuses_the_act(tool, missing):
    fn, tmp = tool
    claim = _outcome("b2", "model")
    del claim["pointer"][missing]
    result = await _act(fn, "determine", **_fields(ai_output=OUTPUT, citations=[claim]))
    assert result["success"] is False
    assert missing in result["message"]
    assert _determinations(tmp) == []


async def test_a_given_not_verified_check_holds_its_reason(tool):
    fn, tmp = tool
    claim = {
        "kind": "certification_check",
        "pointer": {"check": "b5", "result": "not verified: no IUT for this layer"},
    }
    result = await _determine(fn, ai_output=OUTPUT, citations=[claim])
    det = _record(tmp, "determinations", result["determination_id"])
    assert _checks(det)["b5"] == claim["pointer"]


async def test_an_outcome_naming_nothing_warns_and_is_kept(tool):
    fn, tmp = tool
    claim = _outcome("b1", "tool")
    del claim["pointer"]["names"]
    result = await _determine(fn, ai_output=OUTPUT, citations=[claim])
    det = _record(tmp, "determinations", result["determination_id"])
    assert _checks(det)["b1"] == claim["pointer"]
    assert any("b1" in w and "names" in w for w in result["warnings"])


async def test_a_check_without_a_cited_ai_output_refuses_the_act(tool):
    fn, tmp = tool
    result = await _act(fn, "determine", **_fields(citations=[_outcome("b1", "tool")]))
    assert result["success"] is False
    assert "AI output" in result["message"]
    assert _determinations(tmp) == []


# ---------------------------------------------------------------------------
# attach: late evidence
# ---------------------------------------------------------------------------


async def test_attach_appends_a_later_outcome_as_late_evidence(tool):
    fn, tmp = tool
    first = await _determine(fn, ai_output=OUTPUT)
    did = first["determination_id"]
    before = _record(tmp, "determinations", did)
    rows = len(_rows(tmp))
    result = await _act(
        fn, "attach", determination_id=did, citations=[_outcome("b1", "tool")]
    )
    assert result["success"] is True, result
    assert result["record_id"] == did
    assert result["determination_id"] == did
    after = _record(tmp, "determinations", did)
    assert after["citations"][: len(before["citations"])] == before["citations"]
    [added] = after["citations"][len(before["citations"]) :]
    assert added["kind"] == "certification_check"
    assert added["pointer"]["result"] == "PASS"
    assert added["at_settling"] is False
    assert added["attached_at"] == result["at"]
    assert added["attached_by"] is None
    assert after["history"] == before["history"]
    assert len(_rows(tmp)) == rows
    assert _determinations(tmp) == [f"{did}.yaml"]


async def test_attach_fills_what_a_cited_ai_output_still_lacks(tool):
    fn, tmp = tool
    ai = {
        "kind": "preserved_output",
        "pointer": {"digest": "ab" * 32, "size": 10, "sub_kind": "ai_output"},
        "attached_at": "2026-10-11T10:00:00+00:00",
        "attached_by": None,
        "at_settling": True,
    }
    did = _plant(tmp, "gate", citations=[ai])
    result = await _act(
        fn, "attach", determination_id=did, citations=[_outcome("b1", "tool")]
    )
    assert result["success"] is True, result
    det = _record(tmp, "determinations", did)
    checks = _checks(det)
    assert checks["b1"]["result"] == "PASS"
    for check in ("b2", "b3", "b4", "b5"):
        assert checks[check]["result"] == NOT_RUN_AT_SETTLING
    assert len(_sub_kind(det, "prompt")) == 1
    assert all(c["at_settling"] is False for c in det["citations"][1:])


async def test_attach_refuses_a_check_where_no_ai_output_is_cited(tool):
    fn, tmp = tool
    first = await _determine(fn, citations=[VERIFY_ROW])
    did = first["determination_id"]
    before = _record(tmp, "determinations", did)
    result = await _act(
        fn, "attach", determination_id=did, citations=[_outcome("b1", "tool")]
    )
    assert result["success"] is False
    assert "AI output" in result["message"]
    assert _record(tmp, "determinations", did) == before


async def test_attach_by_the_user_cites_the_users_answer(tool):
    fn, tmp = tool
    first = await _determine(fn, ai_output=OUTPUT)
    did = first["determination_id"]
    b4 = _outcome("b4", "user", result="the construct matches", names=None)
    del b4["pointer"]["names"]
    result = await _act(
        fn, "attach", determination_id=did, citations=[b4], by="user", record_id="r-1"
    )
    assert result["success"] is True, result
    det = _record(tmp, "determinations", did)
    added = det["citations"][-2:]
    assert [c["kind"] for c in added] == ["question_record", "certification_check"]
    assert added[0]["pointer"] == {"row_id": "r-1"}
    assert {c["attached_by"] for c in added} == {"user"}


@pytest.mark.parametrize(
    "state, named",
    [
        ({"citations": [VERIFY_ROW]}, "determination"),
        (
            {"determination_id": "d-000000000000", "citations": [VERIFY_ROW]},
            "no determination",
        ),
        ({"citations": []}, "'citations'"),
    ],
)
async def test_attach_refuses_without_a_determination_or_citations(tool, state, named):
    fn, tmp = tool
    first = await _determine(fn)
    if "determination_id" not in state and state.get("citations") == []:
        state = {**state, "determination_id": first["determination_id"]}
    result = await _act(fn, "attach", **state)
    assert result["success"] is False
    assert named in result["message"]


# ---------------------------------------------------------------------------
# The dossier reads what the record action wrote
# ---------------------------------------------------------------------------


async def _dossier_text(fn) -> str:
    result = await fn(action="dossier", protocol="bgp")
    assert result.get("success") is True, result
    return Path(result["location"], "dossier.md").read_text(encoding="utf-8")


async def test_the_dossier_reads_a_not_run_check_without_a_runner(tool):
    fn, tmp = tool
    await _determine(fn, ai_output=OUTPUT)
    text = await _dossier_text(fn)
    assert f"  - b1: {NOT_RUN_AT_SETTLING}\n" in text
    assert "None" not in text


async def test_the_dossier_reads_a_later_outcome_over_the_not_run_check(tool):
    fn, tmp = tool
    first = await _determine(fn, ai_output=OUTPUT)
    await _act(
        fn,
        "attach",
        determination_id=first["determination_id"],
        citations=[_outcome("b1", "tool")],
    )
    text = await _dossier_text(fn)
    assert "  - b1: PASS (runner tool, access full)" in text
    assert f"  - b1: {NOT_RUN_AT_SETTLING}" not in text


async def test_the_dossier_reads_a_forbidden_runners_check_without_access(tool):
    fn, tmp = tool
    await _determine(fn, ai_output=OUTPUT, citations=[_outcome("b1", "model")])
    text = await _dossier_text(fn)
    assert "  - b1: not verified: model may not run b1 (runner model)\n" in text
