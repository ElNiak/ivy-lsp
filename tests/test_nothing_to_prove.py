"""What ivy_verify answers for an isolate, or an action, Ivy finds nothing to prove in.

Ivy enters such an isolate -- it prints the ``Isolate X:`` header -- and lists no
property, invariant or assertion, as for bgp's five ``*_serdes.iso`` isolates that hold
native-code serializers only. These tests pin the engine's half of that reading
(Engine Landing 317's rulings; the glossary's **Nothing to prove**):

1. a run on such an isolate reads VACUOUS ``no_obligations``, its name under
   ``evidence.witness.no_obligations``; a name Ivy never entered stays ``empty_scope``;
2. a whole-file run lists its zero-check entries under the same key, never in
   ``unevaluated``;
3. a fan-out passes over them: PASS over the isolates that discharged checks, VACUOUS
   only when every unit is empty, and a refutation, an error, a timeout and a skipped
   tail still outrank them; the per-action fold alike, by action;
4. the fold's detail names them in one clause, the merged ``error_summary`` does not;
5. the journal: a single run on such an isolate writes a VACUOUS ``no_obligations`` row,
   a fan-out's empty sub-run writes none and its warning names it.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from ivy_lsp.infra.utils.ivy_output import parse_check_results
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import verification, verify_journal
from ivy_lsp.mcp.tools.verify_journal import journal_verify_result, verify_result_events
from tests.test_action_fan_out import _by_action, _fan_out, _registered_with_probe
from tests.test_isolate_fanout import _check_run as _isolate_run
from tests.test_isolate_fanout import _payload, _register, _stub_checks, _timeout_run
from tests.test_per_action_verify import _check_run as _action_run
from tests.test_per_action_verify import _checkable
from tests.test_verify_journal import _activate, _Ctx, _journal_entries, _state_dir

pytestmark = pytest.mark.unit

SERDES = "bgp_open_message_serdes.iso"
_CAVEAT = "preserve the invariants; initialization and properties were not checked."
_NOT_JOURNALLED = "verify_result not journalled: "


def _entry(name: str, passed: int = 0, failed: int = 0) -> dict:
    return {"name": name, "passed": passed, "failed": failed, "by_type": {}}


def _completed(*entries: dict) -> dict:
    """A completed ``run_ivy_check`` result over *entries*."""
    failed = sum(e["failed"] for e in entries)
    return {
        "success": failed == 0,
        "check_results": {
            "total": sum(e["passed"] + e["failed"] for e in entries),
            "passed": sum(e["passed"] for e in entries),
            "failed": failed,
            "isolate_summary": list(entries),
            "failed_checks": [],
        },
        "raw_output": "".join(f"Isolate {e['name']}:\n" for e in entries) + "OK\n",
        "duration_seconds": 0.01,
    }


def _witness(out: dict) -> list:
    return (out["evidence"].get("witness") or {}).get("no_obligations", [])


# ---------------------------------------------------------------------------
# 1. The sub-run: entered and empty, or never entered (R1, R11)
# ---------------------------------------------------------------------------


def test_an_isolate_ivy_entered_with_no_check_holds_nothing_to_prove():
    out = _outcome.compute_verify_outcome(_completed(_entry(SERDES)), SERDES)
    assert (out["status"], out["reason"]) == (_outcome.VACUOUS, "no_obligations")
    assert out["detail"] == (
        f"isolate '{SERDES}' holds nothing to prove: Ivy checked it and found no "
        "property, invariant or assertion"
    )
    assert out["subject"] == SERDES
    assert _witness(out) == [SERDES]
    assert out["evidence"]["unevaluated"] == []
    assert out["evidence"]["subjects"] == []
    _outcome.validate(out)


def test_a_name_ivy_never_entered_is_still_never_evaluated():
    """A misspelt name: no summary entry carries it, so it stays empty_scope."""
    out = _outcome.compute_verify_outcome(_completed(), "no_such.iso")
    assert (out["status"], out["reason"]) == (_outcome.VACUOUS, "empty_scope")
    assert out["detail"] == (
        "isolate 'no_such.iso' was never evaluated; 0 check(s) ran on other isolates"
    )
    assert out["subject"] == "no_such.iso"
    assert _witness(out) == []


def test_an_extract_prints_no_header_and_stays_empty_scope():
    """Code Deslop 66's stage 1: ``ivy_check isolate=iso_x`` prints ``OK`` alone."""
    result = {
        "success": True,
        "check_results": parse_check_results("OK\n"),
        "raw_output": "OK\n",
    }
    out = _outcome.compute_verify_outcome(result, "iso_x")
    assert (out["status"], out["reason"]) == (_outcome.VACUOUS, "empty_scope")
    assert _witness(out) == []


def test_a_per_action_run_with_nothing_to_prove_reads_r11s_action_form():
    result = _completed(_entry("c"))
    out = _outcome.compute_verify_outcome(result, "c", requested_action="go")
    assert (out["status"], out["reason"]) == (_outcome.VACUOUS, "no_obligations")
    assert out["detail"] == (
        "action go of isolate c: Ivy found nothing to prove for this action"
    )
    assert (out["mode"], out["subject"]) == ("action", "go")
    assert _witness(out) == ["c"]
    assert out["evidence"]["unevaluated"] == []


def test_a_per_action_run_on_a_name_never_entered_stays_empty_scope():
    out = _outcome.compute_verify_outcome(_completed(), "c", requested_action="go")
    assert (out["status"], out["reason"]) == (_outcome.VACUOUS, "empty_scope")
    assert out["detail"] == (
        "action go of isolate c: isolate 'c' was never evaluated; "
        "0 check(s) ran on other isolates"
    )


# ---------------------------------------------------------------------------
# 2. The whole-file reading (R3)
# ---------------------------------------------------------------------------


def test_a_whole_file_run_names_its_zero_check_entries_under_the_witness():
    result = _completed(_entry("idx.iso", passed=5), _entry(SERDES), _entry("this"))
    out = _outcome.compute_verify_outcome(result, None)
    assert out["status"] == _outcome.PASS
    assert out["evidence"]["subjects"] == ["idx.iso"]
    assert _witness(out) == [SERDES, "this"]
    assert out["evidence"]["unevaluated"] == []
    _outcome.validate(out)


def test_an_all_empty_whole_file_run_is_vacuous_with_the_names_listed():
    out = _outcome.compute_verify_outcome(
        _completed(_entry(SERDES), _entry("this")), None
    )
    assert (out["status"], out["reason"]) == (_outcome.VACUOUS, "no_obligations")
    assert out["detail"] == "the run completed but evaluated no checks"
    assert _witness(out) == [SERDES, "this"]
    assert out["evidence"]["unevaluated"] == []


def test_a_run_with_nothing_in_its_summary_carries_no_witness_key():
    out = _outcome.compute_verify_outcome(_completed(), None)
    assert (out["status"], out["reason"]) == (_outcome.VACUOUS, "no_obligations")
    assert "no_obligations" not in out["evidence"]["witness"]


# ---------------------------------------------------------------------------
# 3. The clause both folds and the plugin's verdict line build (P2, R12)
# ---------------------------------------------------------------------------


def test_the_clause_names_every_unit_by_default():
    clause = _outcome.nothing_to_prove_clause(["a.iso", "b.iso"], "isolate")
    assert clause == "2 isolate(s) held nothing to prove: a.iso, b.iso"


def test_the_clause_cut_at_three_counts_the_rest():
    names = ["a", "b", "c", "d", "e"]
    assert _outcome.nothing_to_prove_clause(names, "action", limit=3) == (
        "5 action(s) held nothing to prove: a, b, c, +2 more"
    )
    assert _outcome.nothing_to_prove_clause(names[:3], "isolate", limit=3) == (
        "3 isolate(s) held nothing to prove: a, b, c"
    )


# ---------------------------------------------------------------------------
# 4. The isolate fold (R2, P1, P2)
# ---------------------------------------------------------------------------


def _sub(name: str, passed: int = 0, failed: int = 0) -> tuple[str, dict]:
    return name, _outcome.compute_verify_outcome(
        _completed(_entry(name, passed, failed)), name
    )


def test_a_fold_of_a_passing_and_an_empty_isolate_is_a_pass_naming_it():
    out = verification._fold_fan_out_outcome(
        [_sub("idx.iso", passed=5), _sub(SERDES)], []
    )
    assert out["status"] == _outcome.PASS
    assert out["reason"] is None
    assert out["detail"] == f"1 isolate(s) held nothing to prove: {SERDES}"
    assert out["evidence"]["subjects"] == ["idx.iso"]
    assert _witness(out) == [SERDES]
    assert out["evidence"]["unevaluated"] == ["this"]
    assert out["evidence"]["evaluated"] == 5
    _outcome.validate(out)


def test_an_all_empty_fold_is_vacuous_no_obligations():
    out = verification._fold_fan_out_outcome([_sub("a.iso"), _sub("b.iso")], [])
    assert (out["status"], out["reason"]) == (_outcome.VACUOUS, "no_obligations")
    assert out["detail"] == "2 isolate(s) held nothing to prove: a.iso, b.iso"
    assert _witness(out) == ["a.iso", "b.iso"]
    assert out["evidence"]["unevaluated"] == ["this"]


def test_a_skipped_tail_outranks_an_all_empty_fold():
    out = verification._fold_fan_out_outcome([_sub("a.iso")], ["b.iso"])
    assert (out["status"], out["reason"]) == (_outcome.INCOMPLETE, "timeout")
    assert "b.iso" in out["evidence"]["unevaluated"]
    assert _witness(out) == ["a.iso"]


def test_a_skipped_tail_outranks_a_pass_with_an_empty_isolate():
    out = verification._fold_fan_out_outcome(
        [_sub("a.iso", passed=2), _sub("b.iso")], ["c.iso"]
    )
    assert (out["status"], out["reason"]) == (_outcome.INCOMPLETE, "timeout")
    assert _witness(out) == ["b.iso"]


def test_a_refutation_outranks_an_empty_isolate_which_leaves_the_reason_list():
    out = verification._fold_fan_out_outcome(
        [_sub("f.iso", passed=1, failed=1), _sub(SERDES)], []
    )
    assert (out["status"], out["reason"]) == (_outcome.FAIL, "check_failed")
    assert out["detail"] == (
        f"f.iso: check_failed; 1 isolate(s) held nothing to prove: {SERDES}"
    )
    assert _witness(out) == [SERDES]
    assert SERDES not in out["evidence"]["unevaluated"]


async def test_through_the_tool_a_pass_and_an_empty_isolate_pass_with_no_error_summary(
    tmp_path,
):
    """The real merge: ``success`` follows the folded PASS, and P1's summary."""
    names = ["idx.iso", "bgp_keepalive_message_serdes.iso", SERDES]
    ivy_verify, _ = _register(tmp_path, names)
    stub = _stub_checks(
        {
            "idx.iso": _isolate_run("idx.iso", passed=5),
            "bgp_keepalive_message_serdes.iso": _isolate_run(
                "bgp_keepalive_message_serdes.iso", passed=0
            ),
            SERDES: _isolate_run(SERDES, passed=0),
        }
    )
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", fan_out=True))

    out = data["outcome"]
    assert out["status"] == _outcome.PASS
    assert data["success"] is True
    assert data["error_summary"] == ""
    assert _witness(out) == ["bgp_keepalive_message_serdes.iso", SERDES]
    assert out["evidence"]["unevaluated"] == ["this"]
    assert out["detail"] == (
        "2 isolate(s) held nothing to prove: bgp_keepalive_message_serdes.iso, "
        f"{SERDES}"
    )


async def test_through_the_tool_a_timeout_beside_an_empty_isolate_is_incomplete(
    tmp_path,
):
    ivy_verify, _ = _register(tmp_path, ["a.iso", "b.iso"])
    stub = _stub_checks(
        {"a.iso": _isolate_run("a.iso", passed=0), "b.iso": _timeout_run("b.iso")}
    )
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", fan_out=True))
    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.INCOMPLETE, "timeout")
    assert _witness(out) == ["a.iso"]
    assert "b.iso" in out["evidence"]["unevaluated"]
    assert "a.iso" not in data["error_summary"]


# ---------------------------------------------------------------------------
# 5. The per-action fold (R4, R10, P2)
# ---------------------------------------------------------------------------


async def test_the_action_fold_passes_over_an_action_with_nothing_to_prove(tmp_path):
    ivy_verify, _, _ = await _registered_with_probe(
        tmp_path, {"c": _checkable("a", "b")}
    )
    stub = _by_action({"a": _action_run("c"), "b": _action_run("c", passed=0)})
    data = await _fan_out(ivy_verify, stub)
    out = data["outcome"]
    assert (out["status"], out["mode"]) == (_outcome.PASS, "action_fan_out")
    assert out["detail"] == (
        f"the public actions of isolate c {_CAVEAT} "
        "1 action(s) held nothing to prove: b"
    )
    assert out["evidence"]["subjects"] == ["a"]
    assert _witness(out) == ["b"]
    assert out["evidence"]["unevaluated"] == []
    assert data["success"] is True
    assert data["error_summary"] == ""


async def test_an_action_fold_with_every_action_empty_is_vacuous(tmp_path):
    ivy_verify, _, _ = await _registered_with_probe(
        tmp_path, {"c": _checkable("a", "b")}
    )
    stub = _by_action(
        {"a": _action_run("c", passed=0), "b": _action_run("c", passed=0)}
    )
    data = await _fan_out(ivy_verify, stub)
    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.VACUOUS, "no_obligations")
    assert out["detail"] == (
        "the public actions of isolate c: 2 action(s) held nothing to prove: a, b"
    )
    assert _witness(out) == ["a", "b"]
    assert out["evidence"]["unevaluated"] == []


# ---------------------------------------------------------------------------
# 6. The journal (R7)
# ---------------------------------------------------------------------------


def test_a_single_run_on_an_empty_isolate_journals_vacuous_no_obligations():
    assert verify_result_events(_completed(_entry(SERDES)), SERDES) == [
        {"status": "VACUOUS", "isolate": SERDES, "reason": "no_obligations"}
    ]


def test_a_single_per_action_run_with_nothing_to_prove_journals_its_action():
    assert verify_result_events(_completed(_entry("c")), "c", action="go") == [
        {
            "status": "VACUOUS",
            "isolate": "c",
            "reason": "no_obligations",
            "action": "go",
        }
    ]


def test_a_fan_out_sub_run_on_an_empty_isolate_writes_no_row_and_names_it(
    tmp_path: Path,
):
    state_path = _state_dir(tmp_path)
    _activate(state_path)
    result = _completed(_entry(SERDES))
    warnings = journal_verify_result(
        _Ctx(root=str(tmp_path)),
        "protocol-testing/bgp/bgp_tests/x.ivy",
        SERDES,
        result,
        "bgp",
        fan_out_sub_run=True,
    )
    assert warnings == [f"{_NOT_JOURNALLED}isolate '{SERDES}' holds nothing to prove"]
    assert _journal_entries(state_path) == []
    assert "journal_event_ids" not in result


def test_a_per_action_fan_out_sub_run_with_nothing_to_prove_names_its_action(
    tmp_path: Path,
):
    state_path = _state_dir(tmp_path)
    _activate(state_path)
    warnings = journal_verify_result(
        _Ctx(root=str(tmp_path)),
        "protocol-testing/bgp/bgp_tests/x.ivy",
        "c",
        _completed(_entry("c")),
        "bgp",
        action="b",
        fan_out_sub_run=True,
    )
    assert warnings == [
        f"{_NOT_JOURNALLED}action b of isolate c holds nothing to prove"
    ]
    assert _journal_entries(state_path) == []


def test_a_fan_out_sub_run_with_checks_still_journals_its_rows(tmp_path: Path):
    state_path = _state_dir(tmp_path)
    _activate(state_path)
    warnings = journal_verify_result(
        _Ctx(root=str(tmp_path)),
        "protocol-testing/bgp/bgp_tests/x.ivy",
        "idx.iso",
        _completed(_entry("idx.iso", passed=3)),
        "bgp",
        fan_out_sub_run=True,
    )
    assert warnings == []
    assert [e["payload"] for e in _journal_entries(state_path)] == [
        {"status": "PASS", "isolate": "idx.iso"}
    ]


async def test_the_isolate_fan_out_journals_each_sub_run_as_a_sub_run(tmp_path):
    """Both empties are warned about by name; the dedupe keeps one each."""
    ivy_verify, _ = _register(tmp_path, ["idx.iso", "a.iso", "b.iso"])
    stub = _stub_checks(
        {
            "idx.iso": _isolate_run("idx.iso", passed=2),
            "a.iso": _isolate_run("a.iso", passed=0),
            "b.iso": _isolate_run("b.iso", passed=0),
        }
    )
    calls: list[dict] = []
    real = verify_journal.journal_verify_result

    def _spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
        patch.object(verify_journal, "journal_verify_result", _spy),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", fan_out=True))

    assert [c.get("fan_out_sub_run") for c in calls] == [True, True, True]
    warnings = data["warnings"]
    assert f"{_NOT_JOURNALLED}isolate 'a.iso' holds nothing to prove" in warnings
    assert f"{_NOT_JOURNALLED}isolate 'b.iso' holds nothing to prove" in warnings


async def test_the_action_fan_out_journals_each_sub_run_as_a_sub_run(tmp_path):
    ivy_verify, _, _ = await _registered_with_probe(
        tmp_path, {"c": _checkable("a", "b")}
    )
    stub = _by_action({"a": _action_run("c"), "b": _action_run("c", passed=0)})
    calls: list[dict] = []
    real = verify_journal.journal_verify_result

    def _spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    with patch.object(verify_journal, "journal_verify_result", _spy):
        data = await _fan_out(ivy_verify, stub)

    assert [c.get("fan_out_sub_run") for c in calls] == [True, True]
    assert (
        f"{_NOT_JOURNALLED}action b of isolate c holds nothing to prove"
        in data["warnings"]
    )
