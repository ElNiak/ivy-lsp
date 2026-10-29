"""Per-action verdicts in the outcome contract and the journal (Engine Landing 22).

A per-action check (``ivy_check action=X``) runs only "external actions must
preserve the invariant" for ``X``; initialization and properties are skipped
(map #9's 33, ruling 2). Its ``check_results`` are keyed by the *isolate*, so
the verdict is computed against the isolate and then relabelled (67 R7):

* PASS carries 33 ruling 2's sentence;
* FAIL, VACUOUS, INCOMPLETE -- and ERROR, by the same reading -- keep their
  detail behind an ``action X of isolate I: `` prefix;
* every per-action verdict carries ``mode: "action"`` and ``subject: X``;
* ``partial`` keeps its one meaning, "the run started and was interrupted";
* a run whose output carries Ivy's own "X is not an exported action of any
  isolate" is ERROR ``unknown_action``, derived from the result itself, so
  the journal writes the same word (controller Ruling 9).

The new names are reached by attribute access, so a missing one fails its own
test rather than the whole module's collection.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from _silent_handlers import find_silent_broad_handlers  # noqa: E402
from ivy import ivy_utils as iu  # noqa: E402

from ivy_lsp.infra.utils.ivy_output import (  # noqa: E402
    extract_error_summary,
    parse_check_results,
    parse_ivy_output,
)
from ivy_lsp.mcp import outcome as oc  # noqa: E402
from ivy_lsp.mcp.tools import verify_journal  # noqa: E402
from ivy_lsp.mcp.tools import workflow_state  # noqa: E402

ACTION = "hold_timer_expired"
ISOLATE = "this"
#: Ends with a period, exactly as map #9's 33 quotes it (controller Ruling 11;
#: the plugin pins this text).
PASS_SENTENCE = (
    "action hold_timer_expired of isolate this preserves the invariants; "
    "initialization and properties were not checked."
)
PREFIX = "action hold_timer_expired of isolate this: "


def _summary(*entries: dict, success: bool = True) -> dict:
    return {
        "success": success,
        "check_results": {"isolate_summary": list(entries)},
    }


#: One ``run_ivy_check``-shaped result per verdict the isolate-scoped
#: computation can reach, with the status and ``partial`` it reaches today.
_SHAPES = {
    "pass": (
        _summary({"name": ISOLATE, "passed": 7, "failed": 0}),
        oc.PASS,
        False,
    ),
    "check_failed": (
        _summary({"name": ISOLATE, "passed": 4, "failed": 2}, success=False),
        oc.FAIL,
        False,
    ),
    # The isolate is in no summary entry: Ivy never entered it.
    "empty_scope": (
        _summary({"name": "iso_a", "passed": 3, "failed": 0}),
        oc.VACUOUS,
        False,
    ),
    # The isolate is listed with no check: Ivy entered it and found nothing to
    # prove (317's R1). This fixture was "empty_scope" until then.
    "no_obligations": (
        _summary(
            {"name": "iso_a", "passed": 3, "failed": 0},
            {"name": ISOLATE, "passed": 0, "failed": 0},
        ),
        oc.VACUOUS,
        False,
    ),
    "timeout": (
        {"success": False, "timed_out": True, "raw_output": ""},
        oc.INCOMPLETE,
        True,
    ),
    "aborted": (
        {
            "success": False,
            "diagnostics": [],
            "error_summary": "",
            "check_results": {"isolate_summary": []},
        },
        oc.INCOMPLETE,
        True,
    ),
    "diagnostic_error": (
        {
            "success": False,
            "diagnostics": [
                {
                    "file": "bgp_verify_error_queue.ivy",
                    "line": 27,
                    "severity": "error",
                    "message": "module frobnicate not found",
                }
            ],
            "error_summary": "bgp_verify_error_queue.ivy:27: module frobnicate "
            "not found",
            "check_results": {"isolate_summary": []},
        },
        oc.FAIL,
        False,
    ),
}


# ---------------------------------------------------------------------------
# compute_verify_outcome(requested_action=)
# ---------------------------------------------------------------------------


def test_a_per_action_pass_on_this_is_pass_not_vacuous():
    """The key case: scope is compared against the isolate, never the action.

    ``check_results`` of a per-action run are keyed by the isolate. Comparing
    the action against them would find it in no ``subjects`` list and make
    every per-action run VACUOUS ``empty_scope``.
    """
    result = _summary({"name": ISOLATE, "passed": 7, "failed": 0})

    out = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)

    assert out["status"] == oc.PASS
    assert out["reason"] is None
    assert out["mode"] == "action"
    assert out["subject"] == ACTION
    assert out["detail"] == PASS_SENTENCE
    assert out["partial"] is False
    assert out["evidence"]["evaluated"] == 7
    # evidence.subjects stays what was evaluated: the isolate (33 ruling 2).
    assert out["evidence"]["subjects"] == [ISOLATE]
    oc.validate(out)


@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_the_action_relabels_the_isolate_verdict_and_changes_nothing_else(shape):
    """Status, reason, evidence and ``partial`` are the isolate-scoped run's."""
    result, status, partial = _SHAPES[shape]
    plain = oc.compute_verify_outcome(result, ISOLATE)
    labelled = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)

    assert plain["status"] == status
    assert labelled["status"] == status
    assert labelled["reason"] == plain["reason"]
    assert labelled["evidence"] == plain["evidence"]
    # partial is True only where it already was: it gains no new meaning.
    assert plain["partial"] is partial
    assert labelled["partial"] is partial
    assert labelled["mode"] == "action"
    assert labelled["subject"] == ACTION
    oc.validate(labelled)


@pytest.mark.parametrize(
    "shape", sorted(s for s in _SHAPES if s not in ("pass", "no_obligations"))
)
def test_a_non_pass_keeps_its_detail_behind_the_action_prefix(shape):
    """FAIL, VACUOUS and INCOMPLETE name the action and keep the detail (R7).

    ``no_obligations`` is left out: 317's R11 gives an action Ivy found nothing
    to prove for its own sentence behind the prefix (pinned below).
    """
    result, _status, _partial = _SHAPES[shape]
    plain = oc.compute_verify_outcome(result, ISOLATE)
    labelled = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)

    assert plain["detail"]
    assert labelled["detail"] == PREFIX + plain["detail"]


def test_a_per_action_empty_scope_names_the_action_as_its_subject():
    """VACUOUS ``empty_scope`` is a per-action verdict too (33 ruling 2)."""
    result, _status, _partial = _SHAPES["empty_scope"]

    out = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)

    assert (out["status"], out["reason"]) == (oc.VACUOUS, "empty_scope")
    assert out["subject"] == ACTION
    assert out["detail"].startswith(PREFIX)
    assert ISOLATE not in out["evidence"]["subjects"]


def test_a_per_action_run_with_nothing_to_prove_names_the_action_as_its_subject():
    """317's R11: the action's own sentence, the isolate under the witness."""
    result, _status, _partial = _SHAPES["no_obligations"]

    out = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)

    assert (out["status"], out["reason"]) == (oc.VACUOUS, "no_obligations")
    assert out["subject"] == ACTION
    assert out["detail"] == PREFIX + "Ivy found nothing to prove for this action"
    assert out["evidence"]["witness"][oc.WITNESS_NO_OBLIGATIONS] == [ISOLATE]
    assert ISOLATE not in out["evidence"]["unevaluated"]


@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_no_requested_action_leaves_the_outcome_unchanged(shape):
    """``requested_action=None`` is today's call, field for field."""
    result, _status, _partial = _SHAPES[shape]

    explicit = oc.compute_verify_outcome(result, ISOLATE, requested_action=None)

    assert explicit == oc.compute_verify_outcome(result, ISOLATE)
    assert "mode" not in explicit


def test_requested_action_is_keyword_only():
    """The positional two-argument call (the plugin's renderer test) stays."""
    result, _status, _partial = _SHAPES["pass"]
    with pytest.raises(TypeError):
        oc.compute_verify_outcome(result, ISOLATE, ACTION)


def test_an_action_without_an_isolate_cannot_be_labelled():
    """The sentence reads "action X of isolate I"; no I, no true sentence."""
    result, _status, _partial = _SHAPES["pass"]
    with pytest.raises(oc.ContractViolation):
        oc.compute_verify_outcome(result, None, requested_action=ACTION)


# ---------------------------------------------------------------------------
# The one labelling route Slice B calls: label_action_scoped
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reason", ["unknown_action", "model_unavailable"])
def test_an_error_is_labelled_like_any_other_non_pass(reason):
    """ERROR takes the same prefix, mode and subject as FAIL/VACUOUS/INCOMPLETE."""
    err = oc.make(
        "ivy_verify",
        oc.ERROR,
        reason=reason,
        detail="hold_timer_expired is not an exported action of any isolate",
    )

    out = oc.label_action_scoped(err, action=ACTION, isolate=ISOLATE)

    assert (out["status"], out["reason"]) == (oc.ERROR, reason)
    assert out["mode"] == "action"
    assert out["subject"] == ACTION
    assert out["detail"] == (
        PREFIX + "hold_timer_expired is not an exported action of any isolate"
    )
    assert out["partial"] is False
    oc.validate(out)


def test_labelling_returns_a_new_envelope_and_leaves_its_input_alone():
    err = oc.make("ivy_verify", oc.ERROR, reason="unknown_action", detail="x")
    before = dict(err)

    out = oc.label_action_scoped(err, action=ACTION, isolate=ISOLATE)

    assert err == before
    assert out is not err


def test_an_empty_detail_reads_as_the_bare_prefix():
    """No dangling ``": "`` when the outcome being labelled said nothing."""
    err = oc.make("ivy_verify", oc.ERROR, reason="model_unavailable")

    out = oc.label_action_scoped(err, action=ACTION, isolate=ISOLATE)

    assert out["detail"] == "action hold_timer_expired of isolate this"


def test_labelling_twice_with_the_same_action_is_a_no_op():
    """B labels what it builds; an already-labelled verdict must not double up."""
    result, _status, _partial = _SHAPES["check_failed"]
    once = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)

    twice = oc.label_action_scoped(once, action=ACTION, isolate=ISOLATE)

    assert twice == once
    assert twice["detail"].count(PREFIX) == 1


def test_relabelling_one_actions_verdict_as_anothers_is_refused():
    result, _status, _partial = _SHAPES["pass"]
    once = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)
    with pytest.raises(oc.ContractViolation):
        oc.label_action_scoped(once, action="other_action", isolate=ISOLATE)


@pytest.mark.parametrize("mode", ["fan_out", "action_fan_out"])
def test_a_fold_is_never_one_actions_verdict(mode):
    """A folded outcome speaks for several runs; it cannot be relabelled as one."""
    folded = oc.make("ivy_verify", oc.FAIL, reason="check_failed", mode=mode)
    with pytest.raises(oc.ContractViolation):
        oc.label_action_scoped(folded, action=ACTION, isolate=ISOLATE)


@pytest.mark.parametrize(
    "action,isolate", [("", ISOLATE), (ACTION, ""), (None, ISOLATE), (ACTION, None)]
)
def test_labelling_needs_both_names(action, isolate):
    err = oc.make("ivy_verify", oc.ERROR, reason="unknown_action", detail="x")
    with pytest.raises(oc.ContractViolation):
        oc.label_action_scoped(err, action=action, isolate=isolate)


def test_the_action_mode_is_named_once():
    assert oc.ACTION_MODE == "action"


# ---------------------------------------------------------------------------
# The two new ERROR reasons
# ---------------------------------------------------------------------------

_NEW_ERROR_REASONS = ("unknown_action", "model_unavailable")


@pytest.mark.parametrize("reason", _NEW_ERROR_REASONS)
def test_the_new_reasons_are_error_reasons_and_never_partial(reason):
    assert reason in oc.REASONS_BY_STATUS[oc.ERROR]
    for status, reasons in oc.REASONS_BY_STATUS.items():
        if status != oc.ERROR:
            assert reason not in reasons
    assert oc.is_partial(reason) is False


@pytest.mark.parametrize("reason", _NEW_ERROR_REASONS)
def test_validate_accepts_the_new_reasons_under_error_only(reason):
    oc.validate(oc.make("ivy_verify", oc.ERROR, reason=reason, detail="x"))
    with pytest.raises(oc.ContractViolation):
        oc.validate(oc.make("ivy_verify", oc.INCOMPLETE, reason=reason))


@pytest.mark.parametrize("reason", _NEW_ERROR_REASONS)
def test_the_tool_error_envelope_accepts_the_new_reasons(reason):
    """``_error_result`` validates the outcome it builds; it must not raise."""
    from ivy_lsp.mcp.tools import _error_result
    from tests.helpers.reply import reply_header

    built = reply_header(
        _error_result(
            {"success": False, "message": "x", "tool": "ivy_verify"}, reason=reason
        )
    )["outcome"]
    assert (built["status"], built["reason"]) == (oc.ERROR, reason)


@pytest.mark.parametrize("reason", _NEW_ERROR_REASONS)
def test_the_journal_reason_enum_carries_the_new_reasons(reason):
    assert reason in workflow_state._EVENT_VALUE_ENUMS["verify_result"]["reason"]


# ---------------------------------------------------------------------------
# ERROR unknown_action, derived inside compute_verify_outcome from Ivy's own
# end-of-run error (controller Ruling 9), so the tool and the journal agree
# ---------------------------------------------------------------------------


def _ivy_unknown_action_line(name: str) -> str:
    """Ivy's error as ``ErrorPrinter`` prints it (``ivy_check.py:949-950``)."""
    return str(iu.IvyError(None, f"{name} is not an exported action of any isolate"))


def _parsed(raw: str) -> dict:
    """A ``run_ivy_check``-shaped result built by the real parsers.

    ``ivy_check`` exits 1 on an ``IvyError``, so ``success`` is False, which is
    what ``run_ivy_check`` computes for a non-zero exit.
    """
    diagnostics = parse_ivy_output(raw)
    check_results = parse_check_results(raw)
    return {
        "success": False,
        "diagnostics": diagnostics,
        "diagnostic_count": len(diagnostics),
        "error_summary": extract_error_summary(raw, diagnostics, check_results),
        "check_results": check_results,
        "raw_output": raw.strip(),
    }


#: The outputs an ``action=`` naming no public action can end with. Ivy prints
#: an empty line before raising; with ``isolate=this`` it may first print the
#: isolate's header, and initializer assertions still run under ``action=``.
_UNKNOWN_ACTION_RUNS = {
    "no_header": lambda: "\n" + _ivy_unknown_action_line(ACTION),
    "isolate_header": lambda: "Isolate this:\n\n" + _ivy_unknown_action_line(ACTION),
    "initializer_checked": lambda: (
        "Isolate this:\n"
        "Any assertions in initializers must be checked ... PASS\n\n"
        + _ivy_unknown_action_line(ACTION)
    ),
    "ext_prefix_in_message": lambda: "\n" + _ivy_unknown_action_line("ext:" + ACTION),
}

_UNKNOWN_ACTION_DETAIL = "hold_timer_expired is not an exported action of any isolate"


def test_ivy_prints_the_message_in_the_form_the_contract_matches():
    """Pins Ivy's own rendering: no location, then ``error: ``."""
    assert _ivy_unknown_action_line(ACTION) == (
        "error: hold_timer_expired is not an exported action of any isolate"
    )


#: Prints a passed check first, so ``extract_error_summary``'s priority 4
#: makes the summary "1/1 checks passed across 1 isolates" and Ivy's message
#: survives only as ``raw_output``'s last line (controller Ruling 12).
_INITIALIZER_CHECKED_PREFIX = (
    "Isolate this:\nAny assertions in initializers must be checked ... PASS\n\n"
)


@pytest.mark.parametrize("run", sorted(_UNKNOWN_ACTION_RUNS))
def test_ivys_unknown_action_error_is_error_unknown_action_not_aborted(run):
    """The reviewer's reproduction: this read INCOMPLETE ``aborted``, partial.

    ``initializer_checked`` is the case Ruling 12 added the third source for:
    its summary is masked, and only ``raw_output``'s last line carries Ivy's
    message.
    """
    result = _parsed(_UNKNOWN_ACTION_RUNS[run]())

    out = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)

    assert (out["status"], out["reason"]) == (oc.ERROR, "unknown_action")
    assert out["partial"] is False
    assert out["mode"] == "action"
    assert out["subject"] == ACTION
    assert out["detail"] == PREFIX + _UNKNOWN_ACTION_DETAIL
    oc.validate(out)


def test_the_journal_derives_the_same_error_word_as_the_tool():
    """verify_journal's contract: the journal and the tool never disagree."""
    result = _parsed(_UNKNOWN_ACTION_RUNS["no_header"]())

    events = verify_journal.verify_result_events(result, ISOLATE, action=ACTION)

    assert events == [
        {
            "status": "ERROR",
            "isolate": ISOLATE,
            "reason": "unknown_action",
            "action": ACTION,
        }
    ]


def test_the_message_is_also_matched_in_an_error_diagnostic():
    """A located rendering parses to a diagnostic; it is the same error."""
    result = _parsed(
        "bgp_verify_error_queue.ivy: line 1: error: "
        "hold_timer_expired is not an exported action of any isolate"
    )
    assert result["diagnostics"]

    out = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)

    assert (out["status"], out["reason"]) == (oc.ERROR, "unknown_action")


def test_known_actions_are_named_in_the_detail():
    """67 R2: "naming the cached actions when any are known"."""
    result = _parsed(_UNKNOWN_ACTION_RUNS["no_header"]())

    out = oc.compute_verify_outcome(
        result,
        ISOLATE,
        requested_action=ACTION,
        known_actions=[
            "bgp_error_subcode.type_bgp_open_error_subcode.handle",
            "keepalive_timer_expired",
        ],
    )

    assert out["detail"] == (
        PREFIX + _UNKNOWN_ACTION_DETAIL + "; known public actions: "
        "bgp_error_subcode.type_bgp_open_error_subcode.handle, "
        "keepalive_timer_expired"
    )


@pytest.mark.parametrize("known", [None, []])
def test_no_known_actions_add_nothing_to_the_detail(known):
    result = _parsed(_UNKNOWN_ACTION_RUNS["no_header"]())

    out = oc.compute_verify_outcome(
        result, ISOLATE, requested_action=ACTION, known_actions=known
    )

    assert out["detail"] == PREFIX + _UNKNOWN_ACTION_DETAIL


@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_known_actions_change_no_other_verdict(shape):
    result, _status, _partial = _SHAPES[shape]

    with_known = oc.compute_verify_outcome(
        result, ISOLATE, requested_action=ACTION, known_actions=["a", "b"]
    )

    assert with_known == oc.compute_verify_outcome(
        result, ISOLATE, requested_action=ACTION
    )


@pytest.mark.parametrize(
    "name_in_message",
    ["other_action", "my_hold_timer_expired", "hold_timer_expired_2"],
)
def test_another_actions_name_in_the_message_is_not_this_actions_error(
    name_in_message,
):
    result = _parsed("\n" + _ivy_unknown_action_line(name_in_message))

    out = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)

    assert (out["status"], out["reason"]) == (oc.INCOMPLETE, "aborted")


@pytest.mark.parametrize(
    "last_line",
    [
        "error: hold_timer_expired is not an exported action of any isolate, so",
        "error: hold_timer_expired is not an exported action",
        "warning: hold_timer_expired is not an exported action of any isolate",
        "hold_timer_expired is not an exported action of any isolate",
    ],
    ids=["trailing_text", "truncated", "warning", "no_error_prefix"],
)
@pytest.mark.parametrize(
    "before",
    ["\n", _INITIALIZER_CHECKED_PREFIX],
    ids=["summary_is_the_line", "summary_masked_raw_output_only"],
)
def test_a_looser_form_is_not_ivys_message(before, last_line):
    """Ivy's exact form only; a substring or near miss is not this error.

    Run with the summary masked too, so the ``raw_output`` route alone is held
    to the same exact form.
    """
    result = _parsed(before + last_line)

    out = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)

    assert out["status"] != oc.ERROR


@pytest.mark.parametrize(
    "before",
    ["\n", _INITIALIZER_CHECKED_PREFIX],
    ids=["summary_is_the_later_line", "summary_masked"],
)
def test_the_sentence_on_a_non_final_line_does_not_trigger(before):
    """Only the LAST non-empty line of ``raw_output`` counts (Ruling 12)."""
    result = _parsed(
        before + _ivy_unknown_action_line(ACTION) + "\nsome later output\n\n"
    )

    out = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)

    assert out["status"] != oc.ERROR
    assert (out["status"], out["reason"]) == (oc.INCOMPLETE, "aborted")


def test_without_requested_action_the_same_output_is_unchanged_from_today():
    """The derivation needs the action: the no-action word stays aborted."""
    result = _parsed(_UNKNOWN_ACTION_RUNS["no_header"]())

    out = oc.compute_verify_outcome(result, ISOLATE)

    assert (out["status"], out["reason"], out["partial"]) == (
        oc.INCOMPLETE,
        "aborted",
        True,
    )
    assert "mode" not in out
    assert verify_journal.verify_result_events(result, ISOLATE) == [
        {"status": "INCOMPLETE", "isolate": ISOLATE, "reason": "aborted"}
    ]


def test_a_timed_out_run_stays_a_timeout():
    """A run killed before its end never printed the end-of-run error."""
    result = _parsed(
        "bgp_verify_error_queue.ivy: line 1: error: "
        "hold_timer_expired is not an exported action of any isolate"
    )
    result["timed_out"] = True

    out = oc.compute_verify_outcome(result, ISOLATE, requested_action=ACTION)

    assert (out["status"], out["reason"]) == (oc.INCOMPLETE, "timeout")


# ---------------------------------------------------------------------------
# verify_result_events / _payload: action and seed on the journal row
# ---------------------------------------------------------------------------


def test_every_event_of_an_action_scoped_run_carries_the_action():
    """Two events, one PASS and one trailing VACUOUS; both name the action."""
    result, _status, _partial = _SHAPES["empty_scope"]

    events = verify_journal.verify_result_events(result, ISOLATE, action=ACTION)

    assert events == [
        {"status": "PASS", "isolate": "iso_a", "action": ACTION},
        {
            "status": "VACUOUS",
            "isolate": ISOLATE,
            "reason": "empty_scope",
            "action": ACTION,
        },
    ]


def test_a_run_level_word_carries_the_action_and_a_non_zero_seed():
    result, _status, _partial = _SHAPES["timeout"]

    events = verify_journal.verify_result_events(result, ISOLATE, action=ACTION, seed=7)

    assert events == [
        {
            "status": "INCOMPLETE",
            "isolate": ISOLATE,
            "reason": "timeout",
            "action": ACTION,
            "seed": 7,
        }
    ]


@pytest.mark.parametrize("seed", [None, 0])
def test_seed_zero_or_none_is_never_journalled(seed):
    """Ivy's default seed is 0, so seed=0 and seed=None are the same run."""
    result, _status, _partial = _SHAPES["pass"]

    events = verify_journal.verify_result_events(
        result, ISOLATE, action=ACTION, seed=seed
    )

    assert events == [{"status": "PASS", "isolate": ISOLATE, "action": ACTION}]


def test_a_seeded_whole_isolate_run_carries_the_seed_and_no_action():
    """Seed is gated on non-zero alone (33 ruling 3), not on an action."""
    result, _status, _partial = _SHAPES["pass"]

    events = verify_journal.verify_result_events(result, ISOLATE, seed=3)

    assert events == [{"status": "PASS", "isolate": ISOLATE, "seed": 3}]


@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_no_action_and_no_seed_leave_the_payload_unchanged(shape):
    result, _status, _partial = _SHAPES[shape]

    explicit = verify_journal.verify_result_events(
        result, ISOLATE, action=None, seed=None
    )

    assert explicit == verify_journal.verify_result_events(result, ISOLATE)
    assert all("action" not in e and "seed" not in e for e in explicit)


@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_the_status_per_event_is_still_the_isolates(shape):
    """On a run Ivy did not refuse the action of, the action only relabels."""
    result, _status, _partial = _SHAPES[shape]

    plain = verify_journal.verify_result_events(result, ISOLATE)
    scoped = verify_journal.verify_result_events(result, ISOLATE, action=ACTION)

    assert [(e["status"], e["isolate"], e.get("reason")) for e in scoped] == [
        (e["status"], e["isolate"], e.get("reason")) for e in plain
    ]


def test_events_take_action_and_seed_by_keyword_only():
    result, _status, _partial = _SHAPES["pass"]
    with pytest.raises(TypeError):
        verify_journal.verify_result_events(result, ISOLATE, ACTION)


# ---------------------------------------------------------------------------
# journal_verify_result, end to end into a tmp protocol journal
# (helpers follow tests/test_verify_journal.py)
# ---------------------------------------------------------------------------


@dataclass
class _Ctx:
    root: str
    active_workspace: Any = None
    include_resolver: Any = field(default_factory=MagicMock)


def _state_dir(tmp_path: Path, protocol: str = "bgp") -> str:
    state = tmp_path / "protocol-testing" / protocol / ".panther-ivy"
    state.mkdir(parents=True)
    return str(state)


def _activate(state_path: str) -> None:
    with open(os.path.join(state_path, "active-workflow"), "w") as f:
        yaml.safe_dump({"workflow": "refine", "phase": "verify"}, f)


def _journal_payloads(state_path: str) -> list[dict]:
    path = os.path.join(state_path, "workflow-journal.yaml")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [e["payload"] for e in (yaml.safe_load(f) or [])]


def test_journal_verify_result_takes_action_and_seed_by_keyword_only(tmp_path):
    """``protocol`` stays the fifth positional; a sixth positional is refused."""
    result, _status, _partial = _SHAPES["pass"]
    with pytest.raises(TypeError):
        verify_journal.journal_verify_result(
            _Ctx(root=str(tmp_path)), "x.ivy", ISOLATE, result, "bgp", ACTION
        )


def test_an_action_scoped_run_is_journalled_with_its_action(tmp_path):
    state_path = _state_dir(tmp_path)
    _activate(state_path)
    result, _status, _partial = _SHAPES["pass"]
    result = json.loads(json.dumps(result))

    warnings = verify_journal.journal_verify_result(
        _Ctx(root=str(tmp_path)),
        "protocol-testing/bgp/bgp_tests/verification/bgp_verify_error_queue.ivy",
        ISOLATE,
        result,
        "bgp",
        action=ACTION,
        seed=5,
    )

    assert warnings == []
    assert _journal_payloads(state_path) == [
        {"status": "PASS", "isolate": ISOLATE, "action": ACTION, "seed": 5}
    ]
    assert len(result["journal_event_ids"]) == 1


# ---------------------------------------------------------------------------
# workflow_state: the verify_result schema
# ---------------------------------------------------------------------------


def test_the_verify_result_schema_lists_action_and_seed_as_optional():
    schema = workflow_state._EVENT_PAYLOAD_SCHEMA["verify_result"]
    assert schema["required"] == ("status", "isolate")
    assert {"action", "seed"} <= set(schema["optional"])


@dataclass
class _ToolCtx:
    """Mirrors tests/test_mcp_journal_payload_validation.py's MockToolContext."""

    root: str
    active_workspace: Any = None
    workspace_groups: dict = field(default_factory=dict)
    include_resolver: Any = field(default_factory=MagicMock)

    def build_context_metadata(self) -> dict:
        return {}


def _workflow_tool(tmp_path: Path):
    (tmp_path / "protocol-testing" / "bgp").mkdir(parents=True)
    ctx = _ToolCtx(root=str(tmp_path))
    mcp = MagicMock()
    captured = []

    def capture_tool():
        def decorator(fn):
            captured.append(fn)
            return fn

        return decorator

    mcp.tool = capture_tool
    workflow_state.register_workflow_state_tools(mcp, ctx)
    assert len(captured) == 1
    return captured[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"status": "PASS", "isolate": ISOLATE, "action": ACTION, "seed": 5},
        {
            "status": "ERROR",
            "isolate": ISOLATE,
            "reason": "unknown_action",
            "action": ACTION,
        },
        {"status": "ERROR", "isolate": ISOLATE, "reason": "model_unavailable"},
    ],
    ids=["action_and_seed", "unknown_action", "model_unavailable"],
)
async def test_an_action_scoped_verify_result_appends_with_no_warning(
    tmp_path, payload
):
    """No "undocumented" key warning, no out-of-vocabulary reason warning."""
    tool_fn = _workflow_tool(tmp_path)

    result = await tool_fn(
        action="append_journal",
        event_type="verify_result",
        state=json.dumps(payload),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" not in result


# ---------------------------------------------------------------------------
# Map #9's 16 ruling 1: no silent broad except in a file this slice touches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "relpath",
    [
        ("mcp", "outcome.py"),
        ("mcp", "tools", "verify_journal.py"),
        ("mcp", "tools", "workflow_state.py"),
    ],
    ids=["outcome.py", "verify_journal.py", "workflow_state.py"],
)
def test_touched_file_has_no_silent_broad_handlers(relpath):
    path = os.path.join(os.path.dirname(__file__), "..", "ivy_lsp", *relpath)
    assert find_silent_broad_handlers(path) == []
