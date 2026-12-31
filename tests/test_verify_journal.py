"""Tests for the deterministic verify_result producer (spec 2026-09-05)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from ivy_lsp.mcp.tools import verify_journal
from ivy_lsp.mcp.tools.verify_journal import (  # noqa: E402
    ALL_ISOLATES,
    journal_cancelled_verify,
    journal_verify_result,
    unevaluated_isolates,
    verify_result_events,
)
from tests.helpers.journal_state import (
    JournalContext,
    activate_workflow,
    journal_entries,
    journal_state_dir,
)


def _result(summary: list[dict], *, timed_out: bool = False) -> dict:
    failed = sum(e.get("failed", 0) for e in summary)
    result = {
        "success": failed == 0 and not timed_out,
        "check_results": {
            "total": sum(e.get("passed", 0) + e.get("failed", 0) for e in summary),
            "passed": sum(e.get("passed", 0) for e in summary),
            "failed": failed,
            "isolate_summary": summary,
            "failed_checks": [],
        },
        "duration_seconds": 1.5,
    }
    if timed_out:
        result["timed_out"] = True
    return result


def test_all_pass_yields_one_pass_per_isolate() -> None:
    summary = [
        {"name": "iso_a", "passed": 3, "failed": 0, "by_type": {}},
        {"name": "iso_b", "passed": 1, "failed": 0, "by_type": {}},
    ]
    assert verify_result_events(_result(summary), None) == [
        {"status": "PASS", "isolate": "iso_a"},
        {"status": "PASS", "isolate": "iso_b"},
    ]


def test_failed_isolate_yields_fail_others_pass() -> None:
    summary = [
        {"name": "iso_a", "passed": 3, "failed": 0, "by_type": {}},
        {"name": "iso_b", "passed": 0, "failed": 2, "by_type": {}},
    ]
    assert verify_result_events(_result(summary), None) == [
        {"status": "PASS", "isolate": "iso_a"},
        {"status": "FAIL", "isolate": "iso_b", "reason": "check_failed"},
    ]


def test_empty_summary_yields_nothing() -> None:
    assert verify_result_events(_result([]), None) == []


def test_missing_check_results_is_an_aborted_run_under_all() -> None:
    """No ``check_results`` at all is a run that died: INCOMPLETE / aborted."""
    assert verify_result_events({"success": False, "error_summary": "boom"}, None) == [
        {"status": "INCOMPLETE", "isolate": ALL_ISOLATES, "reason": "aborted"}
    ]


def test_timeout_with_requested_isolate_yields_one_incomplete() -> None:
    """INCOMPLETE / timeout is the word ``compute_verify_outcome`` gives this run."""
    result = _result([], timed_out=True)
    assert verify_result_events(result, "iso_a") == [
        {"status": "INCOMPLETE", "isolate": "iso_a", "reason": "timeout"}
    ]


def test_timeout_without_requested_isolate_yields_one_incomplete_under_all() -> None:
    """An un-narrowed run has no isolate to name, so its word goes under ``*``.

    Measured 2026-09-10: 27 completed un-narrowed ``ivy_verify`` runs had
    produced zero ``verify_result`` events, so PROJECT.md's ``last_verify``
    read NOT_RUN for protocols verified for hours. ``isolate`` stays required;
    ``ALL_ISOLATES`` is never a real isolate name and opens no counterexample.
    """
    assert verify_result_events(_result([], timed_out=True), None) == [
        {"status": "INCOMPLETE", "isolate": ALL_ISOLATES, "reason": "timeout"}
    ]


def test_timeout_ignores_partial_summary() -> None:
    """A PASS derived from partial output would close an open counterexample falsely."""
    partial = [{"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}}]
    assert verify_result_events(_result(partial, timed_out=True), "iso_a") == [
        {"status": "INCOMPLETE", "isolate": "iso_a", "reason": "timeout"}
    ]
    assert verify_result_events(_result(partial, timed_out=True), None) == [
        {"status": "INCOMPLETE", "isolate": ALL_ISOLATES, "reason": "timeout"}
    ]


def test_entry_without_name_is_skipped() -> None:
    summary = [{"passed": 1, "failed": 0, "by_type": {}}]
    assert verify_result_events(_result(summary), None) == []


def _entry(status: str, isolate: str) -> dict:
    return {
        "ts": "2026-09-05T00:00:00+00:00",
        "type": "verify_result",
        "workflow": "refine",
        "phase": "verify",
        "payload": {"status": status, "isolate": isolate},
        "event_id": f"id-{isolate}",
    }


def test_append_journal_entries_writes_batch_under_one_lock(tmp_path: Path) -> None:
    from ivy_lsp.mcp.tools import workflow_state

    state_path = journal_state_dir(tmp_path)
    lock_calls: list[str] = []
    real_lock = workflow_state.journal_lock

    def counting_lock(journal_path: str):
        lock_calls.append(journal_path)
        return real_lock(journal_path)

    warnings: list[str] = []
    with patch.object(workflow_state, "journal_lock", counting_lock):
        size, rotated = workflow_state._append_journal_entries(
            state_path,
            [_entry("PASS", "iso_a"), _entry("FAIL", "iso_b"), _entry("PASS", "iso_c")],
            warnings,
        )

    assert (size, rotated) == (3, False)
    assert warnings == []
    assert lock_calls == [os.path.join(state_path, "workflow-journal.yaml")]
    with open(os.path.join(state_path, "workflow-journal.yaml")) as f:
        entries = yaml.safe_load(f)
    assert [e["payload"]["isolate"] for e in entries] == ["iso_a", "iso_b", "iso_c"]


def test_append_journal_entries_rotates_past_200(tmp_path: Path) -> None:
    from ivy_lsp.mcp.tools import workflow_state

    state_path = journal_state_dir(tmp_path)
    warnings: list[str] = []
    workflow_state._append_journal_entries(
        state_path, [_entry("PASS", f"iso_{i}") for i in range(199)], warnings
    )
    size, rotated = workflow_state._append_journal_entries(
        state_path, [_entry("PASS", "iso_x"), _entry("PASS", "iso_y")], warnings
    )
    assert rotated is True
    assert size == 101
    assert os.path.isdir(os.path.join(state_path, "journal-archive"))


_TWO_ISOLATES = [
    {"name": "iso_a", "passed": 2, "failed": 0, "by_type": {}},
    {"name": "iso_b", "passed": 0, "failed": 1, "by_type": {}},
]


def test_writer_appends_one_event_per_isolate_with_workflow_and_phase(
    tmp_path: Path,
) -> None:
    from ivy_lsp.mcp.tools import workflow_state

    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    lock_calls: list[str] = []
    real_lock = workflow_state.journal_lock

    def counting_lock(journal_path: str):
        lock_calls.append(journal_path)
        return real_lock(journal_path)

    result = _result(_TWO_ISOLATES)
    with patch.object(workflow_state, "journal_lock", counting_lock):
        warnings = journal_verify_result(
            JournalContext(root=str(tmp_path)),
            "protocol-testing/bgp/bgp_tests/x.ivy",
            None,
            result,
            "bgp",
        )

    assert warnings == []
    assert len(lock_calls) == 1
    entries = journal_entries(state_path)
    # journal map ticket 14: the writer names what it wrote and where, on the
    # result the tool returns, so the plugin's stamp hook can find the rows; the
    # rows themselves are written with session_id null.
    assert result["journal_event_ids"] == [e["event_id"] for e in entries]
    assert result["journal_protocol_dir"] == str(tmp_path / "protocol-testing" / "bgp")
    assert all(e["session_id"] is None for e in entries)
    assert [(e["type"], e["workflow"], e["phase"], e["payload"]) for e in entries] == [
        ("verify_result", "refine", "verify", {"status": "PASS", "isolate": "iso_a"}),
        (
            "verify_result",
            "refine",
            "verify",
            {"status": "FAIL", "isolate": "iso_b", "reason": "check_failed"},
        ),
    ]
    assert len({e["event_id"] for e in entries}) == 2
    assert all(len(e["event_id"]) == 12 for e in entries)


def test_the_line_that_reports_the_appended_events_names_the_verified_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The home is the workflow's own, so the line alone says which file ran."""
    activate_workflow(journal_state_dir(tmp_path))
    verified = "protocol-testing/minip/minip_tests/x.ivy"
    with caplog.at_level(logging.INFO, logger=verify_journal.__name__):
        warnings = journal_verify_result(
            JournalContext(root=str(tmp_path)),
            verified,
            None,
            _result(_TWO_ISOLATES),
            "bgp",
        )
    assert warnings == []
    home = tmp_path / "protocol-testing" / "bgp"
    line = f"verify_result: 2 event(s) appended for {home}, verified file {verified}"
    assert line in [r.getMessage() for r in caplog.records]


def test_a_cancelled_call_on_an_action_names_the_action(tmp_path: Path) -> None:
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    answer: dict = {}
    call = {
        "relative_path": "x.ivy",
        "isolate": "iso_a",
        "action": "ext:frame.send",
        "seed": 0,
        "protocol": "bgp",
    }
    assert journal_cancelled_verify(JournalContext(str(tmp_path)), call, answer) == []

    (row,) = journal_entries(state_path)
    assert row["payload"] == {
        "status": "INCOMPLETE",
        "isolate": "iso_a",
        "reason": "cancelled",
        "action": "frame.send",
    }
    assert answer["journal_event_ids"] == [row["event_id"]]


@pytest.mark.parametrize("isolate, rows", [(None, ["*"]), ("iso_a", [])])
def test_a_cancelled_fan_out_never_speaks_for_its_isolate(
    tmp_path: Path, isolate: str | None, rows: list[str]
) -> None:
    """The rows of a fan-out over one isolate's actions are its actions'."""
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    call = {
        "relative_path": "x.ivy",
        "isolate": isolate,
        "fan_out": True,
        "protocol": "bgp",
    }
    warnings = journal_cancelled_verify(JournalContext(str(tmp_path)), call, {})

    assert [e["payload"]["isolate"] for e in journal_entries(state_path)] == rows
    assert len(warnings) == 1 - len(rows)


def test_a_cancelled_call_that_named_no_protocol_writes_no_row(tmp_path: Path) -> None:
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    answer: dict = {}
    (warning,) = journal_cancelled_verify(
        JournalContext(str(tmp_path)), {"relative_path": "x.ivy"}, answer
    )
    assert warning.startswith("verify_result not journalled: ")
    assert journal_entries(state_path) == []
    assert answer == {}


def test_writer_without_active_workflow_writes_nothing_and_warns(
    tmp_path: Path,
) -> None:
    state_path = journal_state_dir(tmp_path)
    result = _result(_TWO_ISOLATES)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/bgp_tests/x.ivy",
        None,
        result,
        "bgp",
    )
    assert warnings == [
        "verify_result not journalled: no active workflow for protocol bgp"
    ]
    # Nothing written -> the ids are ABSENT, not an empty list: the stamp hook
    # must be able to tell "nothing to stamp" from "stamped zero of a list".
    assert "journal_event_ids" not in result
    assert "journal_protocol_dir" not in result
    assert journal_entries(state_path) == []


@pytest.mark.parametrize(
    "damaged",
    [
        b"workflow: [unclosed\n",
        b"workflow: caf\xe9\n",
        b"workflow: refine\nstarted: 2026-99-99\n",
    ],
    ids=["broken-yaml", "not-utf-8", "impossible-date"],
)
def test_writer_reads_a_damaged_workflow_file_as_no_active_workflow(
    tmp_path: Path, damaged: bytes
) -> None:
    state_path = journal_state_dir(tmp_path)
    Path(state_path, "active-workflow").write_bytes(damaged)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/bgp_tests/x.ivy",
        None,
        _result(_TWO_ISOLATES),
        "bgp",
    )
    assert warnings == [
        "verify_result not journalled: no active workflow for protocol bgp"
    ]
    assert journal_entries(state_path) == []


def test_writer_without_a_protocol_warns_and_writes_nothing(tmp_path: Path) -> None:
    """A writer call that names no protocol journals nothing.

    Journal map ticket 06 ruling 6 (landed by 16): the destination is the
    caller's workflow, named by ``protocol`` -- never the verified file's own
    protocol. Nothing is written even when the path would have resolved, and
    even when that protocol has an active workflow.
    """
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    result = _result(_TWO_ISOLATES)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)), "protocol-testing/bgp/x.ivy", None, result
    )
    assert warnings == [
        "verify_result not journalled: no protocol named -- pass protocol=<the "
        "workflow's protocol> to file the verify_result in its home"
    ]
    assert journal_entries(state_path) == []
    assert "journal_event_ids" not in result


def test_writer_with_an_unknown_protocol_warns(tmp_path: Path) -> None:
    (tmp_path / "protocol-testing").mkdir()
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "scratch/x.ivy",
        None,
        _result(_TWO_ISOLATES),
        "nope",
    )
    assert warnings == [
        "verify_result not journalled: protocol 'nope' names no directory under "
        "protocol-testing/"
    ]


def test_writer_files_in_the_named_home_not_the_files_protocol(tmp_path: Path) -> None:
    """The named home wins over the verified file's own protocol.

    A minip workflow verifying a bgp file files its verify_result in minip,
    where the G4 gate_dispatched the hook writes for the same call lands too.
    """
    bgp = journal_state_dir(tmp_path, "bgp")
    minip = journal_state_dir(tmp_path, "minip")
    activate_workflow(minip)
    result = _result(_TWO_ISOLATES)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        None,
        result,
        "minip",
    )
    assert warnings == []
    assert len(journal_entries(minip)) == 2
    assert journal_entries(bgp) == []
    assert result["journal_protocol_dir"] == str(
        tmp_path / "protocol-testing" / "minip"
    )


def test_writer_accepts_the_plugin_home(tmp_path: Path) -> None:
    """``plugin`` names ``protocol-testing/.panther-ivy/`` (06, ruling 5)."""
    root = tmp_path / "protocol-testing"
    home = root / ".panther-ivy"
    home.mkdir(parents=True)
    activate_workflow(str(home), workflow="meta", phase="init")
    result = _result(_TWO_ISOLATES)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        None,
        result,
        "plugin",
    )
    assert warnings == []
    assert [e["workflow"] for e in journal_entries(str(home))] == ["meta", "meta"]
    assert result["journal_protocol_dir"] == str(root)


def test_writer_empty_summary_warns_without_touching_journal(tmp_path: Path) -> None:
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        None,
        _result([]),
        "bgp",
    )
    assert warnings == ["verify_result not journalled: isolate_summary is empty"]
    assert journal_entries(state_path) == []


def test_writer_timeout_without_isolate_writes_incomplete_under_all(
    tmp_path: Path,
) -> None:
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        None,
        _result([], timed_out=True),
        "bgp",
    )
    assert warnings == []
    assert [e["payload"] for e in journal_entries(state_path)] == [
        {"status": "INCOMPLETE", "isolate": ALL_ISOLATES, "reason": "timeout"}
    ]


def test_writer_timeout_with_isolate_writes_incomplete(tmp_path: Path) -> None:
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        "iso_a",
        _result([], timed_out=True),
        "bgp",
    )
    assert warnings == []
    assert [e["payload"] for e in journal_entries(state_path)] == [
        {"status": "INCOMPLETE", "isolate": "iso_a", "reason": "timeout"}
    ]


def test_writer_quarantines_unreadable_journal(tmp_path: Path) -> None:
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    with open(os.path.join(state_path, "workflow-journal.yaml"), "w") as f:
        f.write("not: [a list\n")
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        None,
        _result(_TWO_ISOLATES),
        "bgp",
    )
    assert any("started a fresh journal" in w for w in warnings), warnings
    assert len(journal_entries(state_path)) == 2
    quarantined = [
        p
        for p in os.listdir(state_path)
        if p.startswith("workflow-journal.yaml.corrupt-")
    ]
    assert len(quarantined) == 1, os.listdir(state_path)


def test_writer_does_not_create_state_dir_when_no_workflow(tmp_path: Path) -> None:
    proto = tmp_path / "protocol-testing" / "bgp"
    proto.mkdir(parents=True)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        None,
        _result(_TWO_ISOLATES),
        "bgp",
    )
    assert warnings == [
        "verify_result not journalled: no active workflow for protocol bgp"
    ]
    assert not (proto / ".panther-ivy").exists()


def test_writer_never_raises(tmp_path: Path) -> None:
    from ivy_lsp.mcp.tools import verify_journal

    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    with patch.object(
        verify_journal, "_append_journal_entries", side_effect=OSError("disk full")
    ):
        warnings = journal_verify_result(
            JournalContext(root=str(tmp_path)),
            "protocol-testing/bgp/x.ivy",
            None,
            _result(_TWO_ISOLATES),
            "bgp",
        )
    assert warnings == ["verify_result not journalled: OSError: disk full"]


def test_writer_keeps_warnings_collected_before_a_failing_append(
    tmp_path: Path,
) -> None:
    from ivy_lsp.mcp.tools import verify_journal

    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)

    def append_then_fail(_state_path: str, _entries: list, warnings: list) -> None:
        warnings.append("[ivy-journal] pre-existing")
        raise OSError("disk full")

    with patch.object(
        verify_journal, "_append_journal_entries", side_effect=append_then_fail
    ):
        warnings = journal_verify_result(
            JournalContext(root=str(tmp_path)),
            "protocol-testing/bgp/x.ivy",
            None,
            _result(_TWO_ISOLATES),
            "bgp",
        )
    assert warnings == [
        "[ivy-journal] pre-existing",
        "verify_result not journalled: OSError: disk full",
    ]


# ---------------------------------------------------------------------------
# D2 amendment: no PASS without an evaluated check; an aborted run is NOT_RUN
# ---------------------------------------------------------------------------


def _aborted_result(summary: list[dict]) -> dict:
    """A run that died without timing out: ``success`` False, no failed check."""
    result = _result(summary)
    result["success"] = False
    result["timed_out"] = False
    return result


def test_isolate_without_evaluated_checks_is_skipped() -> None:
    summary = [
        {"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}},
        {"name": "iso_b", "passed": 0, "failed": 0, "by_type": {}},
        {"name": "iso_c", "passed": 0, "failed": 1, "by_type": {}},
    ]
    result = _result(summary)
    assert verify_result_events(result, None) == [
        {"status": "PASS", "isolate": "iso_a"},
        {"status": "FAIL", "isolate": "iso_c", "reason": "check_failed"},
    ]
    assert unevaluated_isolates(result) == ["iso_b"]


def test_all_isolates_without_evaluated_checks_yield_nothing() -> None:
    summary = [
        {"name": "iso_a", "passed": 0, "failed": 0, "by_type": {}},
        {"name": "iso_b", "passed": 0, "failed": 0, "by_type": {}},
    ]
    result = _result(summary)
    assert verify_result_events(result, None) == []
    assert unevaluated_isolates(result) == ["iso_a", "iso_b"]


def test_aborted_run_with_requested_isolate_yields_one_incomplete() -> None:
    """A run that died carrying no diagnostics says nothing about the model."""
    result = _aborted_result(
        [
            {"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}},
            {"name": "iso_b", "passed": 0, "failed": 0, "by_type": {}},
        ]
    )
    assert verify_result_events(result, "iso_a") == [
        {"status": "INCOMPLETE", "isolate": "iso_a", "reason": "aborted"}
    ]
    assert unevaluated_isolates(result) == []


def test_aborted_run_without_requested_isolate_yields_one_incomplete_under_all() -> (
    None
):
    result = _aborted_result(
        [{"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}}]
    )
    assert verify_result_events(result, None) == [
        {"status": "INCOMPLETE", "isolate": ALL_ISOLATES, "reason": "aborted"}
    ]
    assert unevaluated_isolates(result) == []


def test_run_with_a_failed_check_is_not_aborted() -> None:
    """And it carries ``check_failed``, which is what opens a counterexample.

    ``render-project-md.py::_collect_open_counterexamples`` reads this reason:
    only a FAIL that refuted a check has a counterexample to track, so the
    other FAIL -- ``diagnostic_error``, a model that never loaded -- must be
    distinguishable in the payload.
    """
    result = _result([{"name": "iso_a", "passed": 0, "failed": 1, "by_type": {}}])
    assert result["success"] is False
    assert verify_result_events(result, "iso_a") == [
        {"status": "FAIL", "isolate": "iso_a", "reason": "check_failed"}
    ]


def test_missing_success_key_is_not_aborted() -> None:
    result = _result([{"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}}])
    del result["success"]
    assert verify_result_events(result, "iso_a") == [
        {"status": "PASS", "isolate": "iso_a"}
    ]


def test_writer_skips_unevaluated_isolate_and_warns(tmp_path: Path) -> None:
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        None,
        _result(
            [
                {"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}},
                {"name": "iso_b", "passed": 0, "failed": 0, "by_type": {}},
            ]
        ),
        "bgp",
    )
    assert warnings == [
        "verify_result not journalled: no evaluated checks for isolates iso_b"
    ]
    assert [e["payload"] for e in journal_entries(state_path)] == [
        {"status": "PASS", "isolate": "iso_a"}
    ]


def test_writer_aborted_run_without_isolate_writes_incomplete_under_all(
    tmp_path: Path,
) -> None:
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        None,
        _aborted_result([{"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}}]),
        "bgp",
    )
    assert warnings == []
    assert [e["payload"] for e in journal_entries(state_path)] == [
        {"status": "INCOMPLETE", "isolate": ALL_ISOLATES, "reason": "aborted"}
    ]


def test_writer_all_unevaluated_warns_once_and_writes_nothing(tmp_path: Path) -> None:
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        None,
        _result(
            [
                {"name": "iso_a", "passed": 0, "failed": 0, "by_type": {}},
                {"name": "iso_b", "passed": 0, "failed": 0, "by_type": {}},
            ]
        ),
        "bgp",
    )
    assert warnings == [
        "verify_result not journalled: no evaluated checks for isolates iso_a, iso_b"
    ]
    assert not os.path.exists(os.path.join(state_path, "workflow-journal.yaml"))


# ---------------------------------------------------------------------------
# Task 9: the journal speaks the outcome contract's vocabulary
#
# Escalated from Task 3c: the journal said NOT_RUN for a run whose outcome
# said FAIL / diagnostic_error. One run, two surfaces, contradicting words.
# ---------------------------------------------------------------------------

# A check's real shape for a module-not-found run, transcribed from
# tests/test_verify_outcome.py::_MODULE_NOT_FOUND_RESULT. An invented shape is
# how Task 3c's tripwire stayed green while the defect shipped.
_MODULE_NOT_FOUND_RESULT = {
    "success": False,
    "diagnostics": [
        {
            "file": "bgp_connection.ivy",
            "line": 27,
            "severity": "error",
            "message": "module frobnicate not found",
            "source": "ivy_check",
        }
    ],
    "diagnostic_count": 1,
    "error_summary": "bgp_connection.ivy:27: module frobnicate not found",
    "check_results": {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "isolate_summary": [],
        "failed_checks": [],
    },
    "raw_output": "bgp_connection.ivy: line 27: error: module frobnicate not found",
    "duration_seconds": 1.13,
}


def test_load_failure_journals_fail_with_the_outcome_reason() -> None:
    """compute_verify_outcome calls this FAIL / diagnostic_error; so does the journal.

    The journal said NOT_RUN here, whose PROJECT.md reading is
    a retry. Retrying a missing module helps nobody.
    """
    assert verify_result_events(_MODULE_NOT_FOUND_RESULT, "this") == [
        {"status": "FAIL", "isolate": "this", "reason": "diagnostic_error"}
    ]


def test_load_failure_without_a_requested_isolate_journals_fail_under_all() -> None:
    """``isolate`` is a required payload field; ``ALL_ISOLATES`` is what fills it.

    A ``diagnostic_error`` FAIL opens no counterexample (``render-project-md.py``
    reads the reason), so the sentinel can carry it safely.
    """
    assert verify_result_events(_MODULE_NOT_FOUND_RESULT, None) == [
        {"status": "FAIL", "isolate": ALL_ISOLATES, "reason": "diagnostic_error"}
    ]


def test_requested_isolate_never_evaluated_journals_vacuous() -> None:
    """The scope problem is recorded rather than left silent.

    ``compute_verify_outcome`` says VACUOUS / empty_scope for exactly this
    run: no summary entry carries the requested name, so Ivy never entered it.
    The journal used to emit nothing at all for the requested isolate.
    """
    summary = [{"name": "iso_a", "passed": 2, "failed": 0, "by_type": {}}]
    assert verify_result_events(_result(summary), "iso_b") == [
        {"status": "PASS", "isolate": "iso_a"},
        {"status": "VACUOUS", "isolate": "iso_b", "reason": "empty_scope"},
    ]


def test_requested_isolate_with_nothing_to_prove_journals_no_obligations() -> None:
    """A requested isolate listed with no check held nothing to prove (317's R7).

    This shape journalled ``empty_scope`` until 317's R1 told the two apart.
    """
    summary = [
        {"name": "iso_a", "passed": 2, "failed": 0, "by_type": {}},
        {"name": "iso_b", "passed": 0, "failed": 0, "by_type": {}},
    ]
    assert verify_result_events(_result(summary), "iso_b") == [
        {"status": "PASS", "isolate": "iso_a"},
        {"status": "VACUOUS", "isolate": "iso_b", "reason": "no_obligations"},
    ]


def test_the_vacuous_isolate_is_not_also_reported_as_unjournalled() -> None:
    """It IS journalled now, so warning that it was not would contradict the event."""
    summary = [
        {"name": "iso_a", "passed": 2, "failed": 0, "by_type": {}},
        {"name": "iso_b", "passed": 0, "failed": 0, "by_type": {}},
    ]
    assert unevaluated_isolates(_result(summary), "iso_b") == []
    assert unevaluated_isolates(_result(summary)) == ["iso_b"]


def test_writer_load_failure_without_isolate_writes_fail_under_all(
    tmp_path: Path,
) -> None:
    """A model that never loaded is journalled as the load failure it was."""
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        None,
        _MODULE_NOT_FOUND_RESULT,
        "bgp",
    )
    assert warnings == []
    assert [e["payload"] for e in journal_entries(state_path)] == [
        {"status": "FAIL", "isolate": ALL_ISOLATES, "reason": "diagnostic_error"}
    ]


def test_writer_load_failure_with_isolate_writes_fail(tmp_path: Path) -> None:
    state_path = journal_state_dir(tmp_path)
    activate_workflow(state_path)
    warnings = journal_verify_result(
        JournalContext(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        "this",
        _MODULE_NOT_FOUND_RESULT,
        "bgp",
    )
    assert warnings == []
    assert [e["payload"] for e in journal_entries(state_path)] == [
        {"status": "FAIL", "isolate": "this", "reason": "diagnostic_error"}
    ]
