"""Tests for the deterministic verify_result producer (spec 2026-09-05)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.mcp.tools.verify_journal import verify_result_events  # noqa: E402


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
        {"status": "FAIL", "isolate": "iso_b"},
    ]


def test_empty_summary_yields_nothing() -> None:
    assert verify_result_events(_result([]), None) == []


def test_missing_check_results_yields_nothing() -> None:
    assert verify_result_events({"success": False, "error_summary": "boom"}, None) == []


def test_timeout_with_requested_isolate_yields_one_not_run() -> None:
    result = _result([], timed_out=True)
    assert verify_result_events(result, "iso_a") == [
        {"status": "NOT_RUN", "isolate": "iso_a"}
    ]


def test_timeout_without_requested_isolate_yields_nothing() -> None:
    assert verify_result_events(_result([], timed_out=True), None) == []


def test_timeout_ignores_partial_summary() -> None:
    """A PASS derived from partial output would close an open counterexample falsely."""
    partial = [{"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}}]
    assert verify_result_events(_result(partial, timed_out=True), "iso_a") == [
        {"status": "NOT_RUN", "isolate": "iso_a"}
    ]
    assert verify_result_events(_result(partial, timed_out=True), None) == []


def test_entry_without_name_is_skipped() -> None:
    summary = [{"passed": 1, "failed": 0, "by_type": {}}]
    assert verify_result_events(_result(summary), None) == []


def _state_dir(tmp_path: Path, protocol: str = "bgp") -> str:
    state = tmp_path / "protocol-testing" / protocol / ".panther-ivy"
    state.mkdir(parents=True)
    return str(state)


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

    state_path = _state_dir(tmp_path)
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

    state_path = _state_dir(tmp_path)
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
