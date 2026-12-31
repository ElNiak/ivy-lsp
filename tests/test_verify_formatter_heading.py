"""The heading is a 1:1 function of status.

Asserted by table so no future formatter can reintroduce a divergent word --
which is exactly how the markdown path and the structuredContent path drifted
apart.
"""

import pytest

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.tools.formatters import format_tool_body


def _heading(data: dict) -> str:
    return format_tool_body("ivy_verify", data).splitlines()[0]


@pytest.mark.parametrize("status", sorted(oc.STATUSES))
def test_heading_matches_status_exactly(status):
    data = {
        "duration_seconds": 1.0,
        "outcome": {"status": status, "reason": None, "detail": ""},
    }
    assert _heading(data) == f"## Verification: {status}"


def test_no_status_word_exists_outside_the_contract():
    """NOT_RUN is retired.

    It conflated 'ran out of budget' with 'never started', which are opposite
    actions.
    """
    data = {
        "duration_seconds": 1.0,
        "outcome": {"status": oc.INCOMPLETE, "reason": "timeout"},
    }
    assert "NOT_RUN" not in format_tool_body("ivy_verify", data)


@pytest.mark.parametrize(
    "legacy,status",
    [
        ({"success": True}, oc.INCOMPLETE),
        ({"success": False, "timed_out": True}, oc.FAIL),
        ({"success": False}, oc.PASS),
    ],
)
def test_the_outcome_wins_over_the_legacy_fields(legacy, status):
    """``success`` and ``timed_out`` are no second opinion on the status.

    A check always sets check_results, so _with_verify_outcome attaches an
    outcome to every real result, and the outcome alone decides.
    """
    data = {"duration_seconds": 1.0, "outcome": {"status": status}, **legacy}
    assert _heading(data) == f"## Verification: {status}"


@pytest.mark.parametrize(
    "legacy",
    [{"success": True}, {"success": False, "timed_out": True}, {"success": False}],
    ids=["success", "timed-out", "failure"],
)
def test_a_dict_with_no_outcome_gets_no_status_from_the_other_fields(legacy):
    """No verdict is derived from ``success``: the heading names none."""
    data = {"duration_seconds": 1.0, **legacy}
    assert _heading(data) == "## Verification: None"
