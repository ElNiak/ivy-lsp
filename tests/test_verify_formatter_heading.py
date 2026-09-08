"""The heading is a 1:1 function of status.

Asserted by table so no future formatter can reintroduce a divergent word --
which is exactly how the markdown path and the structuredContent path drifted
apart.
"""

import pytest

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.tools.formatters.verification import _format_ivy_verify


@pytest.mark.parametrize("status", sorted(oc.STATUSES))
def test_heading_matches_status_exactly(status):
    data = {
        "duration_seconds": 1.0,
        "outcome": {"status": status, "reason": None, "detail": ""},
    }
    assert _format_ivy_verify(data).splitlines()[0] == f"## Verification: {status}"


def test_no_status_word_exists_outside_the_contract():
    """NOT_RUN is retired.

    It conflated 'ran out of budget' with 'never started', which are opposite
    actions.
    """
    data = {
        "duration_seconds": 1.0,
        "outcome": {"status": oc.INCOMPLETE, "reason": "timeout"},
    }
    assert "NOT_RUN" not in _format_ivy_verify(data)


@pytest.mark.parametrize(
    "legacy,status",
    [
        ({"success": True}, oc.INCOMPLETE),
        ({"success": False, "timed_out": True}, oc.FAIL),
        ({"success": False}, oc.PASS),
    ],
)
def test_the_outcome_wins_over_the_legacy_fields(legacy, status):
    """The legacy branch is a shim for hand-built dicts, not a second opinion.

    run_ivy_check always sets check_results, so _with_verify_outcome attaches an
    outcome to every real result; whenever both are present the outcome decides.
    """
    data = {"duration_seconds": 1.0, "outcome": {"status": status}, **legacy}
    assert _format_ivy_verify(data).splitlines()[0] == f"## Verification: {status}"
