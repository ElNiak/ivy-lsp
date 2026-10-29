"""``partial`` must mean the same thing on every path that sets it.

Two producers already disagreed: ``_error_result`` stamped it True for every
INCOMPLETE, while ``default_outcome``'s cancelled branch left it False. One
rule, two implementations, drifting -- inside the contract written to stop
exactly that. The field answers "did the run start and get interrupted", which
is a property of the reason, so both producers now derive it from one predicate.
"""

import pytest

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.tools import _error_result
from tests.helpers.reply import reply_header


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("timeout", True),
        ("cancelled", True),
        ("aborted", True),
        ("memory_exhausted", True),
        ("still_computing", True),
        ("queue_timeout", False),
        ("index_stale", False),
    ],
)
def test_partial_is_a_property_of_the_reason(reason, expected):
    """A queue timeout never started; a run timeout was killed mid-flight.

    ``safe_tool`` acquires the concurrency semaphore before it ever calls the
    handler, so a call starved in that queue produced no output to be partial
    about. Keying on the status instead would call both of them partial.
    """
    assert oc.is_partial(reason) is expected


def test_error_reasons_are_never_partial():
    """ERROR carries no partial output a consumer could use."""
    for reason in oc.REASONS_BY_STATUS[oc.ERROR]:
        assert oc.is_partial(reason) is False


def test_a_pass_carries_no_reason_and_is_never_partial():
    """PASS reaches the predicate as None, which must not raise."""
    assert oc.is_partial(None) is False


@pytest.mark.parametrize("reason", sorted(oc.REASONS_BY_STATUS[oc.INCOMPLETE]))
def test_both_producers_agree(reason):
    """default_outcome and _error_result must not disagree. They did."""
    via_error = reply_header(
        _error_result(
            {"success": False, "message": "x", "tool": "ivy_verify"},
            status=oc.INCOMPLETE,
            reason=reason,
        )
    )["outcome"]
    assert via_error["partial"] is oc.is_partial(reason)


@pytest.mark.parametrize(
    "flag,reason", [("timed_out", "timeout"), ("cancelled", "cancelled")]
)
def test_default_outcome_derives_partial_too(flag, reason):
    """The second producer. Its cancelled branch used to leave partial False."""
    out = oc.default_outcome("ivy_verify", {"success": False, flag: True})
    assert out["reason"] == reason
    assert out["partial"] is oc.is_partial(reason)
    assert out["partial"] is True
