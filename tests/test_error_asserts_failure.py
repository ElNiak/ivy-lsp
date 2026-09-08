"""A populated ``error`` key means the call failed, even with no ``success``.

Task 2d-1 made a *missing* ``success`` mean PASS, on the sound reasoning that
``safe_tool``'s success branch is reached only on a normal return. Three
producers return a dict with no ``success`` key that nevertheless means
failure, and they flipped ERROR -> PASS -- the vacuous-PASS class this
contract exists to prevent. The shapes below are copied from the producers,
not invented.
"""

import pytest

from ivy_lsp.mcp import outcome as oc


def _iut_result(verdict: str, error) -> dict:
    """The literal return shape of ivy_lsp/mcp/tools/iut_testing.py:373-384."""
    return {
        "verdict": verdict,
        "test_name": "bgp_server_test_open",
        "iut_name": "frr",
        "protocol": "bgp",
        "test_stdout": "",
        "test_stderr": "",
        "iut_logs": "",
        "duration_seconds": 12.5,
        "output_dir": "",
        "experiment_summary": {},
        "error": error,
    }


def test_a_missing_propagation_type_is_not_a_pass():
    """``find_variants_impl``, ivy_lsp/mcp/tools/propagation.py:119-122."""
    out = oc.default_outcome(
        "ivy_propagation",
        {
            "type_name": "bgp_open",
            "error": "type 'bgp_open' not found in /w/protocol-testing/bgp",
        },
    )
    assert out["status"] == oc.ERROR
    assert out["reason"] == "internal_error"
    assert out["detail"] == "type 'bgp_open' not found in /w/protocol-testing/bgp"
    oc.validate(out)


def test_a_missing_impact_type_is_not_a_pass():
    """The impact-mode shape, ivy_lsp/mcp/tools/propagation.py:330-333."""
    out = oc.default_outcome(
        "ivy_propagation",
        {
            "type_name": "bgp_open",
            "change_type": "add_field",
            "error": "type 'bgp_open' not found in /w/protocol-testing/bgp",
        },
    )
    assert out["status"] == oc.ERROR
    oc.validate(out)


@pytest.mark.parametrize(
    "verdict,error",
    [
        ("timeout", "Timeout exceeded"),
        ("error", "PermissionError: [Errno 13] Permission denied"),
    ],
)
def test_a_broken_iut_test_is_not_a_pass(verdict, error):
    """The worst of the three: ivy_lsp/mcp/tools/iut_testing.py:372-384.

    A protocol test that never produced a verdict reported PASS.
    """
    out = oc.default_outcome("ivy_iut_test", _iut_result(verdict, error))
    assert out["status"] == oc.ERROR
    assert out["detail"] == error
    oc.validate(out)


def test_a_passing_iut_test_still_passes():
    """Emptiness is the test, not presence.

    ``iut_testing`` sets ``error: None`` on a passing run, so a presence-only
    check would have failed every green protocol test.
    """
    out = oc.default_outcome("ivy_iut_test", _iut_result("pass", None))
    assert out["status"] == oc.PASS
    assert out["reason"] is None
    oc.validate(out)


@pytest.mark.parametrize("empty", ["", [], {}, None, False])
def test_an_empty_error_asserts_nothing(empty):
    """Absence of a field asserts nothing; only a populated one does."""
    out = oc.default_outcome("ivy_propagation", {"type_name": "x", "error": empty})
    assert out["status"] == oc.PASS
    oc.validate(out)


def test_an_explicit_success_false_keeps_its_own_branch():
    """``success: False`` already asserted failure and still decides first."""
    out = oc.default_outcome(
        "ivy_workspace", {"success": False, "message": "boom", "error": "secondary"}
    )
    assert out["status"] == oc.ERROR
    assert out["detail"] == "boom"
    oc.validate(out)


@pytest.mark.xfail(
    strict=True,
    reason="OPEN: a normally-failing IUT run carries error=None -- "
    "iut_testing.py:383 populates it only for verdict error/timeout -- so "
    "rule 4 cannot see it and it still reports PASS. Closing it needs an "
    "outcome derived from `verdict`, which is out of scope for Task 2e.",
)
def test_a_failing_iut_verdict_is_not_yet_caught():
    out = oc.default_outcome("ivy_iut_test", _iut_result("fail", None))
    assert out["status"] != oc.PASS
