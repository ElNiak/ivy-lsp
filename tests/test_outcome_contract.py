"""The contract's invariants. These are the rules every consumer relies on."""

import pytest

from ivy_lsp.mcp import outcome as oc


def test_pass_requires_an_evaluated_check():
    """The single rule that makes a vacuous PASS impossible."""
    bad = oc.make("ivy_verify", oc.PASS, evidence_=oc.evidence("checks", evaluated=0))
    with pytest.raises(oc.ContractViolation, match="PASS with evidence.evaluated=0"):
        oc.validate(bad)


def test_pass_with_evidence_validates():
    good = oc.make(
        "ivy_verify",
        oc.PASS,
        evidence_=oc.evidence("checks", evaluated=3, discharged=3),
    )
    oc.validate(good)


def test_reason_is_none_iff_pass():
    with pytest.raises(oc.ContractViolation, match="PASS must not carry a reason"):
        oc.validate(
            oc.make(
                "ivy_verify",
                oc.PASS,
                reason="timeout",
                evidence_=oc.evidence("checks", evaluated=1, discharged=1),
            )
        )
    with pytest.raises(oc.ContractViolation, match="requires a reason"):
        oc.validate(oc.make("ivy_verify", oc.INCOMPLETE))


def test_reason_must_belong_to_its_status():
    """`timeout` is an INCOMPLETE reason; it is not an ERROR reason."""
    with pytest.raises(oc.ContractViolation, match="not a valid reason for ERROR"):
        oc.validate(oc.make("ivy_verify", oc.ERROR, reason="timeout"))


def test_unknown_status_rejected():
    with pytest.raises(oc.ContractViolation, match="unknown status"):
        oc.validate(oc.make("ivy_verify", "NOT_RUN", reason="timeout"))


def test_next_action_is_distinct_per_status():
    """Each status must map to exactly one distinct action, or it earns no seat."""
    actions = {s: oc.next_action(s) for s in oc.STATUSES}
    assert len(set(actions.values())) == len(oc.STATUSES)


def test_incomplete_never_says_fix_the_model():
    """The whole point: a timeout must not send anyone to edit the spec."""
    assert oc.next_action(oc.INCOMPLETE) == "retry_with_budget"
    assert oc.next_action(oc.FAIL) == "fix_model"


def test_resolver_unavailable_is_an_incomplete_reason():
    """A lint with no IncludeResolver skipped its include check; it did not pass."""
    assert "resolver_unavailable" in oc.REASONS_BY_STATUS[oc.INCOMPLETE]
    oc.validate(
        oc.make(
            "ivy_diagnostics",
            oc.INCOMPLETE,
            reason="resolver_unavailable",
            detail="no include resolver in this process; 2 includes unchecked",
        )
    )
    with pytest.raises(oc.ContractViolation, match="not a valid reason for ERROR"):
        oc.validate(oc.make("ivy_diagnostics", oc.ERROR, reason="resolver_unavailable"))
