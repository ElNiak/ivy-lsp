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


def test_compile_error_is_no_reason_under_any_status():
    """A compile Ivy rejects reads FAIL ``diagnostic_error``, the check's own word."""
    for status in oc.STATUSES:
        assert "compile_error" not in oc.REASONS_BY_STATUS[status]
    with pytest.raises(oc.ContractViolation, match="not a valid reason for ERROR"):
        oc.validate(oc.make("ivy_compile", oc.ERROR, reason="compile_error"))


#: Every reason's cacheability, written out here rather than read from the
#: contract, so a reason added to REASONS_BY_STATUS without a decision on it
#: fails the partition test below instead of defaulting either way.
_CACHEABLE = frozenset(
    {
        "counterexample",
        "check_failed",
        "diagnostic_error",
        "empty_scope",
        "no_obligations",
        "trivial_obligations",
        "unknown_action",
        "model_unavailable",
    }
)
_NOT_CACHEABLE = frozenset(
    {
        "gate_failed",
        "no_evidence",
        "timeout",
        "cancelled",
        "queue_timeout",
        "aborted",
        "memory_exhausted",
        "still_computing",
        "index_stale",
        "index_unknown",
        "resolver_unavailable",
        "model_not_ready",
        "file_not_found",
        "environment_missing",
        "permission_denied",
        "schema_downgrade",
        "lock_contended",
        "ivy_install_mismatch",
        "no_files_matched",
        "no_test_scope",
        "no_requirements",
        "no_coverage_baseline",
        "no_stored_index",
        "staging_failed",
        "invalid_argument",
        "ivy_crashed",
        "internal_error",
    }
)


def test_every_reason_is_decided_cacheable_or_not_exactly_once():
    every = {(s, r) for s, reasons in oc.REASONS_BY_STATUS.items() for r in reasons}
    assert not _CACHEABLE & _NOT_CACHEABLE
    assert {r for _s, r in every} == _CACHEABLE | _NOT_CACHEABLE
    for status, reason in every:
        outcome = oc.make("ivy_verify", status, reason=reason)
        assert oc.is_cacheable(outcome) is (reason in _CACHEABLE), reason


def test_a_pass_is_cacheable():
    outcome = oc.make(
        "ivy_verify", oc.PASS, evidence_=oc.evidence("checks", evaluated=1)
    )
    assert oc.is_cacheable(outcome) is True


@pytest.mark.parametrize("reason", ["invalid_argument", "ivy_crashed"])
def test_a_refused_argument_and_an_ivy_crash_are_errors_that_left_nothing(reason):
    """Neither says anything about the model, so neither is partial nor cacheable."""
    for status in oc.STATUSES:
        assert (reason in oc.REASONS_BY_STATUS[status]) is (status == oc.ERROR)
    outcome = oc.make("ivy_verify", oc.ERROR, reason=reason, detail="why")
    oc.validate(outcome)

    assert outcome["partial"] is False
    assert oc.is_partial(reason) is False
    assert oc.is_cacheable(outcome) is False


def test_no_stored_index_is_an_error_neither_partial_nor_cacheable():
    """Nothing ran and was cut off; a missing stored index is no fact of the bytes."""
    assert "no_stored_index" in oc.REASONS_BY_STATUS[oc.ERROR]
    outcome = oc.make("ivy_readback", oc.ERROR, reason="no_stored_index")
    oc.validate(outcome)

    assert outcome["partial"] is False
    assert oc.is_partial("no_stored_index") is False
    assert oc.is_cacheable(outcome) is False


def test_staging_failed_is_an_error_neither_partial_nor_cacheable():
    """The compile folder could not be prepared: a fact of the machine.

    A layered file the server has no layer folder linking yet, or an OS error
    while linking, reads ERROR ``staging_failed``. Nothing ran and was cut off,
    and the server's folders are no fact of the model's bytes.
    """
    assert "staging_failed" in oc.REASONS_BY_STATUS[oc.ERROR]
    outcome = oc.make("ivy_compile", oc.ERROR, reason="staging_failed")
    oc.validate(outcome)

    assert outcome["partial"] is False
    assert oc.is_partial("staging_failed") is False
    assert oc.is_cacheable(outcome) is False
