"""Coverage honesty.

A requirement 'covered' by an assertion that asserts nothing is not covered.
"""

import pytest

from ivy_lsp.mcp import outcome as oc


@pytest.mark.parametrize(
    "line,expected",
    [
        ("require true", True),
        ("    require   true  ", True),
        # Every real site in the BGP corpus is written with a semicolon and a
        # trailing tag comment; the caller masks the comment, the semicolon
        # survives. A pattern anchored straight after `true` matches the bare
        # strings above and nothing on disk.
        ("require true;", True),
        ("    require true;   ", True),
        ("assert true", True),
        ("ensure true", True),
        ("require msg.length > 0", False),
        ("require x = x", False),  # lexical only -- documented scope limit
    ],
)
def test_trivial_assertion_detection_is_lexical(line, expected):
    assert oc.is_trivial_assertion(line) is expected


def test_a_wedged_server_is_an_error_not_zero_coverage():
    """A zero with 'no RFC annotations' meant a wedged MCP server.

    It was repeatedly misdiagnosed as a missing index and chased with reindexes.
    """
    out = oc.compute_coverage_outcome({"success": False, "model_not_ready": True})
    assert out["status"] == oc.ERROR
    assert out["reason"] == "model_not_ready"
    assert oc.next_action(out["status"]) == "fix_environment"
    oc.validate(out)


def test_a_stale_index_is_incomplete_not_zero_coverage():
    out = oc.compute_coverage_outcome(
        {"success": True, "covered": 0, "total": 72, "index_freshness": "stale_major"}
    )
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "index_stale"
    oc.validate(out)


def test_a_fresh_index_with_no_annotations_is_an_honest_vacuous():
    out = oc.compute_coverage_outcome(
        {"success": True, "covered": 0, "total": 72, "index_freshness": "fresh"}
    )
    assert out["status"] == oc.VACUOUS
    assert out["reason"] == "no_evidence"
    oc.validate(out)


def test_an_empty_scope_is_a_fact_about_the_scope():
    out = oc.compute_coverage_outcome(
        {
            "success": True,
            "covered": 0,
            "total": 0,
            "index_freshness": "fresh",
            "empty_scope": True,
        }
    )
    assert out["status"] == oc.VACUOUS
    assert out["reason"] == "empty_scope"
    oc.validate(out)


def test_trivial_assertions_do_not_earn_coverage_credit():
    """A tagged `require true` earned FULL credit.

    BGP's honest 51/72 already counts three requirements credited by
    non-checks.
    """
    out = oc.compute_coverage_outcome(
        {
            "success": True,
            "covered": 2,
            "covered_raw": 3,
            "total": 72,
            "index_freshness": "fresh",
            "trivial_assertions": [
                {
                    "file": "bgp.ivy",
                    "line": 40,
                    "tag": "rfc4271:3.2",
                    "text": "require true; # [rfc4271:3.2]",
                }
            ],
            "vacuous_requirements": ["rfc4271:3.2"],
        }
    )
    assert out["evidence"]["witness"]["vacuous_requirements"] == ["rfc4271:3.2"]
    assert out["evidence"]["evaluated"] == 2
    assert out["evidence"]["witness"]["covered_raw"] == 3
    assert out["evidence"]["witness"]["granularity"] == "requirements"
    assert "lexical_triviality_only" in out["confidence"]["qualifiers"]
    oc.validate(out)


def test_a_coverage_pass_states_the_lexical_scope_limit():
    """The detail must not let a reader infer semantic triviality detection."""
    out = oc.compute_coverage_outcome(
        {"success": True, "covered": 51, "total": 72, "index_freshness": "fresh"}
    )
    assert out["status"] == oc.PASS
    assert "lexical" in out["detail"]
    oc.validate(out)


# --- Preconditions the envelope may not assert without checking -------------
#
# The zero branch used to close with "the model is ready and the index fresh"
# unconditionally. Neither clause was checked: index_freshness reaches this
# function as "unknown" whenever the protocol is absent from
# protocol_indexes, and the model's state was never passed in at all. A
# VACUOUS is a positive claim about model *content* -- "we looked, nothing
# asserts anything" -- so a reader acts on it by re-annotating everything,
# which is exactly backwards. These pin the detail string, not just the
# status: the detail was the defect.


def test_an_unknown_freshness_zero_is_incomplete_not_vacuous():
    """`unknown` means "no entry for this protocol", not "fresh".

    ``_index_freshness`` returns it for a dict miss and documents that this
    "says nothing about whether the number is right".
    """
    out = oc.compute_coverage_outcome(
        {"success": True, "covered": 0, "total": 72, "index_freshness": "unknown"}
    )
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "index_unknown"
    assert "fresh" not in out["detail"]
    assert oc.next_action(out["status"]) == "retry_with_budget"
    oc.validate(out)


def test_a_stale_minor_zero_is_incomplete_too():
    """`stale_minor` fell through the same hole as `unknown`.

    The freshness gate diverts only `absent` and `stale_major`, so this
    reached a detail claiming the index was fresh.
    """
    out = oc.compute_coverage_outcome(
        {"success": True, "covered": 0, "total": 72, "index_freshness": "stale_minor"}
    )
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "index_unknown"
    assert "fresh" not in out["detail"]
    oc.validate(out)


def test_a_ready_model_and_fresh_index_may_say_so():
    """Both preconditions positively known: the original sentence is honest."""
    out = oc.compute_coverage_outcome(
        {
            "success": True,
            "covered": 0,
            "total": 72,
            "index_freshness": "fresh",
            "model_state": "ready",
        }
    )
    assert out["status"] == oc.VACUOUS
    assert out["reason"] == "no_evidence"
    assert "the model is ready and the index fresh" in out["detail"]
    oc.validate(out)


def test_an_unreported_model_state_is_not_asserted_as_ready():
    """Absence asserts nothing -- the rule ``default_outcome`` already states.

    A caller that does not plumb the state gets an honest detail about the
    index alone, never an inferred claim of readiness.
    """
    out = oc.compute_coverage_outcome(
        {"success": True, "covered": 0, "total": 72, "index_freshness": "fresh"}
    )
    assert out["status"] == oc.VACUOUS
    assert out["reason"] == "no_evidence"
    assert "the model is ready" not in out["detail"]
    assert "the index is fresh" in out["detail"]
    oc.validate(out)


def test_a_reported_non_ready_model_is_an_error_whatever_the_count():
    """The envelope's own defence, independent of the upstream gate.

    ``get_model_or_error`` already refuses a non-ready model, but nothing
    asserted on the envelope, so a handler that skipped that gate could still
    publish a content claim. A populated state that is not "ready" is ERROR
    even when ``success`` is True and a count is present.
    """
    out = oc.compute_coverage_outcome(
        {
            "success": True,
            "covered": 56,
            "total": 72,
            "index_freshness": "fresh",
            "model_state": "failed",
        }
    )
    assert out["status"] == oc.ERROR
    assert out["reason"] == "model_not_ready"
    assert "failed" in out["detail"]
    oc.validate(out)


def test_both_preconditions_ride_the_envelope_as_data():
    """Prose is not checkable; fields are.

    A reader of the JSON must be able to verify the detail against the same
    payload rather than taking it on trust.
    """
    out = oc.compute_coverage_outcome(
        {
            "success": True,
            "covered": 56,
            "total": 72,
            "index_freshness": "fresh",
            "model_state": "ready",
        }
    )
    assert out["status"] == oc.PASS
    assert out["freshness"] == {"index": "fresh", "model": "ready"}
    oc.validate(out)
