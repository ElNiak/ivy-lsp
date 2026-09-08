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
