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


def _filling(analysed_files, of, **fields):
    """A coverage result read while ``analysed_files`` of ``of`` are analysed."""
    result = {
        "success": True,
        "covered": 0,
        "total": 72,
        "index_freshness": "fresh",
        "model_state": "ready",
    }
    result.update(fields)
    result["analysed"] = {"files": analysed_files, "of": of}
    return result


def test_a_reading_over_no_analysed_file_is_still_computing_not_vacuous():
    """A model that has analysed nothing yet holds no RFC tag to count.

    The zero it reports is a fact about the filling, not about the model's
    content, so it must never read as "looked and found no evidence".
    """
    out = oc.compute_coverage_outcome(_filling(0, 40))
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "still_computing"
    assert out["detail"] == (
        "0 of 40 files in the scope are analysed; the counts read those files only"
    )
    assert out["partial"] is True
    assert out["freshness"] == {"index": "fresh", "model": "ready"}
    assert oc.next_action(out["status"]) == "retry_with_budget"
    oc.validate(out)


def test_a_partial_reading_with_coverage_is_incomplete_never_pass():
    """A count over some of the files is low for want of the rest, not a PASS."""
    out = oc.compute_coverage_outcome(
        _filling(1, 40, covered=5, covered_raw=6, trivial_assertions=["x"])
    )
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "still_computing"
    assert "1 of 40 files" in out["detail"]
    ev = out["evidence"]
    assert ev["kind"] == "requirements"
    assert ev["evaluated"] == 5
    assert ev["discharged"] == 5
    assert ev["skipped"] == 67
    assert ev["witness"] == {
        "granularity": "requirements",
        "covered_raw": 6,
        "trivial_assertions": ["x"],
        "vacuous_requirements": [],
    }
    assert out["freshness"] == {"index": "fresh", "model": "ready"}
    oc.validate(out)


@pytest.mark.parametrize(
    "fields,status,reason",
    [
        ({"covered": 56}, oc.PASS, None),
        ({"covered": 0}, oc.VACUOUS, "no_evidence"),
        ({"covered": 0, "total": 0, "empty_scope": True}, oc.VACUOUS, "empty_scope"),
        ({"index_freshness": "stale_major"}, oc.INCOMPLETE, "index_stale"),
        ({"index_freshness": "unknown"}, oc.INCOMPLETE, "index_unknown"),
    ],
)
def test_a_fully_analysed_scope_reads_as_before(fields, status, reason):
    """Every file analysed: the outcome is the one a result without the key gets."""
    out = oc.compute_coverage_outcome(_filling(40, 40, **fields))
    without = _filling(40, 40, **fields)
    del without["analysed"]
    assert out == oc.compute_coverage_outcome(without)
    assert out["status"] == status
    assert out["reason"] == reason
    oc.validate(out)


@pytest.mark.parametrize(
    "fields",
    [
        {"index_freshness": "stale_major"},
        {"index_freshness": "absent"},
        {"covered": 0, "total": 0, "empty_scope": True},
    ],
)
def test_the_filling_window_wins_over_staleness_and_an_empty_scope(fields):
    """Neither a stale index nor an empty scope can be judged on part of a model."""
    out = oc.compute_coverage_outcome(_filling(3, 40, **fields))
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "still_computing"
    assert out["detail"].startswith("3 of 40 files")
    oc.validate(out)


@pytest.mark.parametrize(
    "fields",
    [
        {"success": False, "model_not_ready": True},
        {"model_state": "failed"},
    ],
)
def test_a_model_that_is_not_ready_still_wins_over_the_filling_window(fields):
    """A model that never loaded is an environment fault, not a filling one."""
    out = oc.compute_coverage_outcome(_filling(0, 40, **fields))
    assert out["status"] == oc.ERROR
    assert out["reason"] == "model_not_ready"
    oc.validate(out)


@pytest.mark.parametrize(
    "fields,status,reason",
    [
        ({"covered": 56}, oc.PASS, None),
        ({"covered": 0}, oc.VACUOUS, "no_evidence"),
        ({"covered": 0, "total": 0, "empty_scope": True}, oc.VACUOUS, "empty_scope"),
        ({"index_freshness": "stale_major"}, oc.INCOMPLETE, "index_stale"),
    ],
)
def test_a_result_without_an_analysed_count_reads_as_before(fields, status, reason):
    """A process whose handlers do not report the count keeps today's outcome."""
    result = _filling(0, 40, **fields)
    del result["analysed"]
    out = oc.compute_coverage_outcome(result)
    assert out["status"] == status
    assert out["reason"] == reason
    assert out["partial"] is False
    oc.validate(out)


_NO_REQUIREMENT = (
    "No requirements manifest under protocol-testing/demo/, so there is no "
    "requirement to cover: this is a fact about the protocol, not about coverage"
)


def _no_requirement(**fields):
    """A result on a protocol none of whose requirements manifests lists one."""
    result = {
        "covered": 0,
        "total": 0,
        "index_freshness": "fresh",
        "model_state": "ready",
        "no_requirement_detail": _NO_REQUIREMENT,
    }
    result.update(fields)
    return result


def test_a_protocol_with_no_requirement_has_no_obligations():
    """Zero of zero requirements: the call did its job, and the detail says why."""
    out = oc.compute_coverage_outcome(_no_requirement())
    assert out["status"] == oc.VACUOUS
    assert out["reason"] == "no_obligations"
    assert out["detail"] == _NO_REQUIREMENT
    assert out["partial"] is False
    assert out["evidence"]["kind"] == "requirements"
    assert out["evidence"]["evaluated"] == 0
    assert out["freshness"] == {"index": "fresh", "model": "ready"}
    assert oc.next_action(out["status"]) == "fix_scope"
    oc.validate(out)


@pytest.mark.parametrize(
    "fields",
    [
        {"analysed": {"files": 1, "of": 3}},
        {"index_freshness": "absent"},
        {"index_freshness": "stale_major"},
        {"index_freshness": "stale_minor"},
        {"index_freshness": "unknown"},
    ],
)
def test_no_requirement_comes_ahead_of_the_filling_window_and_freshness(fields):
    """The zero is read from the manifests at the call.

    No file still to analyse and no stale index can add a requirement, so
    neither the filling window nor the index's freshness bears on it.
    """
    out = oc.compute_coverage_outcome(_no_requirement(**fields))
    assert (out["status"], out["reason"]) == (oc.VACUOUS, "no_obligations")
    assert out["detail"] == _NO_REQUIREMENT
    assert out["partial"] is False
    oc.validate(out)


@pytest.mark.parametrize(
    "fields",
    [
        {"success": False, "model_not_ready": True},
        {"model_state": "building"},
    ],
)
def test_a_model_that_is_not_ready_still_wins_over_no_requirement(fields):
    """A model that never loaded is an environment fault, whatever the manifests say."""
    out = oc.compute_coverage_outcome(_no_requirement(**fields))
    assert out["status"] == oc.ERROR
    assert out["reason"] == "model_not_ready"
    oc.validate(out)
