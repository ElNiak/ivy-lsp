"""A cached isolate verdict must say what it is.

A failing isolate that reports ERROR/fix_environment sends the reader to
restart a server when their model is what is wrong -- the inverse of the
defect this contract exists to fix.
"""

import pytest

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.tools.verification import _with_verify_outcome
from ivy_lsp.mcp.tools.verification_cache import cache_per_isolate_results


def _cached(cache, path, iso):
    return cache[(path, iso, None, 0)].result


@pytest.fixture
def spec(tmp_path):
    f = tmp_path / "m.ivy"
    f.write_text("#lang ivy1.7\n")
    return str(f)


def test_a_cached_failing_isolate_is_a_fail_not_an_environment_error(spec):
    cache = {}
    cache_per_isolate_results(
        cache, spec, "  isolate this: FAIL\n", {"error_summary": "boom"}
    )
    out = _cached(cache, spec, "this")["outcome"]
    assert out["status"] == oc.FAIL
    assert out["reason"] == "check_failed"
    assert oc.next_action(out["status"]) == "fix_model"
    assert out["evidence"]["refuted"] == 1
    assert out["evidence"]["subjects"] == ["this"]
    oc.validate(out)


@pytest.mark.parametrize("verdict", ["PASS", "OK"])
def test_a_cached_passing_isolate_names_what_it_evaluated(spec, verdict):
    """The regex admits OK as well as PASS, and ``iso_success`` folds them."""
    cache = {}
    cache_per_isolate_results(cache, spec, f"  isolate this: {verdict}\n", {})
    out = _cached(cache, spec, "this")["outcome"]
    assert out["status"] == oc.PASS
    assert out["evidence"]["evaluated"] == 1
    assert out["evidence"]["subjects"] == ["this"]
    oc.validate(out)


@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
def test_the_evaluated_count_says_it_counts_the_isolate(spec, verdict):
    """The count names its own granularity.

    ``evaluated=1`` counts the isolate, not its checks -- the entry retains no
    check tally. Without the witness on the wire the count reads as one check,
    and a consumer cannot tell the two apart.
    """
    cache = {}
    cache_per_isolate_results(cache, spec, f"  isolate this: {verdict}\n", {})
    ev = _cached(cache, spec, "this")["outcome"]["evidence"]
    assert ev["witness"]["granularity"] == "isolate"


@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
def test_the_verify_handler_defers_to_the_cached_verdict(spec, verdict):
    """The fix only sticks if nothing downstream overwrites it.

    Per-isolate entries carry no ``check_results``, so ``_with_verify_outcome``
    must leave the verdict alone rather than recompute one over a shape that
    has none.
    """
    cache = {}
    cache_per_isolate_results(cache, spec, f"  isolate this: {verdict}\n", {})
    entry = _cached(cache, spec, "this")
    mine = entry["outcome"]

    assert _with_verify_outcome(dict(entry), "this")["outcome"] is mine


def test_the_default_outcome_is_what_this_displaces(spec):
    """The generic default is what this task displaces.

    Absent the cached verdict, the entry's falsy ``success`` reaches
    ``safe_tool``'s default and becomes ERROR / internal_error -- next_action
    ``fix_environment``, which is the inverse advice.
    """
    cache = {}
    cache_per_isolate_results(cache, spec, "  isolate this: FAIL\n", {})
    without = dict(_cached(cache, spec, "this"))
    without.pop("outcome")

    fallback = oc.default_outcome("ivy_verify", without)
    assert fallback["status"] == oc.ERROR
    assert oc.next_action(fallback["status"]) == "fix_environment"
