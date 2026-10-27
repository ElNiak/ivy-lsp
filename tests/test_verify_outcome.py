"""ivy_verify's vacuity rule. Each test names the incident it prevents."""

from __future__ import annotations

import json

import pytest

from ivy_lsp.mcp import outcome as oc  # noqa: E402
from tests.helpers.mcp_helpers import extract_text  # noqa: E402


def _summary(*entries):
    return {"check_results": {"isolate_summary": list(entries)}}


def test_library_isolates_only_is_vacuous_not_pass():
    """A requested isolate with no evaluated checks is VACUOUS, not PASS.

    BGP reported '56 passed, 0 failed' for four months while the protocol
    isolate `this` had zero checks. All 56 were library isolates, so there was
    never anything for `this` to pass.

    Ivy entered `this` (its summary entry is made on the header) and found
    nothing to prove in it, so the reason is ``no_obligations`` and `this` is
    named under the witness, not in ``unevaluated`` (317's R1 and R3; it read
    ``empty_scope`` until then).
    """
    result = _summary(
        {"name": "order", "passed": 30, "failed": 0},
        {"name": "collections", "passed": 26, "failed": 0},
        {"name": "this", "passed": 0, "failed": 0},
    )
    result["success"] = True
    out = oc.compute_verify_outcome(result, requested_isolate="this")
    assert out["status"] == oc.VACUOUS
    assert out["reason"] == "no_obligations"
    assert out["evidence"]["witness"][oc.WITNESS_NO_OBLIGATIONS] == ["this"]
    assert "this" not in out["evidence"]["subjects"]
    assert oc.next_action(out["status"]) == "fix_scope"
    oc.validate(out)


def test_requested_isolate_actually_evaluated_passes():
    result = _summary({"name": "this", "passed": 69, "failed": 0})
    result["success"] = True
    out = oc.compute_verify_outcome(result, requested_isolate="this")
    assert out["status"] == oc.PASS
    assert out["evidence"]["evaluated"] == 69
    assert out["evidence"]["subjects"] == ["this"]
    oc.validate(out)


def test_timeout_is_incomplete_and_empty_output_is_unremarkable():
    """A timeout is INCOMPLETE, and its empty raw_output is unremarkable.

    Pre-fix, a timed-out subprocess discarded all buffered bytes, so empty
    raw_output was guaranteed for ANY timeout and was misread as a solver-hang
    signal. evaluated=0 already says it.
    """
    result = {"success": False, "timed_out": True, "raw_output": ""}
    out = oc.compute_verify_outcome(result, requested_isolate="this")
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "timeout"
    assert out["partial"] is True
    assert out["evidence"]["evaluated"] == 0
    oc.validate(out)


def test_aborted_with_a_counterexample_is_fail_not_incomplete():
    """An aborted run carrying a refuted check is FAIL, not INCOMPLETE.

    This is the asymmetry the old formatter comment protected: a counterexample
    is evidence that checking happened.
    """
    result = _summary({"name": "this", "passed": 4, "failed": 2})
    result["success"] = False
    out = oc.compute_verify_outcome(result, requested_isolate="this")
    assert out["status"] == oc.FAIL
    assert out["reason"] == "check_failed"
    assert out["evidence"]["refuted"] == 2
    oc.validate(out)


#: The shape ``run_ivy_check`` actually returns when the model will not load:
#: ``success`` cleared by the error diagnostic, ``check_results`` present but
#: empty because ``parse_check_results`` saw no isolate header, and the
#: diagnostic itself at the top level. Reproduced from the real parsers on
#: ``bgp_connection.ivy: line 27: error: module frobnicate not found``.
_MODULE_NOT_FOUND_RESULT = {
    "success": False,
    "diagnostics": [
        {
            "file": "bgp_connection.ivy",
            "line": 27,
            "severity": "error",
            "message": "module frobnicate not found",
            "source": "ivy_check",
        }
    ],
    "diagnostic_count": 1,
    "error_summary": "bgp_connection.ivy:27: module frobnicate not found",
    "check_results": {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "isolate_summary": [],
        "failed_checks": [],
    },
    "raw_output": "bgp_connection.ivy: line 27: error: module frobnicate not found",
    "duration_seconds": 1.13,
}


def test_a_run_that_failed_to_load_is_fail_not_incomplete():
    """A missing module is a defect in the model, so the action is fix_model.

    The empty isolate_summary makes run_aborted's "no isolate failed" test
    answer True, which called this INCOMPLETE / aborted / retry_with_budget.
    Retrying a missing module helps nobody.
    """
    out = oc.compute_verify_outcome(_MODULE_NOT_FOUND_RESULT, requested_isolate="this")
    assert out["status"] == oc.FAIL
    assert out["reason"] == "diagnostic_error"
    assert oc.next_action(out["status"]) == "fix_model"
    assert out["partial"] is False
    oc.validate(out)


def test_the_load_failure_names_what_it_evaluated():
    """FAIL means "at least one evaluated, at least one refuted".

    A load failure evaluates zero *checks*, so counting checks here would have
    produced a FAIL contradicting the contract's own definition -- and
    validate() constrains only PASS, so nothing would have caught it. The
    diagnostics are the obligations: the run evaluated the load, and the load
    was refuted.
    """
    out = oc.compute_verify_outcome(_MODULE_NOT_FOUND_RESULT, requested_isolate=None)
    ev = out["evidence"]
    assert ev["kind"] == "diagnostics"
    assert ev["evaluated"] == 1
    assert ev["refuted"] == 1
    assert ev["discharged"] == 0
    assert ev["subjects"] == ["bgp_connection.ivy"]


def test_an_aborted_run_carrying_no_diagnostics_stays_incomplete():
    """run_aborted keeps the case it was written for.

    A run that died saying nothing about the model is genuinely INCOMPLETE:
    nothing in the payload points anywhere, so retry_with_budget is the only
    honest action. The discriminator is whether the run made a claim.
    """
    result = {
        "success": False,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": "",
        "check_results": {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "isolate_summary": [],
            "failed_checks": [],
        },
        "raw_output": "",
    }
    out = oc.compute_verify_outcome(result, requested_isolate="this")
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "aborted"
    assert oc.next_action(out["status"]) == "retry_with_budget"
    oc.validate(out)


def test_a_warning_only_run_is_not_a_load_failure():
    """Severity is the test, not presence. A warning refutes nothing."""
    result = {
        "success": False,
        "diagnostics": [
            {
                "file": "bgp_connection.ivy",
                "line": 27,
                "severity": "warning",
                "message": "unused parameter",
                "source": "ivy_check",
            }
        ],
        "check_results": {"isolate_summary": []},
    }
    assert oc.load_failed(result) is False
    assert oc.compute_verify_outcome(result, None)["status"] == oc.INCOMPLETE


def test_a_run_that_reached_its_checks_is_judged_on_them():
    """Diagnostics do not override a run that actually evaluated something.

    Once a check ran, the check counts are the better evidence, so the branch
    stays narrow: no evaluated checks *and* an error diagnostic.
    """
    result = {
        "success": False,
        "diagnostics": [
            {"file": "m.ivy", "line": 3, "severity": "error", "message": "boom"}
        ],
        "check_results": {
            "isolate_summary": [{"name": "this", "passed": 4, "failed": 2}]
        },
    }
    assert oc.load_failed(result) is False
    out = oc.compute_verify_outcome(result, requested_isolate="this")
    assert out["status"] == oc.FAIL
    assert out["reason"] == "check_failed"


def test_no_obligations_at_all_is_vacuous():
    result = {"success": True, "check_results": {"isolate_summary": []}}
    out = oc.compute_verify_outcome(result, requested_isolate=None)
    assert out["status"] == oc.VACUOUS
    assert out["reason"] == "no_obligations"
    oc.validate(out)


# ---------------------------------------------------------------------------
# Handler wiring. The unit tests above never touch ivy_verify itself, and the
# cache is the path most real calls take: a cached result is returned from an
# early branch that the fresh-run attach point never reaches.
# ---------------------------------------------------------------------------

_BGP_SHAPED_RESULT = {
    "success": True,
    "diagnostics": [],
    "raw_output": "",
    "check_results": {
        "total": 56,
        "passed": 56,
        "failed": 0,
        "isolate_summary": [
            {"name": "order", "passed": 30, "failed": 0, "by_type": {}},
            {"name": "collections", "passed": 26, "failed": 0, "by_type": {}},
            {"name": "this", "passed": 0, "failed": 0, "by_type": {}},
        ],
        "failed_checks": [],
    },
}


def _mcp_app_with_stubbed_check(monkeypatch, tmp_path, result: dict):
    from ivy_lsp.mcp import server as mcp_server
    from ivy_lsp.mcp.tools import verification

    async def _stub(**kwargs):
        return dict(result)

    monkeypatch.setattr(verification, "shared_ivy_check", _stub)
    ctx = mcp_server.ToolContext(root=str(tmp_path), staging_dir=None)
    ctx.workspace_context = None
    return mcp_server.create_mcp_app(ctx)


async def _verify(mcp, **kwargs) -> dict:
    args = {"relative_path": "model.ivy", "isolate": "this", "use_cache": True}
    args.update(kwargs)
    return json.loads(extract_text(await mcp.call_tool("ivy_verify", args)))


@pytest.mark.asyncio
async def test_handler_attaches_the_vacuous_outcome(monkeypatch, tmp_path):
    """The rule is worthless if the handler never applies it."""
    (tmp_path / "model.ivy").write_text("#lang ivy1.7\ntype t\n")
    mcp = _mcp_app_with_stubbed_check(monkeypatch, tmp_path, _BGP_SHAPED_RESULT)

    data = await _verify(mcp)

    assert data["outcome"]["status"] == oc.VACUOUS
    # `this` is listed with no check: Ivy found nothing to prove (317's R1).
    assert data["outcome"]["reason"] == "no_obligations"
    assert data["outcome"]["subject"] == "this"


@pytest.mark.asyncio
async def test_a_cached_verify_is_not_a_pass(monkeypatch, tmp_path):
    """A cache hit carries the same VACUOUS outcome the fresh run did.

    A cached result returns from an early branch, so an outcome attached only
    on the fresh-run path leaves the cached copy to safe_tool's default --
    which reads `success: True` and answers PASS. That is the same vacuous
    PASS, reappearing on the path a repeated verify actually takes.
    """
    (tmp_path / "model.ivy").write_text("#lang ivy1.7\ntype t\n")
    mcp = _mcp_app_with_stubbed_check(monkeypatch, tmp_path, _BGP_SHAPED_RESULT)

    first = await _verify(mcp)
    second = await _verify(mcp)

    assert second["cached"] is True
    assert second["outcome"]["status"] == oc.VACUOUS
    assert second["outcome"] == first["outcome"]
