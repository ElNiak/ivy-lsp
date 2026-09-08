"""ivy_verify's vacuity rule. Each test names the incident it prevents."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.mcp import outcome as oc  # noqa: E402
from tests.helpers.mcp_helpers import extract_text  # noqa: E402


def _summary(*entries):
    return {"check_results": {"isolate_summary": list(entries)}}


def test_library_isolates_only_is_vacuous_not_pass():
    """A requested isolate with no evaluated checks is VACUOUS, not PASS.

    BGP reported '56 passed, 0 failed' for four months while the protocol
    isolate `this` had zero checks. All 56 were library isolates, so there was
    never anything for `this` to pass.
    """
    result = _summary(
        {"name": "order", "passed": 30, "failed": 0},
        {"name": "collections", "passed": 26, "failed": 0},
        {"name": "this", "passed": 0, "failed": 0},
    )
    result["success"] = True
    out = oc.compute_verify_outcome(result, requested_isolate="this")
    assert out["status"] == oc.VACUOUS
    assert out["reason"] == "empty_scope"
    assert "this" in out["evidence"]["unevaluated"]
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
    ctx = mcp_server.ToolContext(
        root=str(tmp_path), staging_dir=None, executor=None, base_path=None
    )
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
    assert data["outcome"]["reason"] == "empty_scope"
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
