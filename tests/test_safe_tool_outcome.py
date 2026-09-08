"""Every tool result carries an outcome, whether or not it has a formatter."""

import asyncio

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.tools import safe_tool


def test_success_true_becomes_pass_when_evidence_is_unknown():
    """A tool that reports no evidence still may not claim a vacuous PASS."""
    out = oc.default_outcome("ivy_workspace", {"success": True})
    assert out["status"] == oc.PASS
    assert out["evidence"]["evaluated"] == 1
    assert out["evidence"]["kind"] == "none"
    oc.validate(out)


def test_success_false_without_a_timeout_is_an_error_not_a_fail():
    """A generic tool failure is an environment problem, not a refuted model."""
    out = oc.default_outcome("ivy_workspace", {"success": False, "error": "boom"})
    assert out["status"] == oc.ERROR
    assert out["reason"] == "internal_error"
    assert out["detail"] == "boom"
    oc.validate(out)


def test_timed_out_becomes_incomplete_not_fail():
    """The live defect, at the source. A timeout never means FAIL."""
    out = oc.default_outcome("ivy_verify", {"success": False, "timed_out": True})
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "timeout"
    assert out["partial"] is True
    assert oc.next_action(out["status"]) == "retry_with_budget"


def test_cancelled_is_incomplete():
    out = oc.default_outcome("ivy_verify", {"success": False, "cancelled": True})
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "cancelled"


def _call(handler, **kwargs):
    """Drive a safe_tool-wrapped handler on the production formatting path."""
    return asyncio.run(handler(**kwargs))


def test_safe_tool_attaches_an_outcome_to_structured_content(monkeypatch):
    """The wiring, not just the derivation.

    structuredContent is the surface Claude Code actually reads, so an outcome
    that never reaches it is inert. This also pins the decorator's rebuilt
    globals: safe_tool re-creates its wrapper against the handler module's
    __globals__, so a module-level import alone is invisible to the wrapper
    body and every tool would return "Internal error" instead.
    """
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)

    @safe_tool
    async def ivy_workspace():
        return {"success": True, "workspace": "/tmp/x"}

    result = _call(ivy_workspace)
    outcome = result.structuredContent["outcome"]
    assert outcome["status"] == oc.PASS
    assert outcome["tool"] == "ivy_workspace"
    oc.validate(outcome)


def test_safe_tool_keeps_an_outcome_the_handler_already_computed(monkeypatch):
    """A handler's own outcome outranks the decorator's floor.

    The floor knows only whether the call returned; a handler knows what it
    evaluated. Overwriting here would erase a VACUOUS verdict with a PASS.
    """
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    richer = oc.make(
        "ivy_verify",
        oc.VACUOUS,
        reason="empty_scope",
        evidence_=oc.evidence("checks", evaluated=0, unevaluated=["this"]),
    )

    @safe_tool
    async def ivy_verify():
        return {"success": True, "outcome": richer}

    result = _call(ivy_verify)
    assert result.structuredContent["outcome"] == richer
