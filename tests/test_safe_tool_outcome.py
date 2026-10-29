"""Every tool result carries an outcome, whether or not it has a formatter."""

import asyncio

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.tools import safe_tool
from tests.helpers.reply import http_ctx, reply_header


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


def test_safe_tool_writes_an_outcome_into_the_reply_header(monkeypatch):
    """The wiring, not just the derivation.

    The reply header is the surface the model and the hooks read on stdio, so
    an outcome that never reaches it is inert; the delegated hop's dict carries
    it too. This also pins the decorator's rebuilt globals: safe_tool re-creates
    its wrapper against the handler module's __globals__, so a module-level
    import alone is invisible to the wrapper body and every tool would return
    "Internal error" instead.
    """
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)

    @safe_tool
    async def ivy_workspace():
        return {"success": True, "workspace": "/tmp/x"}

    outcome = reply_header(_call(ivy_workspace))["outcome"]
    assert outcome["status"] == oc.PASS
    oc.validate(outcome)
    over_http = _call(ivy_workspace, mcp_ctx=http_ctx()).structuredContent
    assert over_http["outcome"]["tool"] == "ivy_workspace"
    oc.validate(over_http["outcome"])


def test_a_raw_json_reply_gains_no_floor_outcome(monkeypatch):
    """``IVY_LSP_RAW_JSON`` returns the handler's dict as it came.

    The floor outcome belongs to the formatted reply, whose header states it;
    the raw mode exists for tests that assert on the handler's own structure.
    """
    monkeypatch.setenv("IVY_LSP_RAW_JSON", "1")
    from ivy_lsp.infra.config import reset_config

    reset_config()

    @safe_tool
    async def ivy_workspace():
        return {"success": True, "workspace": "/tmp/x"}

    assert _call(ivy_workspace) == {"success": True, "workspace": "/tmp/x"}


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

    header = reply_header(_call(ivy_verify))["outcome"]
    assert header["status"] == oc.VACUOUS
    assert header["reason"] == "empty_scope"
    assert header["evidence"]["unevaluated"] == ["this"]
    over_http = _call(ivy_verify, mcp_ctx=http_ctx()).structuredContent
    assert over_http["outcome"] == richer
