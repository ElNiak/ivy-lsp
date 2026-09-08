"""Decorator-level failures must carry a typed outcome.

These are the paths where "did not run" lives, and they were the ones that
reached the consumer with no payload at all.

``safe_tool``'s outcome insertion point sits in the success branch, so every
failure the decorator itself produces -- queue starvation, timeout,
cancellation, a model that never finished building -- returned through
``_error_result`` and reached the consumer untyped. The last three tests drive
the real call sites rather than ``_error_result`` in isolation, because a wrong
keyword at a call site is invisible to a test that only calls the helper.
"""

import asyncio

import pytest

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.tools import _check_model_readiness, _error_result, safe_tool


def _outcome_of(result):
    return result.structuredContent["outcome"]


def test_model_not_ready_is_an_environment_error_not_a_measurement():
    """A tool whose model never finished building has measured nothing.

    Typing this as ERROR is what stops a consumer reading the empty numbers in
    the payload as a result: next_action becomes fix_environment, not a count.
    """
    res = _error_result(
        {"success": False, "message": "model not ready", "tool": "ivy_coverage"},
        status=oc.ERROR,
        reason="model_not_ready",
    )
    out = _outcome_of(res)
    assert out["status"] == oc.ERROR
    assert out["reason"] == "model_not_ready"
    assert oc.next_action(out["status"]) == "fix_environment"
    oc.validate(out)


@pytest.mark.parametrize("reason", ["queue_timeout", "timeout", "cancelled", "aborted"])
def test_decorator_interruptions_are_incomplete(reason):
    """A tool that never ran has not failed. next_action must never be fix_model.

    ``partial`` is asserted against :func:`~ivy_lsp.mcp.outcome.is_partial`
    rather than a literal, because it does not follow from INCOMPLETE: a
    queue_timeout was starved before the handler was ever called, so there is
    no partial output to go looking for.
    """
    res = _error_result(
        {"success": False, "message": "boom", "tool": "ivy_verify"},
        status=oc.INCOMPLETE,
        reason=reason,
    )
    out = _outcome_of(res)
    assert out["status"] == oc.INCOMPLETE
    assert out["partial"] is oc.is_partial(reason)
    assert oc.next_action(out["status"]) == "retry_with_budget"
    oc.validate(out)


def test_the_default_is_an_internal_error():
    res = _error_result({"success": False, "message": "kaboom", "tool": "ivy_status"})
    out = _outcome_of(res)
    assert out["status"] == oc.ERROR
    assert out["reason"] == "internal_error"
    assert out["detail"] == "kaboom"


def test_an_outcome_the_caller_already_set_is_preserved():
    prior = oc.make("ivy_verify", oc.VACUOUS, reason="empty_scope")
    res = _error_result({"success": False, "outcome": prior, "tool": "ivy_verify"})
    assert _outcome_of(res) is prior


class _BuildingContext:
    """A workspace context whose semantic model is still being built."""

    semantic_model = None

    def get_model_status(self):
        return {"state": "building"}


def test_the_model_not_ready_call_site_is_typed_not_just_the_helper():
    """The readiness gate, driven through its real caller.

    ``_check_model_readiness`` short-circuits every model-dependent tool before
    the handler runs. Without an outcome the caller sees a payload of zeroes and
    an invitation to reindex, with nothing saying the run never happened.

    The gate fires only while the model is *building*, so the verdict is
    INCOMPLETE: its own message reads "retry this tool in 30 seconds". Typing it
    ERROR/model_not_ready sent the reader to repair an environment that is
    working -- see ``test_outcome_on_the_wire`` for the same rule at the
    ``model_unavailable_response`` branches.
    """
    res = _check_model_readiness(_BuildingContext(), "ivy_coverage")
    assert res is not None
    out = _outcome_of(res)
    assert out["tool"] == "ivy_coverage"
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "still_computing"
    assert oc.next_action(out["status"]) == "retry_with_budget"
    oc.validate(out)


def test_a_user_cancellation_reaches_the_consumer_as_incomplete():
    """Exercises the wrapper's own except-branch, not the helper in isolation."""

    @safe_tool
    async def ivy_verify():
        raise asyncio.CancelledError()

    out = _outcome_of(asyncio.run(ivy_verify()))
    assert out["tool"] == "ivy_verify"
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "cancelled"
    assert out["partial"] is True
    oc.validate(out)


def test_an_anyio_cancel_scope_fault_is_aborted_not_a_user_cancellation():
    """The SDK's cancel-scope bug is a fault, not someone pressing stop.

    Both are INCOMPLETE and both retry, so only the reason distinguishes them;
    collapsing them onto ``cancelled`` would report a library defect as a user
    action and hide the bug from anyone reading the journal.
    """

    @safe_tool
    async def ivy_compile():
        raise RuntimeError("Attempted to exit cancel scope in a different task")

    out = _outcome_of(asyncio.run(ivy_compile()))
    assert out["tool"] == "ivy_compile"
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "aborted"
    oc.validate(out)
