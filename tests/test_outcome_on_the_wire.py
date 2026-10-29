"""What the envelope says for calls that did NOT fail.

Three mislabels shipped because every existing test asserts on handler payloads
or on the failure paths, and none inspects the outcome attached to a *succeeding*
or *still-building* call. They were found by reading real responses off the live
server, so the tests here reconstruct those responses rather than the shapes the
handlers were written against.

Every model-state assertion drives ``get_model_status()["state"]``. Matching on
the message text instead is the drift pattern this whole contract replaces.
"""

import asyncio

import pytest

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.tools import safe_tool
from ivy_lsp.mcp.tools._helpers import model_unavailable_response
from tests.helpers.reply import http_ctx, reply_header


def _call(handler, **kwargs):
    """Drive a safe_tool-wrapped handler on the production formatting path."""
    return asyncio.run(handler(**kwargs))


class _StubContext:
    """A workspace context reporting one fixed model-build state."""

    def __init__(self, state, **extra):
        self._status = {"state": state, **extra}

    def get_model_status(self):
        return dict(self._status)


# ---------------------------------------------------------------------------
# 2d-1: absence of `success` is not a failure
# ---------------------------------------------------------------------------


def test_a_result_without_a_success_key_is_not_a_failure():
    """Verbatim from the wire: ``ivy_index(protocol="patterns", status=True)``.

    It returns ``{protocol, status, changed_files, total_files}`` and nothing
    else, and it succeeded. ``safe_tool``'s success branch is reached only when
    the handler returned normally, so a dict with no ``success`` key is a
    completed call, not a silent failure.
    """
    out = oc.default_outcome(
        "ivy_index",
        {
            "protocol": "patterns",
            "status": "fresh",
            "changed_files": 0,
            "total_files": 0,
        },
    )
    assert out["status"] == oc.PASS
    assert out["reason"] is None
    oc.validate(out)


def test_an_explicit_failure_is_still_a_failure():
    """Absence is not falsity. Only an explicit ``success: False`` is."""
    out = oc.default_outcome("ivy_index", {"success": False, "message": "boom"})
    assert out["status"] == oc.ERROR
    assert out["reason"] == "internal_error"
    assert out["detail"] == "boom"
    oc.validate(out)


def test_an_empty_result_still_reports_the_call_completed():
    """A handler that returns ``{}`` returned normally; nothing failed."""
    out = oc.default_outcome("ivy_workspace", {})
    assert out["status"] == oc.PASS
    oc.validate(out)


# ---------------------------------------------------------------------------
# 2d-2: a still-building model is INCOMPLETE, not ERROR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "state,status,reason",
    [
        ("not_built", oc.INCOMPLETE, "still_computing"),
        ("building", oc.INCOMPLETE, "still_computing"),
        ("failed", oc.ERROR, "model_not_ready"),
        ("ready", oc.ERROR, "model_not_ready"),
    ],
)
def test_model_unavailable_types_itself_from_the_build_state(state, status, reason):
    """Each branch carries its own verdict, derived from the state key.

    ``default_outcome`` sees only a falsy ``success`` and called every one of
    these ERROR/internal_error -- ``fix_environment`` for a model whose own
    advice is "Try again shortly". Only this function knows which.

    The ``ready`` row is the fallback: the state says ready but ``get_model()``
    handed back nothing, which is a genuine environment fault.
    """
    payload = model_unavailable_response(_StubContext(state), tool="ivy_coverage")
    out = payload["outcome"]
    assert out["tool"] == "ivy_coverage"
    assert out["status"] == status
    assert out["reason"] == reason
    assert out["partial"] is oc.is_partial(reason)
    oc.validate(out)


def test_a_building_model_says_wait_not_repair():
    """The measured mislabel: ivy_coverage(mode="stats") mid-build.

    The payload's own advice is "Try again shortly"; ERROR routes the reader to
    fix_environment instead.
    """
    payload = model_unavailable_response(_StubContext("building"), tool="ivy_coverage")
    assert oc.next_action(payload["outcome"]["status"]) == "retry_with_budget"


def test_a_failed_build_carries_its_retry_advice_as_the_detail():
    """``detail`` is what the consumer renders, so it must be the useful line."""
    payload = model_unavailable_response(
        _StubContext("failed", error="Build timed out after 600s", retry_in_seconds=0),
        tool="ivy_coverage",
    )
    assert "Build timed out after 600s" in payload["outcome"]["detail"]


def test_the_unavailable_outcome_survives_to_the_reply_header(monkeypatch):
    """The point of setting it upstream: ``default_outcome`` must defer.

    A handler returning this payload reaches ``safe_tool``'s success branch --
    it returned normally -- where the floor would otherwise stamp ERROR over it.
    """
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    ctx = _StubContext("building")

    @safe_tool
    async def ivy_coverage():
        return model_unavailable_response(ctx, tool="ivy_coverage")

    out = reply_header(_call(ivy_coverage))["outcome"]
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "still_computing"


# ---------------------------------------------------------------------------
# 2d-3: a model-needing tool answers in its own handler's words
# ---------------------------------------------------------------------------


def test_a_tool_that_needs_the_model_answers_in_its_handlers_words(
    tmp_path, monkeypatch
):
    """Through ``safe_tool`` with the context the server builds, mid-build.

    A ``ToolContext`` carries no semantic model of its own: a tool asks
    ``get_model_status()`` and its handler answers. So ``ivy_coverage`` called
    while the model builds reaches its handler, and the reply is the handler's
    ``model_unavailable_response``, with nothing in front of it.
    """
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    ctx = ToolContext(root=str(tmp_path))
    ctx.get_model_status = lambda: {"state": "building"}

    @safe_tool(ctx=ctx)
    async def ivy_coverage():
        return model_unavailable_response(ctx, tool="ivy_coverage")

    data = reply_header(_call(ivy_coverage))
    assert data["message"] == "Semantic model is currently building"
    out = data["outcome"]
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "still_computing"
    oc.validate(out)
    over_http = _call(ivy_coverage, mcp_ctx=http_ctx()).structuredContent
    assert over_http["outcome"]["tool"] == "ivy_coverage"
