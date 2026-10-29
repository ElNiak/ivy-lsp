"""A caller ``timeout`` above a tool's effective budget is refused, never run.

Engine Landing 33 (ruling R5): one generic check in ``safe_tool``, ahead of
sidecar delegation, for every tool that takes a ``timeout``. The shared
``_runner_deadline`` helper is what ``safe_tool`` enforces on a call.
"""

import logging
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools import _runner_deadline, safe_tool
from tests.helpers.reply import reply_header

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No config file, no budget overrides, no sidecar; a fresh config."""
    for name in (
        "IVY_LSP_TOOL_TIMEOUT_IVY_VERIFY",
        "IVY_LSP_TOOL_TIMEOUT_IVY_IUT_TEST",
        "IVY_LSP_TOOL_TIMEOUT_SCALE",
        "IVY_WORKSPACE_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    old_port = sidecar_client.get_sidecar_port()
    sidecar_client.set_sidecar_port(None)
    reset_config()
    yield
    sidecar_client.set_sidecar_port(old_port)
    reset_config()


def _tool(name: str, calls: list):
    """A ``safe_tool``-wrapped handler named *name* that records each call."""

    async def body(timeout: float = 120.0):
        calls.append(timeout)
        return {"success": True}

    body.__name__ = name
    body.__qualname__ = name
    return safe_tool(body)


def _payload(result):
    """What the client reads of a refusal: its reply header."""
    return reply_header(result)


# ---------------------------------------------------------------------------
# _runner_deadline
# ---------------------------------------------------------------------------


def test_runner_deadline_without_timeout_is_the_budget():
    assert _runner_deadline("ivy_verify", {}) == 900.0


def test_runner_deadline_below_budget_minus_margin_is_the_budget():
    assert _runner_deadline("ivy_verify", {"timeout": 120.0}) == 900.0
    assert _runner_deadline("ivy_verify", {"timeout": 870}) == 900.0


def test_runner_deadline_extends_to_timeout_plus_thirty():
    assert _runner_deadline("ivy_verify", {"timeout": 900}) == 930.0
    assert _runner_deadline("ivy_verify", {"timeout": 1000.0}) == 1030.0


def test_runner_deadline_ignores_a_non_numeric_timeout():
    assert _runner_deadline("ivy_verify", {"timeout": "1000"}) == 900.0
    assert _runner_deadline("ivy_verify", {"timeout": None}) == 900.0


# A 400-digit int: it passes ``JSONRPCMessage.model_validate_json`` from stdin,
# and ``float()`` of it raises ``OverflowError``.
_HUGE = int("9" * 400)
_TOOLS_LOGGER = "ivy_lsp.mcp.tools"


def _tools_warnings(caplog):
    return [
        r
        for r in caplog.records
        if r.name == _TOOLS_LOGGER and r.levelno >= logging.WARNING
    ]


@pytest.mark.parametrize(
    "value, shown",
    [
        (_HUGE, f"an integer of {_HUGE.bit_length()} bits"),
        (-_HUGE, f"a negative integer of {_HUGE.bit_length()} bits"),
        (float("inf"), "inf"),
        (float("nan"), "nan"),
    ],
    ids=["huge-int", "huge-negative-int", "inf", "nan"],
)
def test_runner_deadline_is_the_budget_for_a_non_finite_timeout(value, shown, caplog):
    caplog.set_level(logging.WARNING, logger=_TOOLS_LOGGER)

    assert _runner_deadline("ivy_verify", {"timeout": value}) == 900.0

    warnings = _tools_warnings(caplog)
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "ivy_verify" in message
    assert shown in message


def test_runner_deadline_ignores_a_bool_timeout():
    # ivy_status's 10 s budget: ``True`` read as 1 would give 1 + 30 = 31.
    assert _runner_deadline("ivy_status", {"timeout": True}) == 10.0
    assert _runner_deadline("ivy_status", {"timeout": False}) == 10.0


# ---------------------------------------------------------------------------
# The refusal
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, timeout, budget",
    [("ivy_verify", 1000, "900"), ("ivy_iut_test", 400, "360")],
)
async def test_timeout_above_budget_is_refused_and_never_delegated(
    name, timeout, budget
):
    calls: list = []
    # ``safe_tool`` rebuilds the wrapper with the handler's globals, copying
    # ``_try_sidecar_delegation`` at decoration time: patch before decorating.
    with patch(
        "ivy_lsp.mcp.tools._try_sidecar_delegation", new_callable=AsyncMock
    ) as delegate:
        handler = _tool(name, calls)
        result = await handler(timeout=timeout)

    assert result.isError is True
    payload = _payload(result)
    assert payload["success"] is False
    assert f"above {name}'s budget" in payload["message"]
    assert payload["outcome"]["status"] == "ERROR"
    assert payload["outcome"]["reason"] == "internal_error"
    message = payload["message"]
    assert "'timeout'" in message
    assert budget in message
    assert f"tool_timeouts.{name}" in message
    delegate.assert_not_called()
    assert calls == []


@pytest.mark.asyncio
async def test_a_huge_positive_timeout_is_refused_without_raising():
    # ``:g`` converts an int to float, so the message must render it safely.
    calls: list = []
    with patch(
        "ivy_lsp.mcp.tools._try_sidecar_delegation", new_callable=AsyncMock
    ) as delegate:
        handler = _tool("ivy_verify", calls)
        result = await handler(timeout=_HUGE)

    assert result.isError is True
    payload = _payload(result)
    assert payload["success"] is False
    assert "above ivy_verify's budget" in payload["message"]
    assert payload["outcome"]["status"] == "ERROR"
    assert payload["outcome"]["reason"] == "internal_error"
    message = payload["message"]
    assert f"an integer of {_HUGE.bit_length()} bits" in message
    assert "900" in message
    assert "tool_timeouts.ivy_verify" in message
    delegate.assert_not_called()
    assert calls == []


@pytest.mark.asyncio
async def test_the_refusal_message_text_is_unchanged_for_a_finite_timeout():
    handler = _tool("ivy_verify", [])
    result = await handler(timeout=1000)

    assert _payload(result)["message"] == (
        "Invalid 'timeout': 1000 s is above ivy_verify's budget of 900 s. Pass "
        "'timeout' at or below 900, or raise the budget with "
        "tool_timeouts.ivy_verify in .ivy-lsp.yaml."
    )


@pytest.mark.asyncio
async def test_timeout_equal_to_the_budget_is_accepted():
    calls: list = []
    handler = _tool("ivy_verify", calls)
    result = await handler(timeout=900)

    assert getattr(result, "isError", False) is False
    assert calls == [900]


@pytest.mark.asyncio
async def test_a_raised_budget_accepts_the_larger_timeout(monkeypatch):
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_VERIFY", "1200")
    reset_config()
    calls: list = []
    handler = _tool("ivy_verify", calls)
    result = await handler(timeout=1000)

    assert getattr(result, "isError", False) is False
    assert calls == [1000]


@pytest.mark.asyncio
async def test_a_huge_negative_timeout_runs_with_the_budget_as_its_deadline():
    # Not refused (it is below the budget); the runner deadline must not raise.
    import ivy_lsp.mcp.tools as tools_mod

    calls: list = []
    deadlines: list = []
    real_wait = tools_mod._cancel_safe_wait_for

    async def recording_wait(coro, timeout):
        deadlines.append(timeout)
        return await real_wait(coro, timeout=timeout)

    # The wrapper copies ``_cancel_safe_wait_for`` at decoration time.
    with patch("ivy_lsp.mcp.tools._cancel_safe_wait_for", recording_wait):
        handler = _tool("ivy_verify", calls)
    result = await handler(timeout=-_HUGE)

    assert getattr(result, "isError", False) is False
    assert calls == [-_HUGE]
    assert deadlines == [900.0]


# ---------------------------------------------------------------------------
# The Field text and the per-file handler guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ivy_verify_timeout_field_states_the_ceiling():
    app = create_mcp_app(ToolContext(root="/tmp/test-caller-timeout"))
    tools = {t.name: t for t in await app.list_tools()}
    description = tools["ivy_verify"].inputSchema["properties"]["timeout"][
        "description"
    ]
    assert "refused" in description
    assert "tool_timeouts.ivy_verify" in description
    assert "900" in description


def test_verification_has_no_silent_broad_handler():
    from _silent_handlers import find_silent_broad_handlers

    import ivy_lsp

    path = Path(ivy_lsp.__file__).resolve().parent / "mcp/tools/verification.py"
    assert find_silent_broad_handlers(str(path)) == []
