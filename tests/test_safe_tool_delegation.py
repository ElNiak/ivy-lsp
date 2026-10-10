"""Tests for safe_tool sidecar delegation and error handling."""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp.types import CallToolResult, TextContent

from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.client import LostInFlight, call_sidecar_once
from ivy_lsp.mcp.tools import (
    _cancel_safe_wait_for,
    _error_result,
    _try_sidecar_delegation,
)


@pytest.fixture(autouse=True)
def _host_holds_no_workspace():
    """The host on 19847 holds no workspace, as the caller does: a call is sent."""
    sidecar_client.set_sidecar_host_selection(19847, {"group": None, "layers": []})
    yield
    sidecar_client.set_sidecar_host_selection(None, None)


# ---------------------------------------------------------------------------
# call_sidecar_once tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_call_sidecar_once_success():
    """call_sidecar_once returns the CallToolResult on success."""
    mock_result = MagicMock(spec=CallToolResult)
    mock_result.content = [MagicMock(text='{"delegated": true}')]

    mock_session = AsyncMock()
    mock_session.call_tool.return_value = mock_result
    mock_session.list_tools.return_value = MagicMock(tools=[])
    mock_session.initialize.return_value = None

    with patch("mcp.client.streamable_http.streamablehttp_client") as mock_transport:
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__.return_value = (AsyncMock(), AsyncMock(), None)
        mock_transport.return_value = mock_ctx

        with patch("mcp.ClientSession") as mock_session_cls:
            mock_session_ctx = AsyncMock()
            mock_session_ctx.__aenter__.return_value = mock_session
            mock_session_cls.return_value = mock_session_ctx

            result = await call_sidecar_once(19847, "ivy_status", {}, 5.0)

    assert result is mock_result
    mock_session.call_tool.assert_called_once_with("ivy_status", {})


@pytest.mark.asyncio
async def test_call_sidecar_once_connection_failure():
    """call_sidecar_once returns None when connection fails."""
    with patch(
        "mcp.client.streamable_http.streamablehttp_client",
        side_effect=ConnectionError("refused"),
    ):
        result = await call_sidecar_once(19847, "ivy_status", {}, 5.0)

    assert result is None


@pytest.mark.asyncio
async def test_call_sidecar_once_timeout():
    """A wait expiring after the send is lost-in-flight, never None (61 R2)."""

    async def hang(*args, **kwargs):
        await asyncio.sleep(999)

    mock_session = AsyncMock()
    mock_session.call_tool.side_effect = hang
    mock_session.list_tools.return_value = MagicMock(tools=[])
    mock_session.initialize.return_value = None

    with patch("mcp.client.streamable_http.streamablehttp_client") as mock_transport:
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__.return_value = (AsyncMock(), AsyncMock(), None)
        mock_transport.return_value = mock_ctx

        with patch("mcp.ClientSession") as mock_session_cls:
            mock_session_ctx = AsyncMock()
            mock_session_ctx.__aenter__.return_value = mock_session
            mock_session_cls.return_value = mock_session_ctx

            result = await call_sidecar_once(19847, "ivy_test", {}, 0.05)

    assert isinstance(result, LostInFlight)
    assert result.tool == "ivy_test"


@pytest.mark.asyncio
async def test_local_only_skips_sidecar_delegation():
    """Tools marked local_only bypass sidecar delegation even when a port exists."""
    old_port = sidecar_client.get_sidecar_port()
    try:
        sidecar_client.set_sidecar_port(19847)

        with patch(
            "ivy_lsp.mcp.tools.call_sidecar_once",
            new_callable=AsyncMock,
        ) as mock_call:
            result = await _try_sidecar_delegation(
                "ivy_workflow_state", {"action": "get"}, 10.0
            )

        assert result is None
        mock_call.assert_not_called()
    finally:
        sidecar_client.set_sidecar_port(old_port)


@pytest.mark.asyncio
async def test_non_local_only_delegates_to_sidecar():
    """Tools without local_only still attempt sidecar delegation."""
    old_port = sidecar_client.get_sidecar_port()
    try:
        sidecar_client.set_sidecar_port(19847)
        mock_result = MagicMock(spec=CallToolResult)

        with patch(
            "ivy_lsp.mcp.tools.call_sidecar_once",
            new_callable=AsyncMock,
            return_value=mock_result,
        ) as mock_call:
            result = await _try_sidecar_delegation(
                "ivy_verify", {"test_file": "t.ivy"}, 900.0
            )

        assert result is mock_result
        mock_call.assert_called_once()
    finally:
        sidecar_client.set_sidecar_port(old_port)


async def _route_line(caplog, route) -> str:
    """The one ``[TOOL-ROUTE] … -> sidecar`` line of a delegated call."""
    old_route = sidecar_client.get_sidecar_route()
    caplog.set_level(logging.DEBUG, logger="ivy_lsp.mcp.tools")
    try:
        sidecar_client.set_sidecar_route(route)
        with patch(
            "ivy_lsp.mcp.tools.call_sidecar_once",
            new_callable=AsyncMock,
            return_value=MagicMock(spec=CallToolResult),
        ):
            await _try_sidecar_delegation("ivy_verify", {"test_file": "t.ivy"}, 900.0)
    finally:
        sidecar_client.set_sidecar_route(old_route)
    (line,) = [
        r.getMessage()
        for r in caplog.records
        if r.name == "ivy_lsp.mcp.tools" and "-> sidecar" in r.getMessage()
    ]
    return line


@pytest.mark.asyncio
@pytest.mark.parametrize("rule", [sidecar_client.ROUTE_OWN, sidecar_client.ROUTE_SLOT])
async def test_the_route_line_says_whose_server_the_call_goes_to(caplog, rule):
    """A reading must tell the session's own server from the workspace slot's."""
    line = await _route_line(caplog, (19847, rule))

    assert f"-> sidecar (port 19847, {rule}, delegation deadline" in line


@pytest.mark.asyncio
async def test_the_route_line_says_so_when_the_port_has_no_recorded_rule(caplog):
    old_route = sidecar_client.get_sidecar_route()
    caplog.set_level(logging.DEBUG, logger="ivy_lsp.mcp.tools")
    try:
        sidecar_client.set_sidecar_route(None)
        with (
            patch("ivy_lsp.mcp.tools.get_sidecar_port", return_value=19847),
            patch(
                "ivy_lsp.mcp.tools.call_sidecar_once",
                new_callable=AsyncMock,
                return_value=MagicMock(spec=CallToolResult),
            ),
        ):
            await _try_sidecar_delegation("ivy_verify", {"test_file": "t.ivy"}, 900.0)
    finally:
        sidecar_client.set_sidecar_route(old_route)

    (line,) = [
        r.getMessage()
        for r in caplog.records
        if r.name == "ivy_lsp.mcp.tools" and "-> sidecar" in r.getMessage()
    ]
    assert "-> sidecar (port 19847, rule not recorded, delegation deadline" in line


# ---------------------------------------------------------------------------
# _error_result helper tests
# ---------------------------------------------------------------------------


def test_error_result_has_isError_true():
    """_error_result returns a CallToolResult with isError=True."""
    result = _error_result({"success": False, "message": "boom", "tool": "test"})
    assert isinstance(result, CallToolResult)
    assert result.isError is True
    assert len(result.content) == 1
    assert isinstance(result.content[0], TextContent)
    assert "boom" in result.content[0].text


def test_error_result_timeout_message():
    """_error_result includes timeout-specific text when timeout flag is set."""
    result = _error_result(
        {
            "success": False,
            "message": "Tool timed out after 60s",
            "timeout": True,
            "tool": "ivy_analysis",
        }
    )
    assert result.isError is True
    assert "timed out" in result.content[0].text
    assert "ivy_analysis" in result.content[0].text


# ---------------------------------------------------------------------------
# _cancel_safe_wait_for tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_safe_wait_for_success():
    """Returns the result when coroutine completes within timeout."""

    async def fast():
        return 42

    result = await _cancel_safe_wait_for(fast(), timeout=5.0)
    assert result == 42


@pytest.mark.asyncio
async def test_cancel_safe_wait_for_timeout():
    """Raises asyncio.TimeoutError when coroutine exceeds timeout."""

    async def slow():
        await asyncio.sleep(999)

    with pytest.raises(asyncio.TimeoutError):
        await _cancel_safe_wait_for(slow(), timeout=0.05)


@pytest.mark.asyncio
async def test_cancel_safe_wait_for_no_cancel_leak():
    """CancelledError does not propagate to the caller after timeout."""
    cancel_seen = False

    async def slow():
        nonlocal cancel_seen
        try:
            await asyncio.sleep(999)
        except asyncio.CancelledError:
            cancel_seen = True
            raise

    with pytest.raises(asyncio.TimeoutError):
        await _cancel_safe_wait_for(slow(), timeout=0.05)

    # Give the event loop a tick to process the cancellation
    await asyncio.sleep(0.01)
    assert cancel_seen, "Inner task should have been cancelled"


@pytest.mark.asyncio
async def test_cancel_safe_wait_for_timeout_reaches_no_loop_exception_handler():
    """The discarded task's CancelledError never escapes its done-callback.

    Ticket 14's finding: ``_discard_result`` called ``t.result()`` on the
    cancelled task, and asyncio logged ``Exception in callback`` at ERROR on
    every timeout.
    """
    loop = asyncio.get_running_loop()
    reported: list = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    try:

        async def slow():
            await asyncio.sleep(999)

        with pytest.raises(asyncio.TimeoutError):
            await _cancel_safe_wait_for(slow(), timeout=0.05)
        await asyncio.sleep(0.01)
    finally:
        loop.set_exception_handler(previous)

    assert reported == []


@pytest.mark.asyncio
async def test_cancel_safe_wait_for_logs_the_discarded_outcome_at_debug(caplog):
    """A late failure of the timed-out task is logged with context, not passed."""
    caplog.set_level(logging.DEBUG, logger="ivy_lsp.mcp.client")

    async def fails_when_cancelled():
        try:
            await asyncio.sleep(999)
        except asyncio.CancelledError:
            raise ValueError("late failure")

    with pytest.raises(asyncio.TimeoutError):
        await _cancel_safe_wait_for(fails_when_cancelled(), timeout=0.05)
    await asyncio.sleep(0.01)

    records = [r for r in caplog.records if r.name == "ivy_lsp.mcp.client"]
    assert any(
        "ValueError('late failure')" in r.getMessage() and "0.05" in r.getMessage()
        for r in records
    )
    assert all(r.levelno == logging.DEBUG for r in records)


@pytest.mark.asyncio
async def test_cancel_safe_wait_for_propagates_exception():
    """If the coroutine raises, the exception propagates through."""

    async def broken():
        raise ValueError("test error")

    with pytest.raises(ValueError, match="test error"):
        await _cancel_safe_wait_for(broken(), timeout=5.0)


# ---------------------------------------------------------------------------
# Fix 2A: _cleanup_sidecar tests (cancel scope shielding)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cleanup_sidecar_catches_runtime_error():
    """RuntimeError('cancel scope') in disconnect does not propagate."""
    from ivy_lsp.mcp.tools import _cleanup_sidecar

    mock_client = AsyncMock()
    with patch(
        "ivy_lsp.mcp.client.disconnect_sidecar",
        new_callable=AsyncMock,
        side_effect=RuntimeError("Attempted to exit a cancel scope that isn't current"),
    ):
        # Should not raise
        await _cleanup_sidecar(mock_client)


@pytest.mark.asyncio
async def test_cleanup_sidecar_catches_cancelled_error():
    """CancelledError in disconnect does not propagate."""
    from ivy_lsp.mcp.tools import _cleanup_sidecar

    mock_client = AsyncMock()
    with patch(
        "ivy_lsp.mcp.client.disconnect_sidecar",
        new_callable=AsyncMock,
        side_effect=asyncio.CancelledError(),
    ):
        await _cleanup_sidecar(mock_client)


@pytest.mark.asyncio
async def test_cleanup_sidecar_timeout():
    """Cleanup returns within 3s+ even if disconnect hangs."""
    from ivy_lsp.mcp.tools import _cleanup_sidecar

    mock_client = AsyncMock()

    async def hang(*_args, **_kwargs):
        await asyncio.sleep(999)

    with patch("ivy_lsp.mcp.client.disconnect_sidecar", new=hang):
        import time as _time

        start = _time.monotonic()
        await _cleanup_sidecar(mock_client)
        elapsed = _time.monotonic() - start
        # Should complete within ~3s timeout + small margin
        assert elapsed < 5.0
