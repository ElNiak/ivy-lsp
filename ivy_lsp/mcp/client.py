"""Sidecar client for the lazy bridge upgrade mechanism.

Handles:
- Global sidecar client state (get/set)
- Port file reading and workspace hash computation
- Sidecar health check and workspace validation
- MCP client connection via streamablehttp_client

This module is imported by both mcp_server.py (monitor) and
tools/__init__.py (safe_tool delegation). It must NOT import
from either to avoid circular imports.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

# --- Global sidecar client state ---
_sidecar_client: Any | None = None
_sidecar_port: int | None = None  # Discovered port (set by monitor thread)
_list_tools_cache: set[int] = (
    set()
)  # Ports with warm list_tools; cleared on port change


def get_sidecar_client() -> Any | None:
    """Read the current sidecar client. Used by safe_tool."""
    return _sidecar_client


def set_sidecar_client(client: Any | None) -> None:
    """Swap the sidecar client reference (atomic under CPython GIL)."""
    global _sidecar_client
    _sidecar_client = client


def get_sidecar_port() -> int | None:
    """Read the discovered sidecar port. Set by the monitor thread."""
    return _sidecar_port


def set_sidecar_port(port: int | None) -> None:
    """Store the discovered sidecar port (monitor thread writes, safe_tool reads)."""
    global _sidecar_port
    if port != _sidecar_port:
        _list_tools_cache.clear()
    _sidecar_port = port


def read_port_file(
    port_dir: str | None = None, ws_hash: str | None = None
) -> int | None:
    """Read the sidecar port from ``<port_dir>/ivy-mcp-{ws_hash}.port``.

    Args:
        port_dir: Where the port file lives; the configured ``runtime_dir``
            when omitted (the directory ``_write_port_file`` writes to).
        ws_hash: The workspace hash the file is keyed on.

    Returns:
        The port, or ``None`` if the file is missing, corrupt, or *ws_hash*
        is None.
    """
    if ws_hash is None:
        return None
    if port_dir is None:
        from ivy_lsp.infra.config import get_config

        port_dir = get_config().runtime_dir
    path = os.path.join(port_dir, f"ivy-mcp-{ws_hash}.port")
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _fetch_health_sync(port: int) -> dict | None:
    """Fetch sidecar ``/health`` (synchronous, for use via ``asyncio.to_thread``)."""
    url = f"http://127.0.0.1:{port}/health"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode())
    except Exception:
        logger.debug("Sidecar health check failed on port %d", port)
    return None


async def _fetch_health(port: int) -> dict | None:
    """Async wrapper around the synchronous health check."""
    return await asyncio.to_thread(_fetch_health_sync, port)


async def validate_sidecar_workspace(port: int, expected_root: str) -> bool:
    """Check that the sidecar's ``workspace_root`` matches ours."""
    health = await _fetch_health(port)
    if health is None:
        return False
    sidecar_root = health.get("workspace_root", "")
    if not sidecar_root:
        logger.debug("Sidecar /health missing workspace_root")
        return False
    match = os.path.realpath(sidecar_root) == os.path.realpath(expected_root)
    if not match:
        logger.debug(
            "Workspace mismatch: ours=%s sidecar=%s", expected_root, sidecar_root
        )
    return match


async def connect_to_sidecar(port: int) -> Any:
    """Establish an MCP client session to the sidecar.

    Returns a ``ClientSession`` that can call tools, or ``None`` on failure.
    Stores the transport context manager on the session as ``_transport_ctx``
    for cleanup by :func:`disconnect_sidecar`.
    """
    try:
        from mcp import ClientSession  # type: ignore[import-not-found]
        from mcp.client.streamable_http import (
            streamablehttp_client,  # type: ignore[import-not-found]
        )

        url = f"http://127.0.0.1:{port}/mcp"
        transport_ctx = streamablehttp_client(url)
        read_stream, write_stream, _ = await transport_ctx.__aenter__()

        session = ClientSession(read_stream, write_stream)
        await session.__aenter__()
        await session.initialize()

        # Pre-populate tool output schema cache to prevent deadlock.
        # Without this, the first call_tool() triggers _validate_tool_result()
        # which calls list_tools() on the SAME SSE connection that's still
        # streaming the tool response — causing a transport deadlock.
        try:
            await session.list_tools()
            logger.debug(
                "[SIDECAR-CLIENT] Pre-cached %d tool schemas",
                len(session._tool_output_schemas),
            )
        except Exception:
            logger.debug("[SIDECAR-CLIENT] list_tools pre-cache failed", exc_info=True)

        session._transport_ctx = transport_ctx  # type: ignore[attr-defined]
        logger.info("[SIDECAR-CLIENT] Connected to sidecar on port %d", port)
        return session
    except Exception:
        logger.warning(
            "[SIDECAR-CLIENT] Failed to connect to port %d", port, exc_info=True
        )
        return None


async def disconnect_sidecar(session: Any) -> None:
    """Clean up an MCP client session and its transport."""
    try:
        await session.__aexit__(None, None, None)
    except Exception:
        logger.debug("Session cleanup failed", exc_info=True)
    try:
        ctx = getattr(session, "_transport_ctx", None)
        if ctx is not None:
            await ctx.__aexit__(None, None, None)
    except Exception:
        logger.debug("Transport cleanup failed", exc_info=True)


async def _cancel_safe_wait_for(coro, timeout):
    """Like ``asyncio.wait_for`` but prevents ``CancelledError`` from leaking.

    Uses ``asyncio.wait()`` + manual cancel instead of ``wait_for()``, so the
    cancellation happens on a child task — not on the transport-bound calling
    task.  This prevents ``CancelledError`` from disrupting the HTTP/SSE
    connection that delivers the timeout response to the client.

    A done-callback is registered before cancellation to consume orphaned
    results from ``run_in_executor`` tasks that complete after the timeout.
    Without this, the completed task's result can flow back into the MCP SDK's
    request handler and trigger a second ``message.respond()`` call, crashing
    the server with ``AssertionError: Request already responded to``.
    """
    task = asyncio.ensure_future(coro)
    done, _ = await asyncio.wait({task}, timeout=timeout)
    if task in done:
        return task.result()

    def _discard_result(t):
        try:
            t.result()
        except Exception:
            pass

    task.add_done_callback(_discard_result)
    task.cancel()
    try:
        await asyncio.shield(task)
    except (asyncio.CancelledError, Exception):
        pass
    raise asyncio.TimeoutError()


async def call_sidecar_once(
    port: int, tool_name: str, kwargs: dict, timeout: float
) -> Any:
    """Single-shot sidecar call with per-call connection lifecycle.

    Creates a fresh streamablehttp_client + ClientSession, calls the tool,
    and lets async-with scoping handle all cleanup. Returns the CallToolResult
    on success, or None on any failure (caller falls through to local).
    """
    try:
        from mcp import ClientSession  # type: ignore[import-not-found]
        from mcp.client.streamable_http import (
            streamablehttp_client,  # type: ignore[import-not-found]
        )

        url = f"http://127.0.0.1:{port}/mcp"
        async with streamablehttp_client(url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                if port not in _list_tools_cache:
                    await session.list_tools()
                    _list_tools_cache.add(port)
                return await _cancel_safe_wait_for(
                    session.call_tool(tool_name, kwargs), timeout
                )
    except asyncio.TimeoutError:
        logger.warning("[SIDECAR-TIMEOUT] %s timed out after %.1fs", tool_name, timeout)
        return None
    except Exception:
        logger.warning("[SIDECAR-ERROR] %s call failed", tool_name, exc_info=True)
        return None
