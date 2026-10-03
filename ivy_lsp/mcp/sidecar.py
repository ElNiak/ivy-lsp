"""MCP HTTP sidecar for the unified LSP+MCP process.

Runs the MCP server as a Streamable HTTP endpoint in a daemon thread,
sharing the LSP server's live workspace state (SemanticModel,
RequirementGraph, WorkspaceIndexer) via ToolContext.from_lsp_server().

Usage (from IvyLanguageServer):
    thread, port, port_file = start_mcp_http_thread(lsp_server, port=19847)
"""

from __future__ import annotations

import asyncio
import json as _json
import logging
import os
import socket
import sys
import threading
import time as _time
from typing import Any, Iterator

from ivy_lsp.infra.observability import (
    LogCategory,
    log_phase,
    timed_phase,
    workspace_hash,
)

if sys.version_info >= (3, 11):
    from builtins import BaseExceptionGroup
else:
    from exceptiongroup import BaseExceptionGroup

logger = logging.getLogger(__name__)

_DEFAULT_MCP_PORT = 19847
_PORT_RETRY_RANGE = 10

#: The SDK logger that reports a crashed Streamable HTTP session
#: (``mcp/server/streamable_http_manager.py``).
_SESSION_MANAGER_LOGGER = "mcp.server.streamable_http_manager"


def _exception_leaves(exc: BaseException) -> Iterator[BaseException]:
    """Yield every leaf of *exc*: an exception group's members, recursively.

    A non-group exception is its own single leaf.
    """
    if isinstance(exc, BaseExceptionGroup):
        for member in exc.exceptions:
            yield from _exception_leaves(member)
    else:
        yield exc


class _ClosedStreamFilter(logging.Filter):
    """Reclassify the SDK's session-crash ERROR when the client closed the stream.

    The SDK logs ``Session <id> crashed: <group>`` at ERROR for every session
    whose client went away, so an ordinary disconnect read as a crash. Map #9
    ticket 05, ruling 3, keyed on every leaf of the exception group and on the
    in-flight registry:

    - every leaf ``ClosedResourceError``/``BrokenResourceError``, no call
      running and none in the completed tail -> DEBUG: nothing was lost;
    - a call running -> still ERROR, with ``pending=[(tool, elapsed_s,
      call_id)]``;
    - a call in the completed tail -> still ERROR, with
      ``reply_may_be_lost=[(tool, completed_ago_s, call_id)]``: the tool had
      returned and its reply hit the closed stream;
    - any other leaf -> the untouched ERROR. That rule is what still surfaces
      a real crash, so it must never be widened into "mostly closed".

    Never drops a record and always keeps ``exc_info``: it reclassifies, it
    does not hide. It has no broad ``except`` on purpose -- a filter that
    swallowed its own failure would silently hide the record it was judging.
    """

    def __init__(self, registry: Any) -> None:
        """Bind the filter to the registry it reads.

        Args:
            registry: The runner's ``InFlightRegistry``, passed in rather than
                imported here because ``ivy_lsp.mcp.tools`` imports the server
                modules this one sits beside.
        """
        # Imported here, never at module level: ``__main__`` imports this
        # module at load, and ``anyio`` comes only with the ``[mcp]`` extra, so
        # a top-level import made ``python -m ivy_lsp`` fail without it. Only
        # the sidecar builds a filter, and the sidecar needs the extra anyway.
        import anyio

        super().__init__()
        self._registry = registry
        #: What a client closing its stream raises inside the session's task
        #: group.
        self._closed_stream_errors = (
            anyio.ClosedResourceError,
            anyio.BrokenResourceError,
        )

    def filter(self, record: logging.LogRecord) -> bool:
        """Lower, annotate, or pass *record*; it is always kept.

        Args:
            record: A record logged on the session-manager logger.

        Returns:
            True, always.
        """
        exc = record.exc_info[1] if record.exc_info else None
        if exc is None:
            return True
        if not all(
            isinstance(leaf, self._closed_stream_errors)
            for leaf in _exception_leaves(exc)
        ):
            return True
        running, tail = self._registry.snapshot()
        if not running and not tail:
            record.levelno = logging.DEBUG
            record.levelname = "DEBUG"
            return True
        suffix = ""
        if running:
            suffix += f" pending={running!r}"
        if tail:
            suffix += f" reply_may_be_lost={tail!r}"
        # Render first: the SDK pre-formats its message, but a record with args
        # must not have a suffix spliced into its format string.
        record.msg = record.getMessage() + suffix
        record.args = ()
        return True


def _install_closed_stream_filter() -> _ClosedStreamFilter:
    """Attach one `_ClosedStreamFilter` to the SDK's session-manager logger.

    Idempotent: a second call returns the filter already installed, so the
    finding is never appended twice.

    Returns:
        The installed filter.
    """
    from ivy_lsp.mcp.tools import in_flight

    target = logging.getLogger(_SESSION_MANAGER_LOGGER)
    for existing in target.filters:
        if isinstance(existing, _ClosedStreamFilter):
            return existing
    installed = _ClosedStreamFilter(in_flight)
    target.addFilter(installed)
    return installed


def _find_available_port(start: int) -> int:
    """Find an available port starting from *start*, trying up to +10."""
    for offset in range(_PORT_RETRY_RANGE + 1):
        port = start + offset
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
                return port
        except OSError:
            continue
    raise RuntimeError(
        f"No available port found in range {start}-{start + _PORT_RETRY_RANGE}"
    )


def _write_port_file(root: str, port: int) -> str:
    """Write port to <runtime_dir>/ivy-mcp-{workspace_hash}.port, return the path."""
    # Lazy: this module is loaded by __main__ on installs without the [mcp]
    # extra, and the config module's loader logs.
    from ivy_lsp.infra.config import get_config

    ws_hash = workspace_hash(root)
    path = os.path.join(get_config().runtime_dir, f"ivy-mcp-{ws_hash}.port")
    try:
        with open(path, "w") as f:
            f.write(str(port))
            f.flush()
            os.fsync(f.fileno())
        logger.info("MCP port file written: %s (port=%d)", path, port)
    except OSError as exc:
        logger.warning("Failed to write MCP port file %s: %s", path, exc)
    return path


def _remove_port_file(path: str, port: int) -> bool:
    """Remove the port file at *path* if it still names *port*.

    Every sidecar host of one workspace writes the same file and the last
    writer wins, so a removal unlinks the file only while it still holds this
    sidecar's port (engine-landing ticket 43, ruling 4); the read-then-unlink
    race is accepted. The file is read as bytes, so a corrupt file cannot
    raise ``UnicodeDecodeError`` past the ``OSError`` handler.

    Runs inside the signal handler, so it never logs.

    Args:
        path: The exact path ``start_mcp_http_thread`` wrote.
        port: The port this sidecar wrote into it.

    Returns:
        True when the file was removed; False when it was missing,
        unreadable, or named another port.
    """
    try:
        with open(path, "rb") as f:
            data = f.read()
        if data.strip() != str(port).encode():
            return False
        os.unlink(path)
    except OSError:
        return False
    return True


def _health_middleware_factory(ctx: Any, start_time: float, mcp_app: Any = None) -> Any:
    """Create an ASGI middleware that handles /health requests.

    Returns an async callable(scope, receive, send) that responds to
    ``GET /health`` with JSON containing status, uptime, tool count,
    model status, workspace_root and this process's tool budgets.

    The body only ever grows (plugin hooks parse it): ``model_error`` names
    the exception behind ``model_status == "error"``, and ``budgets`` carries
    ``tool_timeout_scale``, ``delegation_margin`` and
    ``effective_tool_timeouts`` so a delegator can detect a budget skew.

    A failing model-status read logs on change only (engine-landing 61 R4):
    the first failure, and any failure that differs in type or message, logs
    a WARNING with the traceback; a repeat logs DEBUG; the first success after
    a failure logs one INFO line.

    Args:
        ctx: The tool context whose model status and root are reported.
        start_time: ``time.monotonic()`` at sidecar start, for the uptime.
        mcp_app: The FastMCP app being served; its registry is counted at
            request time. ``None`` reports ``tools_registered`` as null.
    """
    last_failure: tuple[str, str] | None = None

    async def _health_handler(scope: dict, receive: Any, send: Any) -> None:
        nonlocal last_failure
        from ivy_lsp.infra.config import get_config

        model_status = "unknown"
        model_error: str | None = None
        if ctx is not None and hasattr(ctx, "get_model_status"):
            try:
                model_status = ctx.get_model_status().get("state", "unknown")
            except Exception as exc:
                model_status = "error"
                model_error = f"{type(exc).__name__}: {exc}"
                failure = (type(exc).__name__, str(exc))
                if failure == last_failure:
                    logger.debug("/health model status still failing: %s", model_error)
                else:
                    logger.warning(
                        "/health could not read the model status: %s",
                        model_error,
                        exc_info=True,
                    )
                last_failure = failure
            else:
                if last_failure is not None:
                    logger.info("/health model status read recovered")
                    last_failure = None
        tools_registered = (
            len(await mcp_app.list_tools()) if mcp_app is not None else None
        )
        cfg = get_config()
        body = _json.dumps(
            {
                "status": "ok",
                "uptime_seconds": round(_time.monotonic() - start_time, 1),
                "tools_registered": tools_registered,
                "model_status": model_status,
                "model_error": model_error,
                "workspace_root": getattr(ctx, "root", ""),
                "budgets": {
                    "tool_timeout_scale": cfg.tool_timeout_scale,
                    "delegation_margin": cfg.delegation_margin,
                    "effective_tool_timeouts": cfg.effective_tool_timeouts(),
                },
            }
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [[b"content-type", b"application/json"]],
            }
        )
        await send({"type": "http.response.body", "body": body})

    return _health_handler


def start_mcp_http_thread(
    lsp_server: Any,
    port: int = 0,
) -> tuple[threading.Thread, int, str]:
    """Start the MCP HTTP sidecar in a daemon thread.

    Args:
        lsp_server: The IvyLanguageServer instance to bridge.
        port: Desired port (0 = use default 19847). Auto-increments
            on conflict up to +10.

    Returns:
        (thread, actual_port, port_file_path) — the daemon thread, the bound
        port, and the port file written for it. The caller owns the file's
        removal: ``_remove_port_file(port_file_path, actual_port)``.

    Raises:
        RuntimeError: If no port is available or dependencies are missing.
    """
    from ivy_lsp.mcp.context import ToolContext
    from ivy_lsp.mcp.server import create_mcp_app

    with timed_phase(
        logger,
        category=LogCategory.MILESTONE,
        phase="mcp-sidecar",
        name="start_mcp_http_thread",
        channel="mcp",
        payload={"requested_port": port},
    ):
        ctx = ToolContext.from_lsp_server(lsp_server)

        # Fallback: indexer not initialized yet, use env var from start-ivy-server.sh
        if not ctx.root:
            ctx.root = os.environ.get("IVY_WORKSPACE_ROOT", os.getcwd())
            logger.info("Sidecar using workspace root from env: %s", ctx.root)

        if port <= 0:
            port = _DEFAULT_MCP_PORT

        actual_port = _find_available_port(port)

        mcp_app = create_mcp_app(ctx)

        # Readiness barrier: port file is written only after uvicorn binds,
        # preventing health-check race conditions.
        ready_event = threading.Event()

        def _run_sidecar():
            """Entry point for the daemon thread — runs its own event loop."""
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(
                    _serve_mcp_http(
                        mcp_app,
                        actual_port,
                        ctx.root,
                        ctx=ctx,
                        ready_event=ready_event,
                    )
                )
            except Exception:
                logger.error("MCP HTTP sidecar crashed", exc_info=True)
            finally:
                ready_event.set()  # unblock main thread even on crash
                loop.close()

        thread = threading.Thread(
            target=_run_sidecar,
            name="mcp-http-sidecar",
            daemon=True,
        )
        thread.start()

        # Wait for uvicorn to actually bind the port before writing the port file
        if not ready_event.wait(timeout=10.0):
            logger.warning(
                "MCP sidecar did not become ready within 10s; "
                "writing port file anyway"
            )
        port_file_path = _write_port_file(ctx.root, actual_port)

    logger.info(
        "MCP HTTP sidecar started on 127.0.0.1:%d (thread=%s, port_file=%s)",
        actual_port,
        thread.name,
        port_file_path,
    )
    log_phase(
        logger,
        category=LogCategory.MILESTONE,
        phase="mcp-sidecar",
        message="MCP sidecar thread started",
        data={"port": actual_port, "workspace_root": ctx.root},
        level=logging.INFO,
    )
    return thread, actual_port, port_file_path


async def _serve_mcp_http(
    mcp_app: Any,
    port: int,
    workspace_root: str,
    ctx: Any = None,
    ready_event: threading.Event | None = None,
) -> None:
    """Run the FastMCP app via uvicorn's Streamable HTTP transport."""
    try:
        import uvicorn
    except ImportError:
        logger.error(
            "uvicorn not installed — MCP HTTP sidecar disabled. "
            "Install with: pip install ivy-lsp[mcp]"
        )
        return

    # FastMCP exposes an ASGI app via streamable_http_app()
    try:
        asgi_app = mcp_app.streamable_http_app()
    except AttributeError:
        # Fallback: try sse_app() for older mcp versions
        try:
            asgi_app = mcp_app.sse_app()
            logger.info("Using SSE transport (mcp <1.8)")
        except AttributeError:
            logger.error(
                "FastMCP has no streamable_http_app() or sse_app() — "
                "upgrade mcp package to >= 1.0"
            )
            return

    # Wrap the ASGI app with a health-check middleware
    sidecar_start_time = _time.monotonic()
    _health_handler = _health_middleware_factory(
        ctx, start_time=sidecar_start_time, mcp_app=mcp_app
    )

    async def _health_middleware(scope: dict, receive: Any, send: Any) -> None:
        """ASGI middleware that intercepts /health requests."""
        if scope["type"] == "http" and scope["path"] == "/health":
            await _health_handler(scope, receive, send)
            return
        await asgi_app(scope, receive, send)

    async def _prewarm_model():
        """Pre-warm the semantic model after LSP initialization completes."""
        from ivy_lsp.infra.config import get_config

        cfg = get_config()
        if not cfg.prewarm_model:
            logger.info("[MCP-PREWARM] Model pre-warm disabled by config")
            return
        # Wait for LSP to finish initializing
        await asyncio.sleep(5)
        try:
            if hasattr(ctx, "get_model") and callable(ctx.get_model):
                import inspect

                result = ctx.get_model()
                if inspect.isawaitable(result):
                    await result
                logger.info("[MCP-PREWARM] Model pre-warm completed")
        except Exception:
            logger.warning("[MCP-PREWARM] Model pre-warm failed", exc_info=True)

    if ctx is not None:
        asyncio.create_task(_prewarm_model())

    # Before the server exists, so no session can crash unfiltered.
    _install_closed_stream_filter()
    config = uvicorn.Config(
        app=_health_middleware,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)

    async def _signal_ready() -> None:
        """Poll uvicorn until it starts, then signal the readiness event."""
        while not server.started:
            await asyncio.sleep(0.05)
        if ready_event is not None:
            ready_event.set()

    asyncio.create_task(_signal_ready())

    logger.info("[MCP-HTTP-READY] Serving on http://127.0.0.1:%d/mcp", port)
    log_phase(
        logger,
        category=LogCategory.MILESTONE,
        phase="mcp-sidecar",
        message="MCP HTTP ready",
        data={"port": port, "workspace_root": workspace_root},
        level=logging.INFO,
    )
    await server.serve()
