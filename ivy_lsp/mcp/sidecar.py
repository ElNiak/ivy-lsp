"""MCP HTTP sidecar for the unified LSP+MCP process.

Runs the MCP server as a Streamable HTTP endpoint in a daemon thread,
sharing the LSP server's live workspace state (SemanticModel,
RequirementGraph, WorkspaceIndexer) via ToolContext.from_lsp_server().

Usage (from IvyLanguageServer):
    thread, port, port_file, session_slot = start_mcp_http_thread(
        lsp_server, port=19847
    )
"""

from __future__ import annotations

import asyncio
import json as _json
import logging
import os
import socket
import threading
import time as _time
from typing import Any, Iterator

from ivy_lsp.infra.engine_code import running_engine
from ivy_lsp.infra.observability import (
    LogCategory,
    log_phase,
    timed_phase,
    workspace_hash,
)
from ivy_lsp.infra.observability.session import (
    CLAUDE_ABSENT,
    CLAUDE_CONFIRMED,
    CLAUDE_UNDETERMINED,
    claude_process_state,
    pinned_session_id,
)
from ivy_lsp.mcp.client import list_session_slots, port_file_path, session_slot_path
from ivy_lsp.mcp.sdk_requirement import require_mcp_sdk

logger = logging.getLogger(__name__)

_DEFAULT_MCP_PORT = 19847
_PORT_RETRY_RANGE = 10
#: How long a start waits for its sidecar to serve before giving up on it.
_READY_TIMEOUT_S = 10.0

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


class SidecarNotServingError(RuntimeError):
    """The sidecar did not reach serving, so no slot was written for its port."""


class _SidecarStart:
    """The race between a sidecar reaching serving and its start giving up.

    Exactly one side wins. The sidecar thread calls ``serving()`` once uvicorn
    has started; the starting thread calls ``give_up()`` when the sidecar ended
    first or did not serve in time. A sidecar that starts serving after the
    start gave up is told to exit, so no sidecar serves without its slots and
    no slot names a sidecar that does not serve.
    """

    def __init__(self) -> None:
        self._race = threading.Lock()
        self._serving = False
        self._given_up = False
        self.settled = threading.Event()

    def serving(self) -> bool:
        """Report that uvicorn has started.

        Returns:
            True when the start still waits for this sidecar; False when it
            gave up, and the sidecar must exit.
        """
        with self._race:
            if not self._given_up:
                self._serving = True
            outcome = self._serving
        self.settled.set()
        return outcome

    def ended(self) -> None:
        """Report that the sidecar thread is finishing, however it finishes."""
        self.settled.set()

    def give_up(self) -> bool:
        """Give up on a sidecar that is not serving.

        Returns:
            True when the sidecar is not serving, so the start gave up; False
            when it already serves, so the start goes on.
        """
        with self._race:
            if not self._serving:
                self._given_up = True
            return self._given_up


def _bind_available_port(start: int) -> socket.socket:
    """Bind 127.0.0.1 on the first free port from *start* to *start* + 10.

    The socket stays bound and is handed to uvicorn, so no other process can
    take the port between this choice and the sidecar serving on it.

    Args:
        start: The first port to try.

    Returns:
        The bound socket, not yet listening.

    Raises:
        RuntimeError: If every port in the range is taken.
    """
    for offset in range(_PORT_RETRY_RANGE + 1):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", start + offset))
        except OSError:
            sock.close()
            continue
        return sock
    raise RuntimeError(
        f"No available port found in range {start}-{start + _PORT_RETRY_RANGE}"
    )


def _write_port(path: str, port: int) -> OSError | None:
    """Write *port*, alone, to *path* and flush it to disk.

    Returns:
        ``None`` when the file was written, else the error that stopped it.
    """
    try:
        with open(path, "w") as f:
            f.write(str(port))
            f.flush()
            os.fsync(f.fileno())
    except OSError as exc:
        return exc
    return None


def _write_port_file(root: str, port: int) -> str:
    """Write port to <runtime_dir>/ivy-mcp-{workspace_hash}.port, return the path."""
    path = port_file_path(workspace_hash(root))
    error = _write_port(path, port)
    if error is None:
        logger.info("MCP port file written: %s (port=%d)", path, port)
    else:
        logger.warning("Failed to write MCP port file %s: %s", path, error)
    return path


def _write_session_slot(root: str, port: int, claude_pid: int) -> str:
    """Write *port* to the session slot of *claude_pid* and *root*'s workspace.

    The workspace slot names whichever host started last. The session slot
    names this host for one reader: the delegator whose parent is the same
    Claude Code process.

    Args:
        root: The workspace root the sidecar serves.
        port: The port the sidecar bound.
        claude_pid: The Claude Code process this host serves.

    Returns:
        The slot's path, written or not: the caller removes exactly this path.
    """
    path = session_slot_path(workspace_hash(root), claude_pid)
    error = _write_port(path, port)
    if error is None:
        logger.info(
            "MCP session slot written: %s (port=%d, Claude Code pid=%d)",
            path,
            port,
            claude_pid,
        )
    else:
        logger.warning("Failed to write MCP session slot %s: %s", path, error)
    return path


def _confirmed_claude_parent() -> int | None:
    """The Claude Code process this host serves: its parent, when confirmed.

    A host is its session's own only when its parent is a live Claude Code
    process by Claude Code's own record. Any other parent (another editor, a
    wrapper that stays alive between the two, a hand run) gets no session
    slot, and that session's delegated tools follow the workspace slot.

    An answer of "cannot tell" is asked once more, because a host that gives
    up writes no session slot for as long as it lives.

    Returns:
        The parent's pid, or ``None`` when it is not a confirmed Claude Code
        process.
    """
    parent = os.getppid()
    state = claude_process_state(parent)
    if state == CLAUDE_UNDETERMINED:
        state = claude_process_state(parent)
    if state == CLAUDE_CONFIRMED:
        return parent
    logger.info(
        "No MCP session slot: parent process %d is not a confirmed Claude Code "
        "process (%s); this session's delegated tools follow the workspace slot",
        parent,
        state,
    )
    return None


#: How long one reaping pass may keep starting checks. A check costs a file
#: read and, for a pid Claude Code has a record of, one ``ps`` under its 2 s
#: guard; slots the pass does not reach wait for the next sidecar start.
_SESSION_SLOT_REAP_BUDGET_S = 10.0


def _reap_session_slots(
    root: str, keep: str | None, budget_s: float = _SESSION_SLOT_REAP_BUDGET_S
) -> tuple[int, int, int]:
    """Remove the session slots dead sessions of *root*'s workspace left behind.

    A host that is killed outright leaves its session slot. Only slots of this
    workspace are looked at, never the workspace slot and never another
    workspace's files. A slot is removed only when its owner is definitely not
    a live Claude Code process; a slot whose owner could not be judged stays,
    because a slow ``ps`` must not cost a live session its slot. Between the
    check and the unlink a new Claude Code process could reuse the pid; that
    race is accepted.

    Args:
        root: The workspace root this host serves.
        keep: This host's own session slot, which is never judged.
        budget_s: Seconds after which no further check is started.

    Returns:
        ``(removed, left_undetermined, not_reached)``.
    """
    deadline = _time.monotonic() + budget_s
    removed = undetermined = not_reached = 0
    for path, claude_pid in list_session_slots(workspace_hash(root)):
        if path == keep:
            continue
        if _time.monotonic() >= deadline:
            not_reached += 1
            continue
        state = claude_process_state(claude_pid)
        if state == CLAUDE_UNDETERMINED:
            undetermined += 1
        elif state == CLAUDE_ABSENT:
            try:
                os.unlink(path)
            except OSError as exc:
                logger.debug("Stale MCP session slot %s not removed: %s", path, exc)
            else:
                removed += 1
    if removed or undetermined or not_reached:
        logger.info(
            "MCP session slots of dead sessions: removed %d, %d left undetermined "
            "(ps gave no answer), %d not reached within %g s",
            removed,
            undetermined,
            not_reached,
            budget_s,
        )
    return removed, undetermined, not_reached


def _remove_port_file(path: str, port: int) -> bool:
    """Remove the port file at *path* if it still names *port*.

    Guards the workspace slot and the session slot alike. Every sidecar host
    of one workspace writes the same workspace slot and the last writer wins,
    and a later host of the same Claude Code process rewrites the session
    slot, so a removal unlinks a file only while it still holds this
    sidecar's port; the read-then-unlink race is accepted. The file is read
    as bytes, so a corrupt file cannot raise ``UnicodeDecodeError`` past the
    ``OSError`` handler.

    Runs inside the signal handler, so it never logs.

    Args:
        path: An exact path ``start_mcp_http_thread`` wrote.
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


def _host_selection(ctx: Any) -> dict | None:
    """The selection the Language Server behind *ctx* holds, as ``/health`` states it.

    Read live from the server's workspace context at each answer.

    Args:
        ctx: The sidecar's tool context.

    Returns:
        :func:`~ivy_lsp.core.workspace.active_workspace.selection_summary` of
        the server's selection; ``None`` when *ctx* has no Language Server or
        the server has not yet restored its session's selection, so that its
        start-up default is never stated as a selection.
    """
    from ivy_lsp.core.workspace.active_workspace import selection_summary

    server = getattr(ctx, "_lsp_server_ref", None)
    context = getattr(server, "_workspace_context", None)
    if context is None or not getattr(context, "selection_restored", False):
        return None
    return selection_summary(context.active_workspace)


def _health_middleware_factory(
    ctx: Any, start_time: float, mcp_app: Any = None, owner_pid: int | None = None
) -> Any:
    """Create an ASGI middleware that handles /health requests.

    Returns an async callable(scope, receive, send) that responds to
    ``GET /health`` with JSON containing status, uptime, tool count,
    model status, workspace_root, the Claude Code process this host serves,
    the session this process logs under and this process's tool budgets.

    The body only ever grows (plugin hooks parse it): ``model_error`` names
    the exception behind ``model_status == "error"``, and ``budgets`` carries
    ``tool_timeout_scale``, ``delegation_margin`` and
    ``effective_tool_timeouts`` so a delegator can detect a budget skew.
    ``claude_code_pid`` says whose host this is: ports are handed out
    lowest-free, so a session slot a killed host left behind can name a port
    a peer's host has since taken, and a delegator adopts a session slot's
    port only when this field names its own parent. ``session_id`` is the
    session this process logs under, null when none resolved: a delegator's
    record of a call names the host's Session folder by it. It never chooses
    a route. ``selection`` is the workspace selection this host holds,
    ``{"group", "layers"}`` with the layers empty for no workspace, absent
    until the host has restored its session's selection: a delegator sends a
    call only to a host whose layers in scope equal its own. ``engine``, the
    last key, is the engine code this host runs, as the launcher handed it
    (:meth:`~ivy_lsp.infra.engine_code.EngineCode.as_dict`); ``{"told":
    false}`` when it was handed none.

    A failing model-status read logs on change only (engine-landing 61 R4):
    the first failure, and any failure that differs in type or message, logs
    a WARNING with the traceback; a repeat logs DEBUG; the first success after
    a failure logs one INFO line.

    Args:
        ctx: The tool context whose model status and root are reported.
        start_time: ``time.monotonic()`` at sidecar start, for the uptime.
        mcp_app: The FastMCP app being served; its registry is counted at
            request time. ``None`` reports ``tools_registered`` as null.
        owner_pid: The Claude Code process this host serves; ``None``, which
            is reported as null, when it serves none.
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
        health: dict[str, Any] = {
            "status": "ok",
            "uptime_seconds": round(_time.monotonic() - start_time, 1),
            "tools_registered": tools_registered,
            "model_status": model_status,
            "model_error": model_error,
            "workspace_root": getattr(ctx, "root", ""),
            "claude_code_pid": owner_pid,
            "session_id": pinned_session_id(),
        }
        selection = _host_selection(ctx)
        if selection is not None:
            health["selection"] = selection
        health["budgets"] = {
            "tool_timeout_scale": cfg.tool_timeout_scale,
            "delegation_margin": cfg.delegation_margin,
            "effective_tool_timeouts": cfg.effective_tool_timeouts(),
        }
        health["engine"] = running_engine().as_dict()
        body = _json.dumps(health).encode()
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
    *,
    ready_timeout_s: float = _READY_TIMEOUT_S,
) -> tuple[threading.Thread, int, str, str | None]:
    """Start the MCP HTTP sidecar in a daemon thread.

    Args:
        lsp_server: The IvyLanguageServer instance to bridge.
        port: Desired port (0 = use default 19847). Auto-increments
            on conflict up to +10.
        ready_timeout_s: How long to wait for the sidecar to serve before
            giving up on it.

    Returns:
        (thread, actual_port, port_file_path, session_slot_path) — the daemon
        thread, the bound port, the workspace slot written for it, and the
        session slot, which is ``None`` when this host's parent is not a
        confirmed Claude Code process. The caller owns the removal of both
        files: ``_remove_port_file(<path>, actual_port)``.

    Raises:
        RuntimeError: If no port is available or dependencies are missing.
        SidecarNotServingError: If the sidecar ended before serving, or did
            not serve within *ready_timeout_s*. No slot is written then.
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

        # Fallback: the indexer has no root yet, so the launcher's export is used.
        from_env = not ctx.root
        given = ctx.root or os.environ.get("IVY_WORKSPACE_ROOT", os.getcwd())
        # The root names both slots, and the delegator's monitor polls them under
        # the root workspace detection gives it, which is the real path. A root
        # spelled through a symlink or with a trailing slash would name slots no
        # delegator polls, so it is resolved here as detection resolves it.
        ctx.root = os.path.realpath(os.path.abspath(given))
        if from_env:
            resolved_from = "" if ctx.root == given else f" (resolved from {given})"
            logger.info(
                "Sidecar using workspace root from env: %s%s", ctx.root, resolved_from
            )

        if port <= 0:
            port = _DEFAULT_MCP_PORT

        # Where the server class import would fail: an installed mcp the
        # engine cannot use says so; a missing one fails as it always has.
        require_mcp_sdk()
        mcp_app = create_mcp_app(ctx)

        # Decided before the thread starts: /health reports it from its first
        # answer, so no delegator can see the port without its owner.
        owner_pid = _confirmed_claude_parent()

        # Held from here until uvicorn serves on it: no peer can take the
        # port between the choice and the bind.
        sock = _bind_available_port(port)
        actual_port = sock.getsockname()[1]

        # Slots are written only once uvicorn serves on the port.
        start = _SidecarStart()

        def _run_sidecar():
            """Entry point for the daemon thread — runs its own event loop."""
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(
                    _serve_mcp_http(
                        mcp_app,
                        sock,
                        ctx.root,
                        ctx=ctx,
                        start=start,
                        owner_pid=owner_pid,
                    )
                )
            except Exception:
                logger.error("MCP HTTP sidecar crashed", exc_info=True)
            finally:
                # Closed before the start hears: a start that gives up finds
                # its port already free.
                sock.close()
                start.ended()
                loop.close()

        thread = threading.Thread(
            target=_run_sidecar,
            name="mcp-http-sidecar",
            daemon=True,
        )
        thread.start()

        settled = start.settled.wait(timeout=ready_timeout_s)
        if start.give_up():
            raise SidecarNotServingError(
                "the sidecar thread ended before serving"
                if settled
                else f"not serving within {ready_timeout_s:g} s"
            )
        workspace_slot = _write_port_file(ctx.root, actual_port)
        session_slot = (
            _write_session_slot(ctx.root, actual_port, owner_pid)
            if owner_pid is not None
            else None
        )
        # In a thread of its own: a check can wait on ps, and nothing about
        # this server's start depends on a dead session's leftover.
        threading.Thread(
            target=_reap_session_slots,
            args=(ctx.root, session_slot),
            name="mcp-session-slot-reaper",
            daemon=True,
        ).start()

    logger.info(
        "MCP HTTP sidecar started on 127.0.0.1:%d (thread=%s, port_file=%s)",
        actual_port,
        thread.name,
        workspace_slot,
    )
    log_phase(
        logger,
        category=LogCategory.MILESTONE,
        phase="mcp-sidecar",
        message="MCP sidecar thread started",
        data={"port": actual_port, "workspace_root": ctx.root},
        level=logging.INFO,
    )
    return thread, actual_port, workspace_slot, session_slot


async def _serve_mcp_http(
    mcp_app: Any,
    sock: socket.socket,
    workspace_root: str,
    ctx: Any = None,
    start: _SidecarStart | None = None,
    owner_pid: int | None = None,
) -> None:
    """Run the FastMCP app via uvicorn's Streamable HTTP transport.

    Args:
        mcp_app: The FastMCP app to serve.
        sock: The socket bound on 127.0.0.1 that uvicorn serves on.
        workspace_root: The workspace root, for the ready milestone.
        ctx: The tool context ``/health`` reports from.
        start: Told once uvicorn serves; a start that gave up makes it exit.
        owner_pid: The Claude Code process this host serves, which ``/health``
            reports; ``None`` when it serves none.
    """
    try:
        import uvicorn
    except ImportError:
        logger.error(
            "uvicorn not installed — MCP HTTP sidecar disabled. "
            "Install with: pip install ivy-lsp[mcp]"
        )
        return

    # FastMCP exposes an ASGI app via streamable_http_app()
    asgi_app = mcp_app.streamable_http_app()

    # Wrap the ASGI app with a health-check middleware
    sidecar_start_time = _time.monotonic()
    _health_handler = _health_middleware_factory(
        ctx, start_time=sidecar_start_time, mcp_app=mcp_app, owner_pid=owner_pid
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
    port = sock.getsockname()[1]
    config = uvicorn.Config(
        app=_health_middleware,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)

    async def _signal_ready() -> None:
        """Poll uvicorn until it serves, then tell the start, or exit."""
        while not server.started:
            await asyncio.sleep(0.05)
        if start is not None and not start.serving():
            server.should_exit = True
            return
        logger.info("[MCP-HTTP-READY] Serving on http://127.0.0.1:%d/mcp", port)
        log_phase(
            logger,
            category=LogCategory.MILESTONE,
            phase="mcp-sidecar",
            message="MCP HTTP ready",
            data={"port": port, "workspace_root": workspace_root},
            level=logging.INFO,
        )

    asyncio.create_task(_signal_ready())

    await server.serve(sockets=[sock])
