"""MCP server startup and app creation."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
import weakref
from typing import Any

from ivy_lsp.core.environment import record_ivy_install
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import LogCategory, log_phase, timed_phase
from ivy_lsp.infra.observability.core import use_context_copying_default_executor
from ivy_lsp.mcp.sdk_requirement import require_mcp_sdk
from ivy_lsp.mcp.server import McpServerState, _sidecar_monitor, create_mcp_app

logger = logging.getLogger(__name__)


def _restore_workspace_at_boot(ctx: Any, root: str) -> None:
    """Restore this session's workspace selection before prewarm.

    The session's own selection file, else the starting workspace, so the
    model build sees the filtered resolver scope. Without this, prewarm
    iterates the full global scope (e.g. 643 .ivy files) and times out.
    The step is a start-up phase whose end row names the selection taken
    (ivy-lsp-performance 04, R4's G16).
    """
    from ivy_lsp.core.workspace.active_workspace import (
        restore_session_selection,
        selection_at_start,
        selection_summary,
    )
    from ivy_lsp.infra.observability.session import pinned_session_id

    session_id = pinned_session_id()
    with timed_phase(
        logger,
        category=LogCategory.MILESTONE,
        phase="mcp",
        name="restore_workspace",
        channel="mcp",
    ) as phase:
        phase.fields["active_workspace"] = selection_summary(None)
        try:
            ws = restore_session_selection(root, ctx.workspace_groups, session_id)
        except Exception:
            logger.warning(
                "Failed to restore the workspace selection at boot", exc_info=True
            )
            return
        ctx.active_workspace = ws
        phase.fields["active_workspace"] = selection_summary(ws)
        if (
            ws.is_set()
            and ctx.include_resolver is not None
            and hasattr(ctx.include_resolver, "set_active_workspace")
        ):
            ctx.include_resolver.set_active_workspace(ws.active_layers)
        logger.info("[MCP-WORKSPACE] %s", selection_at_start(ws, session_id))


async def _serve_stdio(app: Any) -> None:
    """Serve *app* over stdio, dropping replies for cancelled request ids.

    This is ``FastMCP.run_stdio_async`` (mcp 1.26.0,
    ``mcp/server/fastmcp/server.py:753-760``, pinned by
    ``tests/test_cancelled_reply_filter.py``) with a ``CancelledReplyFilter``
    between ``stdio_server()``'s streams and the SDK's ``Server.run``. Claude
    Code drops the connection on a reply for an id it cancelled (map #9 ticket
    26 ruling 8). The SDK imports stay here so this module imports without
    the ``mcp`` extra.

    Args:
        app: The FastMCP app from ``create_mcp_app``; its private
            ``_mcp_server`` is the low-level server ``run_stdio_async`` runs.
    """
    from mcp.server.stdio import stdio_server  # type: ignore[import-not-found]

    from ivy_lsp.mcp.cancelled_reply_filter import CancelledReplyFilter

    # The standalone MCP process's loop: its ``run_in_executor(None, …)`` jobs
    # run in their tool call's context (ivy-lsp-performance 04, R13).
    use_context_copying_default_executor(asyncio.get_running_loop())
    server = app._mcp_server
    async with stdio_server() as (read_stream, write_stream):
        server_read, server_write = CancelledReplyFilter().wrap(
            read_stream, write_stream
        )
        await server.run(
            server_read, server_write, server.create_initialization_options()
        )


def start_mcp(
    workspace_root: str | None = None,
    semantic_model: Any = None,
    requirement_graph: Any = None,
    staging_dir: str | None = None,
    _return_app: bool = False,
    ws_config: Any = None,
) -> Any:
    """Start the MCP server exposing Ivy tools.

    Args:
        workspace_root: Root directory for the workspace.
        semantic_model: Optional SemanticModel for shared-process mode.
        requirement_graph: Optional RequirementGraph (or ScopedRequirementModel)
            for visualization tools. When provided, enables
            ivy_visualize (view="summary"|"requirements") and
            ivy_coverage (mode="gaps") MCP tools.
        staging_dir: Optional staging directory for include resolution.
            When set, ivy_verify/ivy_compile/ivy_model_info resolve paths
            through this directory (flat symlinks for CWD-relative includes).
        _return_app: Internal flag for testing. When True, returns the FastMCP
            instance without starting the server.
        ws_config: Optional workspace configuration object.  Used locally for
            include/exclude path extraction and resolver setup; not stored.
    """
    with timed_phase(
        logger,
        category=LogCategory.MILESTONE,
        phase="mcp",
        name="start_mcp",
        channel="mcp",
        payload={"workspace_root": workspace_root},
    ):
        try:
            require_mcp_sdk()
        except ImportError as exc:
            # Only an absent package gets this text. An installed mcp the engine
            # cannot use, and any other failure, say what they are.
            if exc.name != "mcp":
                raise
            raise ImportError(
                "MCP mode requires the 'mcp' package. "
                "Install with: pip install ivy-lsp[mcp]"
            )

        root = workspace_root or os.getcwd()
        log_phase(
            logger,
            category=LogCategory.MILESTONE,
            phase="mcp",
            message="MCP startup initialized",
            data={"root": root, "return_app": _return_app},
            level=logging.INFO,
        )

    # --- Workspace scoping: respect include/exclude paths from detection ---
    if ws_config is not None:
        _include_paths = ws_config.include_paths
        _extra_exclude_dirs = frozenset(ws_config.exclude_paths)
    else:
        _cfg = get_config()
        _include_paths = _cfg.include_paths
        _extra_exclude_dirs = frozenset(_cfg.exclude_paths)

    if _include_paths:
        logger.info("Workspace include paths: %s", _include_paths)
    if _extra_exclude_dirs:
        logger.info("Workspace extra exclude dirs: %s", _extra_exclude_dirs)

    # --- Include resolver for cross-directory includes ---
    _resolver = None
    try:
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver

        # Use passed-in ws_config; only re-detect if not provided
        if ws_config is None:
            from ivy_lsp.core.workspace.detection import detect_ivy_workspace

            ws_config = detect_ivy_workspace(start_dir=root)
            logger.info(
                "MCP fallback workspace detection: root=%s, detected_by=%s",
                ws_config.workspace_root,
                ws_config.detected_by,
            )

        _stdlib_path = None
        if ws_config.standard_library:
            _stdlib_path = os.path.join(root, ws_config.standard_library)

        _resolver = IncludeResolver(
            root,
            ivy_include_path=_stdlib_path,
            exclude_paths=list(_extra_exclude_dirs),
            include_paths=_include_paths or [],
            workspace_layers=ws_config.workspace_layers,
        )
        _staging = _resolver.create_staging_directory()
        logger.info("MCP staging directory: %s", _staging)
        if ws_config.workspace_layers:
            _resolver.build_layered_staging()
            logger.info(
                "Built layered staging for %d layers",
                len(ws_config.workspace_layers),
            )
        # Use resolver's staging dir if none was explicitly passed
        if _resolver._staging_dir and not staging_dir:
            staging_dir = _resolver._staging_dir
    except Exception:
        logger.warning(
            "IncludeResolver init failed; tier-1 parsing will be limited",
            exc_info=True,
        )

    # --- This process's compiler manager (ivy_assumptions compiles through it) ---
    # The Language Server's keys; each compile runs in a subprocess, in the
    # file's own layer directory from the resolver's staging lookup.
    _compiler_manager = None
    try:
        from ivy_lsp.core.compilation.compiler_manager import CompilerManager

        _compile_cfg = get_config()
        _compiler_manager = CompilerManager(
            staging_dir,
            timeout=_compile_cfg.compile_timeout,
            # The cache key covers the file's include closure, so a call is
            # served from cache only while every file the compile read is
            # unchanged.
            cache_ttl=_compile_cfg.compile_cache_ttl,
            max_concurrent=_compile_cfg.compile_workers,
            resolver=_resolver,
            queue_timeout=_compile_cfg.compile_queue_timeout,
        )
    except Exception:
        logger.warning(
            "CompilerManager init failed; ivy_assumptions cannot compile",
            exc_info=True,
        )

    # --- Which Ivy this process imported (never raises; warns on mismatch) ---
    # The detected root when there is one; ws_config is still None here when
    # detection itself raised above. That root may be the panther_ivy
    # directory (the PANTHER heuristic) or a PANTHER checkout (an explicit
    # --workspace is kept as given); the canonical-root check accepts both.
    record_ivy_install(
        "mcp", workspace_root=getattr(ws_config, "workspace_root", None) or root
    )

    # --- Build McpServerState with all mutable state ---

    state = McpServerState(
        root=root,
        staging_dir=staging_dir,
        semantic_model=semantic_model,
        requirement_graph=requirement_graph,
        resolver=_resolver,
        include_paths=_include_paths,
        exclude_dirs=_extra_exclude_dirs,
        compiler_manager=_compiler_manager,
    )

    ctx = state.build_tool_context()

    # Populate workspace_groups from ws_config (if available)
    if ws_config is not None and hasattr(ws_config, "workspace_groups"):
        ctx.workspace_groups = ws_config.workspace_groups or {}

    # Fallback: auto-discover workspace groups from protocol-testing/ subdirs
    if not ctx.workspace_groups:
        pt_dir = os.path.join(root, "protocol-testing")
        if os.path.isdir(pt_dir):
            for entry in sorted(os.listdir(pt_dir)):
                entry_path = os.path.join(pt_dir, entry)
                if not os.path.isdir(entry_path) or entry.startswith("."):
                    continue
                layers = [
                    d
                    for d in sorted(os.listdir(entry_path))
                    if os.path.isdir(os.path.join(entry_path, d))
                    and not d.startswith(".")
                ]
                if layers:
                    ctx.workspace_groups[entry] = layers
            if ctx.workspace_groups:
                logger.info(
                    "Auto-discovered workspace groups: %s",
                    sorted(ctx.workspace_groups),
                )

    # WorkspaceContext loading is deferred to the prewarm background thread
    # to avoid blocking the MCP stdio handshake (which has a 30s timeout).
    # While it runs, the builds and the readers consult the state's load record
    # (stored_index_load): an `is not None` check alone reads a load in progress
    # as "no index".

    mcp = create_mcp_app(ctx)

    # Log MCP-READY immediately after tool registration — tools are callable now.
    # This is polled by wait-for-indexing.sh; logging it before prewarm avoids
    # a 5-15s delay in readiness detection.
    logger.info("Starting ivy-lsp MCP server (workspace: %s)", root)
    logger.info("[MCP-READY] Server initialized, tools registered")

    # --- Start or return ---

    if _return_app:
        # Synchronous load for test/sidecar callers (no stdio timeout concern)
        state.stored_index_load.mark_loading()
        try:
            from ivy_lsp.core.workspace.context import WorkspaceContext

            ws_ctx = WorkspaceContext.load(root)
            ctx.workspace_context = ws_ctx
            state.workspace_context = ws_ctx
            ctx.workspace_context_error = None
            state.stored_index_load.mark_loaded()
        except Exception as exc:
            logger.warning("WorkspaceContext loading failed in MCP", exc_info=True)
            ctx.workspace_context_error = f"{type(exc).__name__}: {exc}"
            state.stored_index_load.mark_failed(ctx.workspace_context_error)
        _restore_workspace_at_boot(ctx, root)
        if state.compiler_manager is not None:
            # Nothing serves the returned app, so no finally shuts its manager
            # down: the app's collection (or the interpreter's exit) does, and
            # removes the manager's scratch directory.
            weakref.finalize(mcp, state.compiler_manager.shutdown)
        return mcp

    # --- Background workspace load + pre-warming (non-blocking) ---
    # Workspace context and model/graph pre-warming run in a daemon thread
    # so the MCP stdio transport starts immediately (avoids 30s timeout).
    _restore_workspace_at_boot(ctx, root)
    state.prewarm(tool_context=ctx)

    # Start sidecar upgrade monitor in a daemon thread
    # (the stdio server's anyio.run() blocks the main event loop, so we use a
    # separate thread)
    if not get_config().mcp_disable_upgrade:

        def _start_monitor_in_thread():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(_sidecar_monitor(root))
            finally:
                loop.close()

        monitor_thread = threading.Thread(
            target=_start_monitor_in_thread,
            name="sidecar-monitor",
            daemon=True,
        )
        monitor_thread.start()
        logger.info("[SIDECAR-MONITOR] Started background upgrade monitor")

    import anyio

    try:
        anyio.run(_serve_stdio, mcp)
    except BaseExceptionGroup as eg:
        # Filter: only exit cleanly if ALL sub-exceptions are cancel-scope related.
        # Mixed groups (cancel-scope + real error) must re-raise to avoid masking.
        cancel_scope_errors = [
            e
            for e in eg.exceptions
            if isinstance(e, (RuntimeError, BaseExceptionGroup))
            and "cancel scope" in str(e).lower()
        ]
        non_cancel_errors = [e for e in eg.exceptions if e not in cancel_scope_errors]
        if cancel_scope_errors and not non_cancel_errors:
            logger.warning(
                "[MCP] Cancel scope crash caught at transport level, exiting cleanly: %s",
                eg,
            )
            sys.exit(0)  # Clean exit -> Claude Code auto-restarts
        raise
    except RuntimeError as exc:
        if "cancel scope" in str(exc).lower():
            logger.warning("[MCP] Cancel scope RuntimeError, exiting cleanly: %s", exc)
            sys.exit(0)
        raise
    finally:
        state._tool_executor.shutdown(wait=False, cancel_futures=True)
        logger.debug("[MCP] Tool executor shut down")
        if state.compiler_manager is not None:
            state.compiler_manager.shutdown()
            logger.debug("[MCP] Compiler manager shut down")
