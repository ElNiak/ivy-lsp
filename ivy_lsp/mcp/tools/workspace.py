"""Workspace management tool: ivy_workspace.

Allows switching the active protocol workspace at runtime, which controls
scoped symbol resolution, diagnostic filtering, and coverage tools.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

from ivy_lsp.mcp.tools import error_response, safe_tool
from ivy_lsp.mcp.tools._helpers import files_honouring_exclude_paths

logger = logging.getLogger(__name__)


def protocols_summary(ctx: Any) -> dict[str, dict[str, Any]] | None:
    """Summarise every protocol directory for ``ivy_workspace`` and ``ivy_status``.

    One entry per non-hidden directory under ``protocol-testing/``: ``files``
    counts the ``find_ivy_files`` results under it with ``exclude_paths``
    honoured (0 when the context has no ``find_ivy_files``), and ``status`` is a live
    ``IndexBuilder.check_status`` -- ``fresh``, ``stale_minor``,
    ``stale_major`` or ``empty``. A source-less directory is listed, never
    hidden.

    Args:
        ctx: A tool context with ``root`` and, optionally, ``find_ivy_files``.

    Returns:
        ``{name: {"files": int, "status": str}}``, or None when discovery
        failed (a WARNING names the cause). A directory whose status cannot
        be read is left out, with a WARNING.
    """
    from ivy_lsp.core.workspace.context import protocol_directories
    from ivy_lsp.lsp.index_builder import IndexBuilder

    root = ctx.root
    finder = getattr(ctx, "find_ivy_files", None)
    discovered: list[str] = []
    try:
        if callable(finder):
            discovered = [
                os.path.normpath(os.path.join(root, p))
                for p in files_honouring_exclude_paths(ctx)
            ]
        directories = protocol_directories(root)
    except Exception:
        logger.warning("protocols summary failed for %s", root, exc_info=True)
        return None

    builder = IndexBuilder(root, None)
    summary: dict[str, dict[str, Any]] = {}
    for protocol_dir in directories:
        name = os.path.basename(protocol_dir)
        prefix = os.path.normpath(protocol_dir) + os.sep
        try:
            status = builder.check_status(protocol_dir)["status"]
        except Exception:
            logger.warning(
                "protocol status failed for %s in %s", name, root, exc_info=True
            )
            continue
        summary[name] = {
            "files": sum(1 for path in discovered if path.startswith(prefix)),
            "status": status,
        }
    return summary


def register_workspace_tools(mcp: Any, ctx: Any) -> None:
    """Register workspace management MCP tools."""

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_workspace(
        action: Literal["set", "get", "list", "clear"],
        group: str | None = None,
        relative_path: str | None = None,
        roles: str | None = None,
    ) -> dict:
        """Controls which protocol layers are in scope for verification, diagnostics, and coverage tools.

        Responses are trimmed to novel information only (echoed input params
        are omitted). Success paths return ``{"success": True, ...}``; failures
        go through ``error_response()``.

        Modes (return shapes):
        - set: {success, active_layers, files_in_scope, roles?}
        - get: {success, active_group, active_layers, active_tests, granularity, set_by, roles?}
        - list: {success, active_group, available_groups, protocols: {dir: {files, status}}}
        - clear: {success}

        Set workspace before running ivy_coverage or ivy_diagnostics to scope results to a specific test.

        Args:
            action: One of "set", "get", "list", or "clear".
            group: For action="set": workspace group name (e.g. "quic").
                Mutually exclusive with relative_path.
            relative_path: For action="set": a specific .ivy test file to scope
                to. Mutually exclusive with group. These were once one
                ``target`` parameter whose meaning was decided by sniffing for
                a ".ivy" suffix, which made a group named with that suffix
                unreachable and gave a misspelled group name a confusing error.
            roles: For action="set": comma-separated role filter
                (e.g. "client,server"). The filter is recorded but not yet
                applied: the workspace does not narrow by role, and the
                reply's ``roles`` line says so. Rejected alongside
                relative_path, which is already a single-file scope.
        """
        if action == "set":
            return await _handle_set(ctx, group, relative_path, roles)
        elif action == "get":
            return _handle_get(ctx)
        elif action == "list":
            return _handle_list(ctx)
        elif action == "clear":
            return _handle_clear(ctx)
        else:
            return error_response(
                f"Unknown action '{action}'. " "Valid actions: set, get, list, clear."
            )


def _roles_note(roles: list[str]) -> str:
    """Say honestly that the role filter is stored but does not narrow scope."""
    return (
        f"recorded, not applied ({', '.join(roles)}): "
        "the active workspace does not narrow by role until task 31"
    )


async def _handle_set(
    ctx: Any, group: str | None, relative_path: str | None, roles: str | None
) -> dict:
    """Handle action='set' for ivy_workspace.

    The two scopes are named rather than sniffed apart. A single ``target``
    parameter used to carry both and route on a ".ivy" suffix, so the caller
    could not say which one they meant: a group name was silently reinterpreted
    as a file path if it happened to end in ".ivy", and a mistyped file path
    that lost its suffix came back as "unknown workspace group".
    """
    from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace

    role_list: list[str] = []

    if group and relative_path:
        return error_response(
            "action='set' takes either 'group' or 'relative_path', not both: "
            f"a group ({group!r}) is a set of layers and a relative_path "
            f"({relative_path!r}) is one test file, so there is no scope that "
            "satisfies both."
        )
    if not group and not relative_path:
        return error_response(
            "action='set' requires either a 'group' or a 'relative_path' " "parameter."
        )

    if relative_path:
        # `roles` narrows a workspace group to a role-pair scope; it has no
        # well-defined semantics when the scope is already a single test file
        # (from_test_file scopes to granularity="test" with active_tests=[
        # test_file]). Reject the combination loudly rather than silently
        # dropping `roles` and returning workspace-wide diagnostics — that
        # silent drop misled callers expecting role-pair scoping.
        if roles:
            return error_response(
                "ivy_workspace(action='set', relative_path=..., roles=...) "
                "is not supported: 'roles' narrows a workspace group, but a "
                f"specific test file ({relative_path!r}) is already a "
                "single-file scope. Either omit 'roles' to scope to the test "
                "file's owning group, or pass group=<group_name> with 'roles' "
                "to narrow the group."
            )

        file_to_layer = {}
        if ctx.include_resolver is not None and hasattr(
            ctx.include_resolver, "_file_to_layer"
        ):
            file_to_layer = ctx.include_resolver._file_to_layer

        ws = ActiveWorkspace.from_test_file(
            test_file=relative_path,
            file_to_layer=file_to_layer,
            workspace_groups=ctx.workspace_groups,
        )
    else:
        # Look up group in workspace_groups
        groups = ctx.workspace_groups
        if group not in groups:
            available = sorted(groups.keys()) if groups else []
            return error_response(
                f"Unknown workspace group '{group}'. "
                f"Available groups: {', '.join(available) if available else '(none)'}."
            )

        layers = set(groups[group])
        granularity = "protocol"
        active_tests: list[str] = []

        # If roles provided, narrow to role_pair granularity
        if roles:
            granularity = "role_pair"
            # Filter active_tests by role names (future: use role metadata)
            role_list = [r.strip() for r in roles.split(",") if r.strip()]
            # Role filtering of tests would use file naming conventions;
            # for now we store the role filter in active_tests as metadata
            active_tests = [f"role:{r}" for r in role_list]

        ws = ActiveWorkspace(
            active_group=group,
            active_layers=layers,
            active_tests=active_tests,
            granularity=granularity,
            set_by="explicit",
        )

    # Persist state
    state_path = os.path.join(ctx.root, ".ivy-workspace-state.json")
    ws.save(state_path)

    # In-process mutation: update resolver active-layer filter (instant,
    # no filesystem I/O — just sets a filter flag).
    if ctx.include_resolver is not None and hasattr(
        ctx.include_resolver, "set_active_workspace"
    ):
        ctx.include_resolver.set_active_workspace(ws.active_layers)

    # Invalidate basename cache so it rebuilds with new layer scope
    if hasattr(ctx, "_basename_cache_invalidate"):
        ctx._basename_cache_invalidate()

    # Store on context
    ctx.active_workspace = ws

    # Compute files_in_scope for the response
    files_in_scope = 0
    if ctx.include_resolver is not None and hasattr(
        ctx.include_resolver, "_file_to_layer"
    ):
        file_to_layer = ctx.include_resolver._file_to_layer
        files_in_scope = sum(
            1 for layer in file_to_layer.values() if layer in ws.active_layers
        )

    reply = {
        "success": True,
        "active_layers": sorted(ws.active_layers),
        "files_in_scope": files_in_scope,
    }
    if role_list:
        reply["roles"] = _roles_note(role_list)
    return reply


def _handle_get(ctx: Any) -> dict:
    """Handle action='get' for ivy_workspace."""
    ws = ctx.active_workspace
    if ws is None:
        from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace

        # Fall back to persisted state before returning cleared.
        state_path = os.path.join(ctx.root, ".ivy-workspace-state.json")
        if os.path.exists(state_path):
            try:
                ws = ActiveWorkspace.load(state_path)
            except Exception:
                logger.warning(
                    "Failed to load persisted workspace state", exc_info=True
                )
                ws = None
            if ws is not None and ws.is_set():
                ctx.active_workspace = ws  # Restore in-memory state
                if ctx.include_resolver is not None and hasattr(
                    ctx.include_resolver, "set_active_workspace"
                ):
                    ctx.include_resolver.set_active_workspace(ws.active_layers)
                if hasattr(ctx, "_basename_cache_invalidate"):
                    ctx._basename_cache_invalidate()
                logger.info(
                    "Restored workspace from persisted state: %s", ws.active_group
                )
        if ws is None or not ws.is_set():
            ws = ActiveWorkspace.cleared()

    reply = {
        "success": True,
        "active_group": ws.active_group,
        "active_layers": sorted(ws.active_layers),
        "active_tests": ws.active_tests,
        "granularity": ws.granularity,
        "set_by": ws.set_by,
    }
    stored_roles = [t[len("role:") :] for t in ws.active_tests if t.startswith("role:")]
    if stored_roles:
        reply["roles"] = _roles_note(stored_roles)
    return reply


def _handle_list(ctx: Any) -> dict:
    """Handle action='list' for ivy_workspace."""
    ws = ctx.active_workspace
    active_group = ws.active_group if ws is not None else None

    reply = {
        "success": True,
        "active_group": active_group,
        "available_groups": dict(ctx.workspace_groups),
    }
    protocols = protocols_summary(ctx)
    if protocols is not None:
        reply["protocols"] = protocols
    return reply


def _handle_clear(ctx: Any) -> dict:
    """Handle action='clear' for ivy_workspace."""
    from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace

    ws = ActiveWorkspace.cleared()

    # Persist cleared state
    state_path = os.path.join(ctx.root, ".ivy-workspace-state.json")
    ws.save(state_path)

    # In-process mutation: clear resolver filter
    if ctx.include_resolver is not None and hasattr(
        ctx.include_resolver, "set_active_workspace"
    ):
        ctx.include_resolver.set_active_workspace(set())

    # Store on context
    ctx.active_workspace = ws

    return {"success": True}
