"""Workspace management tool: ivy_workspace.

Sets the protocol or test a session works on. Replies name that scope, include-name
collisions are ranked by it, and it chooses the model ``ivy_rfc`` shows. Calls go to a
Language Server, which reads its scope alone, only while it started with the same one.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Annotated, Any, Literal, get_args

from pydantic import Field

from ivy_lsp.infra.observability import get_logger
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import (
    error_response,
    file_not_found,
    invalid_argument,
    safe_tool,
)
from ivy_lsp.mcp.tools._helpers import (
    _typed,
    files_honouring_exclude_paths,
    validated_path_or_error,
)

logger = get_logger(__name__)


def protocols_summary(ctx: Any) -> dict[str, dict[str, Any]] | None:
    """Summarise every protocol directory for ``ivy_workspace`` and ``ivy_status``.

    One entry per protocol directory under ``protocol-testing/``: ``files``
    counts the ``find_ivy_files`` results under it with ``exclude_paths``
    honoured (0 when the context has no ``find_ivy_files``), and ``status`` is a live
    ``IndexBuilder.check_status`` -- ``fresh``, ``stale_minor``,
    ``stale_major`` or ``empty``. A directory in which a build finds no source is
    listed, never hidden.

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


_TOOL = "ivy_workspace"

_WorkspaceAction = Literal["set", "get", "list", "clear"]


def register_workspace_tools(mcp: Any, ctx: Any) -> None:
    """Register workspace management MCP tools."""

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_workspace(
        action: Annotated[
            _WorkspaceAction,
            Field(
                description='"set" chooses the scope, "get" shows it, "list" shows '
                'what can be chosen, "clear" removes it. The other '
                'parameters belong to "set".'
            ),
        ],
        group: Annotated[
            str | None,
            Field(
                description='For action="set": a group\'s name, as action="list" '
                'gives it (e.g. "quic"). ivy_rfc then shows the model of '
                "its protocol folder, and none for a group over several "
                "folders. Mutually exclusive with relative_path; one of "
                "the two is needed."
            ),
        ] = None,
        relative_path: Annotated[
            str | None,
            Field(
                description='For action="set": one .ivy test file, relative to the '
                "workspace root or to its protocol-testing/. A file found "
                "in no layer clears the scope (success true, active_layers "
                "empty). The scope is every layer of the test's group; "
                "when no group holds it, its own layer. In both cases "
                "ivy_rfc shows the model of that test and the files it "
                "includes, but only while a Language Server with the same "
                "scope runs; for a group it needs none. Mutually exclusive "
                "with group."
            ),
        ] = None,
        roles: Annotated[
            str | None,
            Field(
                description='For action="set" with group: comma-separated role '
                'filter (e.g. "client,server"). The filter is recorded '
                "but not yet applied: the workspace does not narrow by "
                "role, and the reply's roles line says so. Refused with "
                "relative_path."
            ),
        ] = None,
    ) -> dict:
        """Sets or shows the protocol or test this session works on.

        It can also list the groups to choose from and clear the scope.

        Use it when the work is on one protocol of several, or to see which groups and \
protocols the workspace has.

        Actions:
        - set: scope to one group of layers, or to the group that holds one test. \
Choose it before work on one protocol.
        - get: the scope in force and who set it. Choose it when a reply names a scope \
you did not choose.
        - list: the groups, and each protocol's file count and stored-index status. \
Choose it to find a group's name.
        - clear: scope to every layer again. Choose it when the work leaves the \
protocol.

        Replies (a refusal names the argument at fault, or what the workspace lacks):
        - set: {success, active_layers, files_in_scope, roles?, note?}
        - get: {success, active_group, active_layers, active_tests, granularity, \
set_by, source?, note?, roles?}
        - list: {success, active_group, available_groups, protocols: {dir: {files, \
status}}}
        - clear: {success, note?}

        What a scope changes: replies name its group, ivy_diagnostics mode=collisions \
ranks by it, ivy_rfc shows its model beside a section, and ivy_workflow_state \
without protocol shows the workflow of the group's protocol folder. A Language Server \
keeps the scope it started with. While that is the same, calls that read the model go \
to it, and cover the scope's files and those its tests include; otherwise this server \
answers, over the whole workspace.

        The selection is this session's own: other sessions never change it, and a \
resumed session keeps it, a clear included. A session that has chosen none has the \
starting workspace (set_by "starting_workspace"; source names where it is set).

        To narrow one answer to a protocol or a test, set nothing: pass protocol or \
relative_path to ivy_coverage or ivy_visualize. For the workflow in progress, use \
ivy_workflow_state.
        """
        server = getattr(ctx, "_lsp_server_ref", None)
        if server is not None and action in ("set", "clear"):
            return _choice_refused(action)
        if action == "set":
            return await _handle_set(ctx, group, relative_path, roles)
        elif action == "get":
            return _handle_get(ctx)
        elif action == "list":
            return _handle_list(ctx)
        elif action == "clear":
            return _handle_clear(ctx)
        else:
            return invalid_argument(
                _TOOL,
                f"Unknown action '{action}'. "
                f"Valid actions: {', '.join(get_args(_WorkspaceAction))}.",
            )


def _choice_refused(action: str) -> dict:
    """Refuse a choice of workspace on the port of a Language Server.

    The server has one include resolver for its editor and every client of the port,
    and one session's choice would narrow it for them all.
    """
    return invalid_argument(
        _TOOL,
        f"action='{action}' is not taken here: this port belongs to a Language "
        "Server, which serves each of its clients from the workspace that it started "
        "with. Nothing was changed. Choose a workspace with ivy_workspace of your "
        "session's own MCP server; action='get' and 'list' name the one held here.",
    )


def _selection_held_by(server: Any) -> Any:
    """Read the selection a Language Server holds, as its ``/health`` states it.

    Returns:
        Its ``ActiveWorkspace``; None before the server has restored one.
    """
    context = getattr(server, "workspace_context", None)
    if not getattr(context, "selection_restored", False):
        return None
    return context.active_workspace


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
        return invalid_argument(
            _TOOL,
            "action='set' takes either 'group' or 'relative_path', not both: "
            f"a group ({group!r}) is a set of layers and a relative_path "
            f"({relative_path!r}) is one test file, so there is no scope that "
            "satisfies both.",
        )
    if not group and not relative_path:
        return invalid_argument(
            _TOOL,
            "action='set' requires either a 'group' or a 'relative_path' parameter.",
        )

    if relative_path:
        # `roles` narrows a workspace group to a role-pair scope; it has no
        # well-defined semantics when the scope is already a single test file
        # (from_test_file scopes to granularity="test" with active_tests=[
        # test_file]). Reject the combination loudly rather than silently
        # dropping `roles` and returning workspace-wide diagnostics — that
        # silent drop misled callers expecting role-pair scoping.
        if roles:
            return invalid_argument(
                _TOOL,
                "ivy_workspace(action='set', relative_path=..., roles=...) "
                "is not supported: 'roles' narrows a workspace group, but a "
                f"specific test file ({relative_path!r}) is already a "
                "single-file scope. Either omit 'roles' to scope to the test "
                "file's owning group, or pass group=<group_name> with 'roles' "
                "to narrow the group.",
            )
        abs_path, refusal = validated_path_or_error(ctx, relative_path, _TOOL)
        if refusal is not None:
            return refusal
        assert abs_path is not None
        if not os.path.isfile(abs_path):
            return file_not_found(_TOOL, f"File not found: {relative_path}")

        file_to_layer = {}
        if ctx.include_resolver is not None and hasattr(
            ctx.include_resolver, "file_to_layer"
        ):
            file_to_layer = ctx.include_resolver.file_to_layer

        # The layer map holds absolute paths; the selection keeps the caller's
        # name, which every tool reads from the workspace root.
        ws = ActiveWorkspace.from_test_file(
            test_file=abs_path,
            file_to_layer=file_to_layer,
            workspace_groups=ctx.workspace_groups,
        )
        if ws.active_tests:
            ws = replace(ws, active_tests=[relative_path])
    else:
        # Look up group in workspace_groups
        groups = ctx.workspace_groups
        if not groups:
            # No other name would do, so the argument is not at fault.
            return _typed(
                error_response(
                    f"Unknown workspace group '{group}': this workspace has no "
                    "groups. They are declared under workspace_groups in "
                    ".ivyworkspace; without them, each protocol's folder under "
                    "protocol-testing/ is the group of the layers that lie in it. The "
                    "server reads .ivyworkspace when it starts."
                ),
                _TOOL,
                _outcome.ERROR,
                "environment_missing",
            )
        if group not in groups:
            return invalid_argument(
                _TOOL,
                f"Unknown workspace group '{group}'. "
                f"Available groups: {', '.join(sorted(groups))}.",
            )

        layers = set(groups[group])
        granularity = "protocol"
        active_tests: list[str] = []

        # If roles provided, narrow to role_pair granularity
        if roles:
            granularity = "role_pair"
            # Filter active_tests by role names (future: use role metadata)
            role_list = [r.strip() for r in roles.split(",") if r.strip()]
            if not role_list:
                return invalid_argument(
                    _TOOL,
                    f"Invalid 'roles' {roles!r}: it takes comma-separated role "
                    "names, such as 'client,server'.",
                )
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

    kept = _keep_for_session(ctx, ws)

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
        ctx.include_resolver, "file_to_layer"
    ):
        file_to_layer = ctx.include_resolver.file_to_layer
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
    if not kept:
        reply["note"] = _MEMORY_ONLY
    return reply


_MEMORY_ONLY = "No session resolved, so this choice is kept in memory only."


def _keep_for_session(ctx: Any, ws: Any) -> bool:
    """Save *ws* as this session's own choice, in its Session folder.

    Args:
        ctx: The tool context; ``ctx.root`` is the workspace root.
        ws: The selection just made, a cleared one included.

    Returns:
        ``True`` when it was saved; ``False`` when no session resolved, so
        the choice lives in this process's memory alone.

    Raises:
        OSError: If the file cannot be written.
    """
    from ivy_lsp.core.workspace.active_workspace import selection_file_path
    from ivy_lsp.infra.observability.session import pinned_session_id
    from ivy_lsp.infra.utils.private_files import close_to_owner, make_private_folder

    session_id = pinned_session_id()
    if not session_id:
        return False
    path = selection_file_path(session_id, ctx.root)
    make_private_folder(path.parent)
    ws.save(str(path))
    close_to_owner(path)
    return True


def _handle_get(ctx: Any) -> dict:
    """Handle action='get' for ivy_workspace."""
    from ivy_lsp.core.workspace.active_workspace import (
        STARTING_WORKSPACE,
        restore_session_selection,
    )

    server = getattr(ctx, "_lsp_server_ref", None)
    ws = ctx.active_workspace if server is None else _selection_held_by(server)
    if ws is None and server is not None:
        return {
            "success": True,
            "active_group": None,
            "active_layers": [],
            "active_tests": [],
            "granularity": "none",
            "set_by": None,
            "note": "This Language Server has not taken a workspace yet.",
        }
    if ws is None:
        # The start restores a selection into the context; a context built
        # without that start restores it here, by the same rule.
        from ivy_lsp.infra.observability.session import pinned_session_id

        ws = restore_session_selection(
            ctx.root, ctx.workspace_groups, pinned_session_id()
        )
        ctx.active_workspace = ws
        if ws.is_set():
            if ctx.include_resolver is not None and hasattr(
                ctx.include_resolver, "set_active_workspace"
            ):
                ctx.include_resolver.set_active_workspace(ws.active_layers)
            if hasattr(ctx, "_basename_cache_invalidate"):
                ctx._basename_cache_invalidate()

    reply = {
        "success": True,
        "active_group": ws.active_group,
        "active_layers": sorted(ws.active_layers),
        "active_tests": ws.active_tests,
        "granularity": ws.granularity,
        "set_by": ws.set_by,
    }
    if ws.set_by == STARTING_WORKSPACE:
        reply["source"] = ws.source
        if ws.note:
            reply["note"] = ws.note
    stored_roles = [t[len("role:") :] for t in ws.active_tests if t.startswith("role:")]
    if stored_roles:
        reply["roles"] = _roles_note(stored_roles)
    return reply


def _handle_list(ctx: Any) -> dict:
    """Handle action='list' for ivy_workspace."""
    server = getattr(ctx, "_lsp_server_ref", None)
    ws = ctx.active_workspace if server is None else _selection_held_by(server)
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

    # A clear is this session's choice of no workspace, kept as such: a
    # resumed session stays cleared rather than taking the starting workspace.
    ws = ActiveWorkspace.cleared()
    kept = _keep_for_session(ctx, ws)

    # In-process mutation: clear resolver filter
    if ctx.include_resolver is not None and hasattr(
        ctx.include_resolver, "set_active_workspace"
    ):
        ctx.include_resolver.set_active_workspace(set())

    # Store on context
    ctx.active_workspace = ws

    return {"success": True} if kept else {"success": True, "note": _MEMORY_ONLY}
