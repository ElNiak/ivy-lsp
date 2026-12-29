"""Visualization tools: ivy_visualize."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Annotated, Any, Literal, get_args

from pydantic import Field

from ivy_lsp.core.semantic.rfc_annotations import ManifestLoadResult, find_manifests
from ivy_lsp.infra.observability import ToolTraceContext, get_logger
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import (
    inject_dispatch_key,
    invalid_argument,
    safe_tool,
    whole_result,
)
from ivy_lsp.mcp.tools._helpers import (
    build_viz_params,
    excluded_folders,
    existing_protocol_dir_or_error,
    folder_not_searched,
    found_manifests,
    least_or_error,
    name_files_from_root,
    read_req_graph,
    req_graph_unavailable,
    show_entry_line_one_based,
    unread_folder_notes,
)

logger = get_logger(__name__)


def _show_where_requirements_are(result: dict, root: str) -> dict:
    """Show each action's place, and that of its monitors and state variables.

    A line counts from 1 and a file is named from *root*.
    """
    # When the size backstop cut the actions, the list remembered uncut holds the
    # kept ones too, the same dicts, so that list alone is rewritten.
    uncut = result.get(whole_result.UNCUT_KEY) or {}
    placed: list[dict] = []
    for action in uncut.get("actions", result.get("actions", [])):
        placed.append(action)
        for monitors in (action.get("monitors") or {}).values():
            placed.extend(monitors)
        placed.extend(action.get("stateVarsRead", []))
        placed.extend(action.get("stateVarsWritten", []))
    for entry in placed:
        show_entry_line_one_based(entry)
    name_files_from_root(placed, root)
    return result


def _show_where_nodes_are(result: dict, root: str) -> dict:
    """Show each node's line 1-based and its file from *root*, the uncut nodes' too.

    A graph handler's uncut nodes (``keepWhole``) are copies of the view's,
    so each list is rewritten once.
    """
    uncut = result.get(whole_result.UNCUT_KEY) or {}
    nodes = [*result.get("nodes", []), *uncut.get("nodes", [])]
    for node in nodes:
        show_entry_line_one_based(node)
    name_files_from_root(nodes, root)
    return result


def _show_where_rows_are(result: dict, root: str) -> dict:
    """Show each summary row's line 1-based and its file from *root*.

    When the size backstop cut the rows, the list remembered uncut holds the kept
    rows too, the same dicts, so that list alone is rewritten.
    """
    uncut = result.get(whole_result.UNCUT_KEY) or {}
    rows = uncut.get("rows", result.get("rows", []))
    for row in rows:
        show_entry_line_one_based(row)
    name_files_from_root(rows, root)
    return result


_TOOL = "ivy_visualize"

_VisualizeMode = Literal[
    "dependencies", "state_machine", "layers", "summary", "requirements"
]


async def _server_to_view(ctx: Any, params: dict) -> tuple[Any, dict]:
    """Return the server a view handler reads, and what a view of no graph adds.

    A view that names a file may take that file's test scope. The deep index of a
    Language Server builds those, so such a view waits for it.

    Args:
        ctx: The tool context.
        params: The view's request, read for ``testFile`` and ``filePath``.

    Returns:
        ``(server, not_ready)``. ``not_ready`` is empty when the graph is ready.
        Otherwise the server holds no graph, so its handler gives the view's empty
        shape, and ``not_ready`` is the refusal that goes over it.
    """
    graph, status = await read_req_graph(
        ctx,
        wait_for_deep_index=bool(params.get("testFile") or params.get("filePath")),
    )
    if graph is None:
        no_graph = SimpleNamespace(
            indexer=SimpleNamespace(requirement_graph=None), workspace_root=ctx.root
        )
        return no_graph, req_graph_unavailable(
            status, _TOOL, "No view was made -- this is not an empty model."
        )
    server = await ctx.make_viz_server_proxy()
    # The graph may have been voided since it was read: the call keeps to that one.
    server.indexer.requirement_graph = graph
    return server, {}


def _refused(view: dict, not_ready: dict) -> dict:
    """Lay the refusal of a graph that is not ready over the view's empty shape.

    The shape's hint says that repeating the call is enough, which holds only while
    a build is under way: after a failed one it goes, and the message says what helps.

    Args:
        view: What the view's handler gave.
        not_ready: What :func:`_server_to_view` gave beside the server.

    Returns:
        The reply; *view* itself when the graph is ready.
    """
    if not not_ready:
        return view
    if not_ready["outcome"]["status"] == _outcome.ERROR:
        view.pop("hint", None)
    return view | not_ready


def _name_closed_folders(ctx: Any, params: dict, view: dict) -> dict:
    """Warn in a view of each folder in its scope that cannot be searched.

    The sources below it may have changed since the graph was made, or be missing from
    it. The folders are those that the summary names from its own search for manifests.

    Args:
        ctx: The tool context.
        params: The view's request, read for the protocol as the summary reads it, and
            for the one of ``filePath`` when neither a protocol nor a test is given.
        view: The view of a graph that is ready.

    Returns:
        *view*, with ``warnings`` when there is such a folder.
    """
    from ivy_lsp.lsp.visualization import _summary_protocol

    unread: list[OSError] = []
    find_manifests(
        ctx.root,
        _summary_protocol({"testFile": params.get("filePath")} | params),
        exclude_paths=excluded_folders(ctx),
        unread=unread,
    )
    if unread:
        view["warnings"] = unread_folder_notes(unread)
    return view


def register_visualization_tools(mcp: Any, ctx: Any) -> None:
    """Register visualization-related MCP tools."""
    # ------------------------------------------------------------------
    # Private helpers (former standalone tool bodies)
    # ------------------------------------------------------------------

    async def _ivy_action_requirements(
        action_name: str | None = None,
        file_path: str | None = None,
        test_file: str | None = None,
        protocol: str | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> dict:
        """Get requirements organized by action boundaries."""
        from ivy_lsp.lsp.visualization import handle_action_requirements

        params, err = build_viz_params(
            ctx,
            file_path=file_path,
            test_file=test_file,
            protocol=protocol,
            tool=_TOOL,
            file_argument="action_file",
        )
        if err:
            return err
        server_proxy, not_ready = await _server_to_view(ctx, params)
        if action_name:
            params["actionName"] = action_name
        if offset:
            params["offset"] = offset
        if limit is not None:
            params["limit"] = limit
        view = _show_where_requirements_are(
            handle_action_requirements(server_proxy, params),
            server_proxy.workspace_root,
        )
        if not_ready:
            return _refused(view, not_ready)
        return _name_closed_folders(ctx, params, view)

    async def _ivy_model_summary_logic(
        test_file: str | None = None,
        protocol: str | None = None,
        sort_by: str | None = None,
        limit: int | None = None,
    ) -> dict:
        """Get per-action requirement counts, state variable usage, and RFC coverage."""
        from ivy_lsp.lsp.visualization import handle_model_summary_table

        params, err = build_viz_params(
            ctx, test_file=test_file, protocol=protocol, tool=_TOOL
        )
        if err:
            return err
        server_proxy, not_ready = await _server_to_view(ctx, params)
        unread: list[OSError] = []
        loaded: list[ManifestLoadResult] = []
        result = _show_where_rows_are(
            handle_model_summary_table(
                server_proxy, params, unread=unread, loaded=loaded
            ),
            server_proxy.workspace_root,
        )
        warnings = found_manifests(ctx.root, loaded, unread).warnings
        if warnings:
            result["warnings"] = warnings

        # P1: Post-process rows with sort_by and limit
        rows = result.get("rows", [])
        if sort_by == "requirement_count":
            rows.sort(key=lambda r: r.get("totalRequirements", 0), reverse=True)
        elif sort_by == "name":
            rows.sort(key=lambda r: r.get("actionName", ""))

        if limit is not None and limit > 0:
            # A list the size backstop already cut names its whole length
            # under "total"; the length here is the cut one's.
            total_rows = result.get("total", len(rows))
            result["rows"] = rows[:limit]
            if total_rows > limit:
                whole_result.remember_uncut(result, "rows", rows)
                result["truncated"] = True
                result["total"] = total_rows
            result["hasMore"] = total_rows > limit
        else:
            result["rows"] = rows

        return _refused(result, not_ready)

    async def _ivy_action_dependency_graph(
        test_file: str | None,
        include_state_vars: bool,
        protocol: str | None,
        max_items: int,
    ) -> dict:
        """Return the action dependency graph showing shared-state relationships."""
        from ivy_lsp.lsp.viz_graphs import handle_action_dependency_graph

        params, err = build_viz_params(
            ctx, test_file=test_file, protocol=protocol, tool=_TOOL
        )
        if err:
            return err
        server_proxy, not_ready = await _server_to_view(ctx, params)
        if include_state_vars:
            params["includeStateVars"] = True
        params["maxItems"] = max_items
        params["keepWhole"] = True
        view = _show_where_nodes_are(
            handle_action_dependency_graph(server_proxy, params),
            server_proxy.workspace_root,
        )
        if not_ready:
            return _refused(view, not_ready)
        return _name_closed_folders(ctx, params, view)

    async def _ivy_state_machine_view(
        test_file: str | None,
        state_var_filter: str | None,
        protocol: str | None,
        max_items: int,
    ) -> dict:
        """Return a state-machine view of the Ivy specification."""
        from ivy_lsp.lsp.viz_graphs import handle_state_machine_view

        params, err = build_viz_params(
            ctx, test_file=test_file, protocol=protocol, tool=_TOOL
        )
        if err:
            return err
        server_proxy, not_ready = await _server_to_view(ctx, params)
        if state_var_filter:
            params["stateVarFilter"] = state_var_filter
        params["maxItems"] = max_items
        params["keepWhole"] = True
        view = _show_where_nodes_are(
            handle_state_machine_view(server_proxy, params),
            server_proxy.workspace_root,
        )
        if not_ready:
            return _refused(view, not_ready)
        return _name_closed_folders(ctx, params, view)

    async def _ivy_layered_overview(
        test_file: str | None,
        group_by: str,
        protocol: str | None,
        max_items: int,
    ) -> dict:
        """Get a layered overview of the Ivy model organized by file or module."""
        from ivy_lsp.lsp.viz_graphs import handle_layered_overview

        params, err = build_viz_params(
            ctx, test_file=test_file, protocol=protocol, tool=_TOOL
        )
        if err:
            return err
        server_proxy, not_ready = await _server_to_view(ctx, params)
        if group_by:
            params["groupBy"] = group_by
        # Every layer is asked for and cut here, as the handler would cut it,
        # so the cut layers are remembered for the reply's whole result.
        params["maxItems"] = 0
        result = handle_layered_overview(server_proxy, params)
        layers = result.get("layers", [])
        # The size backstop may have cut the list: the uncut one holds the kept too.
        uncut = result.get(whole_result.UNCUT_KEY) or {}
        name_files_from_root(uncut.get("layers", layers), server_proxy.workspace_root)
        if 0 < max_items < len(layers):
            whole_result.remember_uncut(result, "layers", layers)
            # The size backstop may have named the whole length already.
            result.setdefault("total_layers", len(layers))
            result["layers"] = layers[:max_items]
            result["truncated"] = True
        if not_ready:
            return _refused(result, not_ready)
        return _name_closed_folders(ctx, params, result)

    # ------------------------------------------------------------------
    # Public MCP tools
    # ------------------------------------------------------------------

    async def _model_summary_impl(
        detail: str,
        test_file: str | None,
        protocol: str | None,
        sort_by: str | None,
        limit: int | None,
        action_name: str | None,
        file_path: str | None,
        offset: int,
        max_items: int,
    ) -> dict:
        """Dispatch helper for summary/requirements views."""
        effective_limit = (
            limit if limit is not None else (max_items if max_items > 0 else None)
        )
        if detail == "requirements":
            return await _ivy_action_requirements(
                action_name, file_path, test_file, protocol, offset, effective_limit
            )
        else:  # summary
            return await _ivy_model_summary_logic(
                test_file, protocol, sort_by, effective_limit
            )

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_visualize(
        mode: Annotated[
            _VisualizeMode,
            Field(
                description='Which view to make (default "dependencies"); the '
                "description says when to choose each of the five."
            ),
        ] = "dependencies",
        relative_path: Annotated[
            str | None,
            Field(
                description="Optional test entry point or verification harness, "
                "relative to the workspace root or to its "
                "protocol-testing/; its transitive include closure "
                "scopes the view. Another "
                "file scopes nothing (scopeInfo.scoped is false). "
                "Distinct from action_file, which filters by "
                "declaration site."
            ),
        ] = None,
        protocol: Annotated[
            str | None,
            Field(
                description="Optional name of a folder under protocol-testing/ "
                '(e.g. "quic", "bgp"): narrows the view to the actions '
                "declared there. A name of no folder is refused."
            ),
        ] = None,
        include_state_vars: Annotated[
            bool,
            Field(
                description="Add state-variable nodes and their writes/reads edges "
                "to the graph (default false). Used by "
                'mode="dependencies".'
            ),
        ] = False,
        state_var_filter: Annotated[
            str | None,
            Field(
                description="Keep only the state variable with exactly this name; "
                "invariants stay listed whatever the name. Used by "
                'mode="state_machine".'
            ),
        ] = None,
        group_by: Annotated[
            Literal["file", "module"],
            Field(
                description='"file" (default) groups by declaring file; "module" '
                'groups by module. Used by mode="layers".'
            ),
        ] = "file",
        max_items: Annotated[
            int,
            Field(
                description="Maximum items per returned list (default 50); 0 means "
                "unlimited. A capped list reports its full length as "
                'total_<list>, in mode="summary" as total and in '
                'mode="requirements" as pagination.total. '
                '"dependencies" and "state_machine" keep the most '
                "connected nodes and the pairs between them. In "
                '"summary" and "requirements" a given limit replaces '
                "it."
            ),
        ] = 50,
        sort_by: Annotated[
            Literal["name", "requirement_count"] | None,
            Field(
                description='"name" sorts rows by actionName; "requirement_count" '
                "by total requirements, highest first; omitted, the rows "
                'have no particular order. Used by mode="summary".'
            ),
        ] = None,
        action_name: Annotated[
            str | None,
            Field(
                description="Show only the action with this name, qualified name or "
                'id. Used by mode="requirements".'
            ),
        ] = None,
        action_file: Annotated[
            str | None,
            Field(
                description="Show only actions declared in this file, relative to "
                "the workspace root or to its protocol-testing/; "
                "relative_path scopes by include closure instead. Used by "
                'mode="requirements".'
            ),
        ] = None,
        offset: Annotated[
            int,
            Field(
                description="Index of the first action to return, for paging "
                '(default 0). Used by mode="requirements".'
            ),
        ] = 0,
        limit: Annotated[
            int | None,
            Field(
                description="Maximum actions to return; overrides max_items. Used "
                'by mode="summary", where 0 means unlimited, and '
                'mode="requirements", where 0 returns none.'
            ),
        ] = None,
    ) -> dict:
        """Visualizes Ivy model structure.

        It shows dependency graphs, state machines, layers, and action summaries.

        Use it to understand a model before you change it: what an action affects, \
what constrains it, and where state is read and written.

        Modes (each result also carries mode and scopeInfo):
        - dependencies: action dependency graph: which action writes state that a \
requirement on another reads. Choose it to see what a change to an action affects → \
{nodes, edges, truncated}
        - state_machine: state variables as nodes. An action gives a transition from \
each variable its requirements read to each one it writes; if it only reads, or only \
writes, between those. Choose it to see one variable's actions and their guards \
(state_var_filter: transitions from it to itself alone) → {nodes, transitions, \
truncated}
        - layers: actions and state variables grouped by file or module. Choose it for \
a first look at an unknown model → {layers}
        - summary: per-action file, requirement and state-var counts. Choose it to \
compare actions, or to find those with the most requirements (sort_by) → {rows, totals}
        - requirements: per-action monitors, state variables and RFC tags, paged. \
Choose it to read what constrains one action (action_name) → {actions, pagination}

        scopeInfo.scoped says whether a test scope narrowed the view; when false, it \
covers the whole model, or the protocol asked for. A view of a requirement graph that \
is not ready is empty and says nothing of the model: INCOMPLETE still_computing means \
try again shortly, ERROR model_not_ready that its build failed or found nothing to read.

        For RFC coverage stats (not per-action), use ivy_coverage mode=stats instead; \
for the actions no monitor constrains, ivy_quality mode=suggestions; for the includes \
between files, ivy_analysis mode=includes; for one file's isolates and exports as Ivy \
itself reads them, ivy_model_info.
        """
        _tc = ToolTraceContext(
            "ivy_visualize",
            {"mode": mode, "relative_path": relative_path, "protocol": protocol},
        )
        if mode not in get_args(_VisualizeMode):
            return _tc.finish(
                invalid_argument(
                    _TOOL,
                    f"Unknown mode '{mode}'. "
                    f"Valid modes: {sorted(get_args(_VisualizeMode))}",
                )
            )
        if sort_by is not None and sort_by not in ("name", "requirement_count"):
            return _tc.finish(
                invalid_argument(
                    _TOOL,
                    f"Invalid 'sort_by' {sort_by!r}. Valid: name, requirement_count.",
                )
            )
        if group_by not in ("file", "module"):
            return _tc.finish(
                invalid_argument(
                    _TOOL, f"Invalid 'group_by' {group_by!r}. Valid: file, module."
                )
            )
        refusal = least_or_error("offset", offset, _TOOL) or least_or_error(
            "limit", limit, _TOOL
        )
        if refusal is None and protocol:
            folder, refusal = existing_protocol_dir_or_error(ctx.root, protocol, _TOOL)
            if folder is not None:
                protocol = os.path.basename(folder)
        if refusal is not None:
            return _tc.finish(refusal)
        if mode == "state_machine":
            result = await _ivy_state_machine_view(
                relative_path, state_var_filter, protocol, max_items
            )
        elif mode == "layers":
            result = await _ivy_layered_overview(
                relative_path, group_by, protocol, max_items
            )
        elif mode in ("summary", "requirements"):
            result = await _model_summary_impl(
                detail=mode,
                test_file=relative_path,
                protocol=protocol,
                sort_by=sort_by,
                limit=limit,
                action_name=action_name,
                file_path=action_file,
                offset=offset,
                max_items=max_items,
            )
        else:  # default: dependencies
            result = await _ivy_action_dependency_graph(
                relative_path, include_state_vars, protocol, max_items
            )
        if protocol:
            # Nothing found in a folder that no search reads says nothing of its model.
            left_out = folder_not_searched(ctx, f"protocol-testing/{protocol}")
            if left_out is not None:
                result.setdefault("warnings", []).append(left_out)
        return _tc.finish(inject_dispatch_key(result, mode))
