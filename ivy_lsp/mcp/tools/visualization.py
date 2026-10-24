"""Visualization tools: ivy_visualize."""

from __future__ import annotations

import logging
from typing import Annotated, Any, Literal

from pydantic import Field

from ivy_lsp.infra.observability import ToolTraceContext
from ivy_lsp.mcp.tools import error_response, inject_dispatch_key, safe_tool
from ivy_lsp.mcp.tools._helpers import build_viz_params, show_entry_line_one_based

logger = logging.getLogger(__name__)


def _show_requirements_lines_one_based(result: dict) -> dict:
    for action in result.get("actions", []):
        show_entry_line_one_based(action)
        for monitors in (action.get("monitors") or {}).values():
            for requirement in monitors:
                show_entry_line_one_based(requirement)
        for state_var in action.get("stateVarsRead", []):
            show_entry_line_one_based(state_var)
        for state_var in action.get("stateVarsWritten", []):
            show_entry_line_one_based(state_var)
    return result


def _show_entry_lines_one_based(result: dict, list_key: str) -> dict:
    for entry in result.get(list_key, []):
        show_entry_line_one_based(entry)
    return result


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
            tool="ivy_visualize",
        )
        if err:
            return err
        server_proxy = await ctx.make_viz_server_proxy()
        if action_name:
            params["actionName"] = action_name
        if offset:
            params["offset"] = offset
        if limit is not None:
            params["limit"] = limit
        return _show_requirements_lines_one_based(
            handle_action_requirements(server_proxy, params)
        )

    async def _ivy_model_summary_logic(
        test_file: str | None = None,
        protocol: str | None = None,
        sort_by: str | None = None,
        limit: int | None = None,
    ) -> dict:
        """Get per-action requirement counts, state variable usage, and RFC coverage."""
        from ivy_lsp.lsp.visualization import handle_model_summary_table

        params, err = build_viz_params(ctx, test_file=test_file, protocol=protocol)
        if err:
            return err
        server_proxy = await ctx.make_viz_server_proxy()
        result = _show_entry_lines_one_based(
            handle_model_summary_table(server_proxy, params), "rows"
        )

        # P1: Post-process rows with sort_by and limit
        rows = result.get("rows", [])
        if sort_by == "requirement_count":
            rows.sort(key=lambda r: r.get("totalRequirements", 0), reverse=True)
        elif sort_by == "name":
            rows.sort(key=lambda r: r.get("actionName", ""))

        if limit is not None and limit > 0:
            total_rows = len(rows)
            result["rows"] = rows[:limit]
            if total_rows > limit:
                result["truncated"] = True
                result["total"] = total_rows
            result["hasMore"] = total_rows > limit
        else:
            result["rows"] = rows

        return result

    async def _ivy_action_dependency_graph(
        test_file: str | None,
        include_state_vars: bool,
        protocol: str | None,
        max_items: int,
    ) -> dict:
        """Return the action dependency graph showing shared-state relationships."""
        from ivy_lsp.lsp.viz_graphs import handle_action_dependency_graph

        params, err = build_viz_params(ctx, test_file=test_file, protocol=protocol)
        if err:
            return err
        server_proxy = await ctx.make_viz_server_proxy()
        if include_state_vars:
            params["includeStateVars"] = True
        params["maxItems"] = max_items
        return _show_entry_lines_one_based(
            handle_action_dependency_graph(server_proxy, params), "nodes"
        )

    async def _ivy_state_machine_view(
        test_file: str | None,
        state_var_filter: str | None,
        protocol: str | None,
        max_items: int,
    ) -> dict:
        """Return a state-machine view of the Ivy specification."""
        from ivy_lsp.lsp.viz_graphs import handle_state_machine_view

        params, err = build_viz_params(ctx, test_file=test_file, protocol=protocol)
        if err:
            return err
        server_proxy = await ctx.make_viz_server_proxy()
        if state_var_filter:
            params["stateVarFilter"] = state_var_filter
        params["maxItems"] = max_items
        return _show_entry_lines_one_based(
            handle_state_machine_view(server_proxy, params), "nodes"
        )

    async def _ivy_layered_overview(
        test_file: str | None,
        group_by: str,
        protocol: str | None,
        max_items: int,
    ) -> dict:
        """Get a layered overview of the Ivy model organized by file or module."""
        from ivy_lsp.lsp.viz_graphs import handle_layered_overview

        params, err = build_viz_params(ctx, test_file=test_file, protocol=protocol)
        if err:
            return err
        server_proxy = await ctx.make_viz_server_proxy()
        if group_by:
            params["groupBy"] = group_by
        params["maxItems"] = max_items
        return handle_layered_overview(server_proxy, params)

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
            Literal[
                "dependencies", "state_machine", "layers", "summary", "requirements"
            ],
            Field(description="Which view to render; the description lists the five."),
        ] = "dependencies",
        relative_path: Annotated[
            str | None,
            Field(
                description="Optional test entry point; its transitive include "
                "closure scopes the view. Distinct from action_file, which "
                "filters by declaration site."
            ),
        ] = None,
        protocol: Annotated[
            str | None,
            Field(description='Protocol name to scope results (e.g. "quic", "bgp").'),
        ] = None,
        include_state_vars: Annotated[
            bool,
            Field(
                description="Add state-variable nodes and their writes/reads "
                'edges to the graph. Used by mode="dependencies".'
            ),
        ] = False,
        state_var_filter: Annotated[
            str | None,
            Field(
                description="Keep only the state variable with exactly this "
                'name. Used by mode="state_machine".'
            ),
        ] = None,
        group_by: Annotated[
            Literal["file", "module"],
            Field(
                description='"file" (default) groups by declaring file; '
                '"module" groups by module. Used by mode="layers".'
            ),
        ] = "file",
        max_items: Annotated[
            int,
            Field(
                description="Maximum items per returned list (default 50); 0 "
                "means unlimited. A capped list reports its full length as "
                "total_<list>."
            ),
        ] = 50,
        sort_by: Annotated[
            Literal["name", "requirement_count"] | None,
            Field(
                description='"name" sorts rows by actionName; '
                '"requirement_count" by total requirements, highest first. '
                'Used by mode="summary".'
            ),
        ] = None,
        action_name: Annotated[
            str | None,
            Field(
                description="Show only the action with this name. Used by "
                'mode="requirements".'
            ),
        ] = None,
        action_file: Annotated[
            str | None,
            Field(
                description="Show only actions declared in this file; "
                "relative_path scopes by include closure instead. Used by "
                'mode="requirements".'
            ),
        ] = None,
        offset: Annotated[
            int,
            Field(
                description="Index of the first action to return, for paging. "
                'Used by mode="requirements".'
            ),
        ] = 0,
        limit: Annotated[
            int | None,
            Field(
                description="Maximum actions to return; overrides max_items. "
                'Used by mode="summary" and mode="requirements".'
            ),
        ] = None,
    ) -> dict:
        """Visualizes Ivy model structure: dependency graphs, state machines, layers, and action summaries.

        Modes (each result also carries mode and scopeInfo):
        - dependencies: action dependency graph → {nodes, edges, truncated}
        - state_machine: state variables and the actions that move them → {nodes, transitions, truncated}
        - layers: actions and state variables grouped by file or module → {layers}
        - summary: per-action requirement and state-variable counts → {rows, totals}
        - requirements: per-action monitors, paged → {actions, pagination}

        Run ivy_index first. For RFC coverage stats (not per-action), use ivy_coverage mode=stats instead.
        """
        _tc = ToolTraceContext(
            "ivy_visualize",
            {"mode": mode, "relative_path": relative_path, "protocol": protocol},
        )
        _valid_modes = {
            "dependencies",
            "state_machine",
            "layers",
            "summary",
            "requirements",
        }
        if mode not in _valid_modes:
            return _tc.finish(
                error_response(
                    f"Unknown mode '{mode}'. Valid modes: {sorted(_valid_modes)}"
                )
            )
        if sort_by is not None and sort_by not in ("name", "requirement_count"):
            return _tc.finish(
                error_response(
                    f"Invalid 'sort_by' {sort_by!r}. Valid: name, requirement_count."
                )
            )
        if group_by not in ("file", "module"):
            return _tc.finish(
                error_response(f"Invalid 'group_by' {group_by!r}. Valid: file, module.")
            )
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
        return _tc.finish(inject_dispatch_key(result, mode))
