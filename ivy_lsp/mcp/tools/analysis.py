"""Analysis tools: ivy_status, ivy_analysis, ivy_index."""

from __future__ import annotations

import asyncio
import contextvars
import os
import shlex
import sys
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, Iterable, Literal

from pydantic import Field

from ivy_lsp.core.environment import recorded_ivy_install
from ivy_lsp.core.ivy_run import readiness
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.engine_code import ivy_status_engine, running_engine
from ivy_lsp.infra.observability import ToolTraceContext, get_logger, get_session_logger
from ivy_lsp.infra.observability.core import get_call_id
from ivy_lsp.infra.progress import FINISHED_PHASES, progress, set_detail
from ivy_lsp.infra.utils.linked_folders import linked_protocol_folders
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import (
    error_response,
    file_not_found,
    inject_counted_text,
    inject_dispatch_key,
    invalid_argument,
    safe_tool,
    whole_result,
)
from ivy_lsp.mcp.tools._helpers import (
    _typed,
    deep_index_ended_early,
    existing_protocol_dir_or_error,
    files_honouring_exclude_paths,
    folder_not_searched,
    least_or_error,
    listed_folder,
    mark_includes_unchecked,
    name_files_from_root,
    no_workspace_file_cause,
    read_req_graph,
    req_graph_unavailable,
    root_relative,
    validated_path_or_error,
    workspace_members,
)
from ivy_lsp.mcp.tools.caller_meta import meta_for_caller
from ivy_lsp.mcp.tools.progress_view import THIS_SERVER, _host_table, progress_answer
from ivy_lsp.mcp.tools.workspace import protocols_summary

if TYPE_CHECKING:
    from ivy_lsp.lsp.index_builder import IndexJob

logger = get_logger(__name__)

_TOOL = "ivy_analysis"

#: How much of the workspace's include graph a call without a path returns.
_DETAILS = ("summary", "full")

# Lexer tier only, so an include list never takes the parser lock (32 r4, 68 Q5);
# the semantic model's per-file list replaces it with ticket 30. probe_tiers reads
# no tier flag, so ivy_status's parsing_tiers is unaffected.
_extractor = TieredExtractor(parser_timeout=0.0, skip_tier1=True)


#: The command of an index build that a reply offers, to be run in the workspace. With
#: ``-P`` Python takes no module from there.
BUILD_IN_A_SHELL = (sys.executable, "-P", "-m", "ivy_lsp", "index")

#: The key ``ivy_status`` reports each Ivy run's readiness under.
_STATUS_TOOLS = {"check": "ivy_check", "compile": "ivyc", "show": "ivy_show"}


def _ready_tools() -> dict[str, bool]:
    """Return whether each Ivy tool can start here, under ``ivy_status``'s keys.

    A broken ``ivy`` package reads False, with a WARNING, so ``ivy_status``
    still answers.
    """
    ready = readiness()["ready"]
    return {name: ready[run] for run, name in _STATUS_TOOLS.items()}


def _engine_section() -> dict:
    """The ``ivy_status`` engine section, from records this process holds.

    No network call: the Language Server's engine is the one its last
    qualifying ``/health`` reported to the sidecar monitor.

    Returns:
        :func:`~ivy_lsp.infra.engine_code.ivy_status_engine` of this server's
        engine code, the held route and that route's host record.
    """
    route = sidecar_client.get_sidecar_route()
    host = sidecar_client.sidecar_host_engine(route[0]) if route else None
    return ivy_status_engine(running_engine(), route, host)


def register_analysis_tools(mcp: Any, ctx: Any) -> None:
    """Register analysis-related MCP tools."""

    def _file_named(relative_path: str) -> str | None:
        """Find the file that stands where the include graph looks for this path.

        Beside the path itself: the path under ``protocol-testing/``, and the
        path without that prefix, for a workspace rooted inside the folder.

        Returns:
            Its absolute path, or None when there is no such file.
        """
        _, _, inside = relative_path.partition("protocol-testing/")
        candidates = [relative_path, os.path.join("protocol-testing", relative_path)]
        if inside and relative_path.startswith("protocol-testing/"):
            candidates.append(inside)
        for candidate in candidates:
            abs_path, err = validated_path_or_error(ctx, candidate, _TOOL)
            if err is None and abs_path is not None and os.path.isfile(abs_path):
                return abs_path
        return None

    def _is_file(path: str, asked: str) -> bool:
        """Say whether two paths name one file, by the file and not by their text.

        On a disk that ignores letter case, a link may write its target in another
        case than the folders list it, and a real path keeps that spelling.
        A hard link is a name of its file too.
        """
        try:
            return os.path.samefile(path, asked)
        except OSError:  # Gone since it was found.
            return False

    def _why_not_listed(asked: str, unread: list[str]) -> str:
        """Say why the include graph holds no entry for a file."""
        if any(_is_file(path, asked) for path in unread):
            return "it cannot be read"
        abs_path = listed_folder(ctx.root, os.path.realpath(asked))
        if not abs_path.endswith(".ivy"):
            return "it is not an .ivy file"
        if workspace_members(ctx, [abs_path]):
            return "the active workspace leaves it out"
        return f"it is no workspace file: {no_workspace_file_cause(ctx, abs_path)}"

    async def _include_graph_impl(
        relative_path: str | None,
        detail: str,
        limit: int,
        ctx: Any,
    ) -> dict:
        logger.debug(
            "[ivy_analysis/includes] workspace=%s, args=%r",
            ctx.root,
            {"relative_path": relative_path},
        )

        _tc = ToolTraceContext(
            "ivy_analysis",
            {"mode": "includes", "relative_path": relative_path},
        )

        asked = None if relative_path is None else _file_named(relative_path)
        if relative_path is not None and asked is None:
            _, err = validated_path_or_error(ctx, relative_path, _TOOL)
            return _tc.finish(
                err or file_not_found(_TOOL, f"File not found: {relative_path}")
            )

        # Read here and not for each file: following a link is slow.
        links = linked_protocol_folders(ctx.root)

        def _build_graph():
            graph: dict[str, list[str]] = {}
            unread: list[str] = []
            cache = ctx.get_basename_cache()

            for discovered in ctx.find_ivy_files(ctx.root):
                # Standalone discovery is root-relative, the sidecar's absolute;
                # the graph is keyed root-relative either way.
                rel_path = root_relative(ctx.root, discovered, links)
                try:
                    abs_path = os.path.join(ctx.root, rel_path)
                    with open(abs_path, encoding="utf-8", errors="replace") as f:
                        source = f.read()
                    result = _extractor.extract(source, abs_path)
                    graph[rel_path] = result.includes
                except OSError as exc:
                    logger.warning("Skipping unreadable file %s: %s", rel_path, exc)
                    unread.append(abs_path)
                    continue

            return graph, cache, unread

        loop = asyncio.get_running_loop()
        graph, basename_cache, unread = await loop.run_in_executor(
            ctx.tool_executor, _build_graph
        )

        if relative_path is not None:
            assert asked is not None
            includes = graph.get(relative_path)
            resolved_key = relative_path
            if includes is None:
                alt_key = "protocol-testing/" + relative_path
                includes = graph.get(alt_key)
                if includes is not None:
                    resolved_key = alt_key
            if includes is None:
                for pfx in ["protocol-testing/", "protocol-testing" + os.sep]:
                    if relative_path.startswith(pfx):
                        stripped = relative_path[len(pfx) :]
                        includes = graph.get(stripped)
                        if includes is not None:
                            resolved_key = stripped
                            break
            if includes is None:
                # The path is another name of a file: where a link leads, a link, or
                # another spelling.
                for key in graph:
                    if _is_file(os.path.join(ctx.root, key), asked):
                        includes, resolved_key = graph[key], key
                        break
            unlisted: dict[str, Any] = {}
            if includes is None:
                includes = []
                why = _why_not_listed(asked, unread)
                unlisted["warnings"] = [
                    f"The includes of {relative_path} are not listed: {why}."
                ]
            target_basename = os.path.basename(resolved_key)
            if target_basename.endswith(".ivy"):
                target_basename = target_basename[:-4]
            included_by = [fp for fp, incs in graph.items() if target_basename in incs]

            # One include chain: ``resolved_path`` is IncludeResolver.resolve's
            # answer, never a guess over the basename cache. ``candidates``
            # stays the shadowing set (every same-basename file).
            resolver = ctx.include_resolver
            if resolver is None:
                try:
                    with open(
                        os.path.join(ctx.root, resolved_key),
                        encoding="utf-8",
                        errors="replace",
                    ) as f:
                        source = f.read()
                except OSError as exc:
                    logger.warning(
                        "Cannot count unchecked includes of %s: %s", resolved_key, exc
                    )
                    source = ""
                _unchecked_result: dict[str, Any] = {
                    "file": relative_path,
                    "includes": [{"module": inc} for inc in includes],
                    "included_by": included_by,
                    **unlisted,
                }
                mark_includes_unchecked(_unchecked_result, source, "ivy_analysis")
                return _tc.finish(_unchecked_result)

            # resolve() returns realpaths; a relpath against a non-real root
            # would climb out of the tree.
            real_root = os.path.realpath(ctx.root)

            def _resolve_from(inc_name: str, includer_key: str) -> str | None:
                resolved_abs = resolver.resolve(
                    inc_name, os.path.join(ctx.root, includer_key)
                )
                if resolved_abs is None:
                    return None
                return root_relative(real_root, resolved_abs, links)

            resolved = []
            for inc in includes:
                rp = _resolve_from(inc, resolved_key)
                entry: dict[str, Any] = {"module": inc, "resolved_path": rp}
                candidates = basename_cache.get(inc, [])
                if len(candidates) > 1:
                    entry["candidates"] = candidates
                resolved.append(entry)

            # Each module resolves from the file that includes it: resolve()'s
            # answer depends on the asking file's layer.
            transitive: set[str] = set()
            stack = [(inc, resolved_key) for inc in includes]
            while stack:
                mod, includer = stack.pop()
                if mod in transitive:
                    continue
                transitive.add(mod)
                mod_path = _resolve_from(mod, includer)
                if mod_path and mod_path in graph:
                    stack.extend((sub, mod_path) for sub in graph[mod_path])

            _file_result: dict[str, Any] = {
                "file": relative_path,
                "includes": resolved,
                "included_by": included_by,
                "transitive_includes": sorted(transitive),
                **unlisted,
            }
            return _tc.finish(_file_result)
        else:
            all_included = set()
            for incs in graph.values():
                all_included.update(incs)
            entry_points = sorted(
                fp
                for fp in graph
                if os.path.splitext(os.path.basename(fp))[0] not in all_included
            )

            if detail == "full":
                files_data = {fp: {"includes": incs} for fp, incs in graph.items()}
                if limit > 0 and len(files_data) > limit:
                    truncated_keys = sorted(files_data.keys())[:limit]
                    _trunc_result: dict[str, Any] = {
                        "files": {k: files_data[k] for k in truncated_keys},
                        "total_files": len(graph),
                        "truncated": True,
                        "showing": limit,
                    }
                    whole_result.remember_uncut(_trunc_result, "files", files_data)
                    return _tc.finish(_trunc_result)
                _full_result: dict[str, Any] = {
                    "files": files_data,
                    "total_files": len(graph),
                }
                return _tc.finish(_full_result)
            else:
                include_counts: dict[str, int] = {}
                for incs in graph.values():
                    for inc in incs:
                        include_counts[inc] = include_counts.get(inc, 0) + 1
                ranked = sorted(
                    include_counts.items(), key=lambda x: x[1], reverse=True
                )
                most_included = ranked[:limit]

                _summary_result: dict[str, Any] = {
                    "total_files": len(graph),
                    "entry_points": entry_points[:limit],
                    "entry_point_count": len(entry_points),
                    "most_included": [
                        {"module": mod, "included_by_count": cnt}
                        for mod, cnt in most_included
                    ],
                    "detail": "summary",
                    "hint": "Use detail='full' for the complete graph.",
                }
                if limit > 0 and len(entry_points) > limit:
                    whole_result.remember_uncut(
                        _summary_result, "entry_points", entry_points
                    )
                if limit > 0 and len(ranked) > limit:
                    whole_result.remember_uncut(
                        _summary_result,
                        "most_included",
                        [
                            {"module": mod, "included_by_count": cnt}
                            for mod, cnt in ranked
                        ],
                    )
                return _tc.finish(_summary_result)

    async def _scope_impl(relative_path: str, ctx: Any) -> dict:
        logger.debug(
            "[ivy_scope] workspace=%s, args=%r",
            ctx.root,
            {"relative_path": relative_path},
        )
        _tc = ToolTraceContext(
            "ivy_analysis", {"mode": "scope", "relative_path": relative_path}
        )
        abs_path, err = validated_path_or_error(ctx, relative_path, _TOOL)
        if err:
            return _tc.finish(err)
        assert abs_path is not None
        if not os.path.isfile(abs_path):
            return _tc.finish(file_not_found(_TOOL, f"File not found: {relative_path}"))

        result: dict[str, Any] = {
            "file": relative_path,
            "abs_path": abs_path,
        }

        # A reading of the test scopes waits for the deep index, which builds
        # them again once it has re-read every test entry point and harness. An
        # early end is read on both sides of the graph: a Re-index can start in
        # between.
        ended_early = deep_index_ended_early(ctx)
        req_graph, graph_status = await read_req_graph(ctx, wait_for_deep_index=True)
        if req_graph is None or not hasattr(req_graph, "get_tests_for_file"):
            # With no requirement graph nothing was looked up, and an empty
            # endpoint_mirrors would claim that no test scope holds the path.
            # A missing graph is answered from its status, as ivy_search's is;
            # a graph with no test-scope layer cannot be asked either.
            if req_graph is None:
                refusal = req_graph_unavailable(
                    graph_status,
                    "ivy_analysis",
                    "No test scope was looked up -- this is not an empty result.",
                )
            else:
                refusal = _typed(
                    error_response(
                        "The requirement graph is unavailable (still building, "
                        "on retry cooldown, failed, or built from files with "
                        "nothing to extract), so no test scope was looked up -- "
                        "this is not an empty result."
                    ),
                    "ivy_analysis",
                    _outcome.ERROR,
                    "model_not_ready",
                )
            return _tc.finish(refusal)

        tests = sorted(req_graph.get_tests_for_file(abs_path))
        scope = req_graph.get_test_scope(abs_path)
        collisions = getattr(ctx.include_resolver, "collision_map", {})
        variants = collisions.get(os.path.basename(abs_path), [])
        held = () if scope is None else scope.include_closure
        named = {path: {"file": path} for path in (abs_path, *tests, *held, *variants)}
        name_files_from_root(named.values(), ctx.root)

        def _shown(paths: Iterable[str]) -> list[str]:
            return [named[path]["file"] for path in paths]

        result["endpoint_mirrors"] = sorted(_shown(tests))
        result["endpoint_mirror_count"] = len(tests)
        ended_early = ended_early or deep_index_ended_early(ctx)
        if ended_early is not None:
            result["deep_index_ended_early"] = ended_early

        # The figures are the path's own test scope's or none: a stack file's
        # holders differ in role and size, so no one of them speaks for it.
        if scope is None:
            result["test_scope"] = None
        else:
            result["test_scope"] = {
                "path": named[abs_path]["file"],
                "kind": scope.kind,
            }
            result["tester_role"] = scope.tester_role
            result["include_closure_size"] = len(scope.include_closure)
            result["include_closure"] = sorted(_shown(held))
            result["exported_actions"] = sorted(scope.exported_actions)
            result["imported_actions"] = sorted(scope.imported_actions)

        if tests:
            roles = {}
            for t in tests:
                sc = req_graph.get_test_scope(t)
                if sc:
                    roles[named[t]["file"]] = sc.tester_role
            result["mirror_roles"] = roles

        resolver = ctx.include_resolver
        if resolver is not None:
            result["partition"] = resolver.get_partition_for_file(abs_path)
            if variants:
                result["collision_report"] = {
                    "basename": os.path.basename(abs_path),
                    "variants": _shown(variants),
                }

        return _tc.finish(result)

    async def _capabilities_impl(ctx: Any) -> dict:
        from ivy_lsp.mcp.tools import get_tool_metadata

        _tc = ToolTraceContext("ivy_status", {"mode": "capabilities"})
        result: dict[str, Any] = {
            "success": True,
            "cli_tools": _ready_tools(),
            "mcp_tools": {
                name: {
                    "category": meta.get("category", ""),
                    "cost": meta.get("cost", ""),
                }
                for name, meta in get_tool_metadata().items()
            },
            "mcp_tool_count": len(get_tool_metadata()),
            "workspace_index_loaded": ctx.workspace_context is not None,
            "staleness_detail": {
                proto_idx.protocol: {
                    "status": proto_idx.staleness.status,
                    "mtime_changed": proto_idx.staleness.changed_files,
                }
                for proto_idx in (
                    ctx.workspace_context.protocol_indexes.values()
                    if ctx.workspace_context is not None
                    else []
                )
            },
            "incremental_analysis": getattr(
                ctx._lsp_server_ref, "incremental_stats", None
            ),
        }
        # Before a deferred load, the staleness comes from the manifests alone, and
        # nothing loads or waits.
        from ivy_lsp.mcp.server import DEFERRED_LOAD_TEXT, StoredIndexLoad

        load = getattr(ctx, "get_stored_index_load", lambda: {})()
        if load.get("state") == StoredIndexLoad.DEFERRED:
            result["stored_indexes"] = {
                "load": DEFERRED_LOAD_TEXT,
                "protocols": protocols_summary(ctx) or {},
            }
        try:
            loop = asyncio.get_running_loop()
            result["parsing_tiers"] = await asyncio.wait_for(
                loop.run_in_executor(ctx.tool_executor, _extractor.probe_tiers),
                timeout=3.0,
            )
        except asyncio.TimeoutError:
            result["parsing_tiers"] = {"error": "probe timed out (3s)"}
        except Exception:
            logger.warning("parsing_tiers probe failed", exc_info=True)
            result["parsing_tiers"] = {"error": "probe failed"}
        if ctx.include_resolver is not None and hasattr(
            ctx.include_resolver, "staging_health"
        ):
            try:
                result["staging_health"] = ctx.include_resolver.staging_health()
            except Exception:
                logger.warning("staging_health probe failed", exc_info=True)
        if "staging_health" not in result and ctx.workspace_context is not None:
            ws_cfg = getattr(ctx.workspace_context, "workspace_config", None)
            layers = getattr(ws_cfg, "workspace_layers", None) if ws_cfg else None
            if layers is None:
                layers = []
                for _proto, idx in ctx.workspace_context.protocol_indexes.items():
                    manifest = getattr(idx, "manifest", {})
                    ws_layers = manifest.get("workspace_layers", [])
                    if ws_layers:
                        layers = ws_layers
                        break
            result["staging_health"] = {
                "layers_active": bool(layers),
                "layer_count": len(layers) if layers else 0,
                "total_staged": 0,
                "files_mapped_to_layers": 0,
                "source": "workspace_config_fallback",
            }
        result["engine"] = _engine_section()
        return _tc.finish(result)

    async def _health_check_impl(ctx: Any) -> dict:
        from ivy_lsp.mcp.tools import get_tool_metrics

        _tc = ToolTraceContext("ivy_status", {"mode": "health"})

        health: dict[str, Any] = {
            "success": True,
            "server": {
                "workspace": ctx.root,
                "staging_dir": ctx.staging_dir,
                "workspace_index_loaded": ctx.workspace_context is not None,
            },
            "model_status": ctx.get_model_status(),
        }

        # This answering process's resolver only: ivy_status is local_only, so a
        # sidecar's resolver is never consulted here.
        resolver = ctx.include_resolver
        if resolver is None:
            health["server"]["include_resolver"] = {
                "available": False,
                "reason": "resolver_unavailable",
            }
        else:
            try:
                sh = resolver.staging_health()
                health["server"]["include_resolver"] = {
                    "available": True,
                    "layer_count": sh["layer_count"],
                    "files_mapped_to_layers": sh["files_mapped_to_layers"],
                    "symlink_failures": sh["symlink_failures"],
                }
            except Exception as exc:
                logger.warning("include_resolver staging_health failed", exc_info=True)
                health["server"]["include_resolver"] = {
                    "available": True,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        # Never waits: a stored-index load in progress reads as such, not as "not
        # loaded".
        from ivy_lsp.mcp.server import DEFERRED_LOAD_TEXT, StoredIndexLoad

        load = getattr(ctx, "get_stored_index_load", lambda: {})()
        if ctx.workspace_context is not None:
            health["workspace_context"] = "loaded"
        elif load.get("state") == StoredIndexLoad.DEFERRED:
            health["workspace_context"] = DEFERRED_LOAD_TEXT
        elif load.get("state") == StoredIndexLoad.LOADING:
            health["workspace_context"] = f"loading ({load['seconds']:.1f} s so far)"
        elif err := getattr(ctx, "workspace_context_error", None):
            health["workspace_context"] = f"unavailable ({err})"
        elif load.get("state") == StoredIndexLoad.FAILED:
            # A pre-warm thread that stopped mid-load leaves only the record's error.
            health["workspace_context"] = f"unavailable ({load['error']})"
        else:
            health["workspace_context"] = "unavailable (not loaded)"

        # This answering process's record only: ivy_status is local_only, so a
        # sidecar's record is never consulted here.
        install = recorded_ivy_install()
        if install is None:
            health["ivy_install"] = "unavailable (not recorded)"
        else:
            refuse = get_config().ivy_install.refuse_on_mismatch
            health["ivy_install"] = {
                **install.as_dict(),
                "on_mismatch": "refuse" if refuse else "warn",
            }

        if hasattr(ctx, "get_verify_cache_summary"):
            try:
                health["verification_cache"] = ctx.get_verify_cache_summary()
            except Exception as exc:
                logger.warning("verification_cache summary failed", exc_info=True)
                health["verification_cache"] = {"error": str(exc)}

        metrics = get_tool_metrics()
        tool_stats = {}
        for tool_name, m in metrics.items():
            avg_duration = (
                round(m.total_duration / m.call_count, 2) if m.call_count > 0 else 0
            )
            tool_stats[tool_name] = {
                "call_count": m.call_count,
                "avg_duration_seconds": avg_duration,
                "error_count": m.error_count,
                "timeout_count": m.timeout_count,
            }
        health["tool_metrics"] = tool_stats

        health["capabilities"] = _ready_tools()

        try:
            health["workspace_files"] = len(files_honouring_exclude_paths(ctx))
        except Exception:
            logger.warning("workspace_files count failed", exc_info=True)
            health["workspace_files"] = -1
        health["workspace_files_basis"] = "discovered, exclude_paths honoured"

        protocols = protocols_summary(ctx)
        if protocols is not None:
            health["protocols"] = protocols

        health["engine"] = _engine_section()

        return _tc.finish(health)

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_status(
        mode: Annotated[
            Literal["capabilities", "health", "progress"],
            Field(
                description='"capabilities" (default): can Ivy run here, and which '
                'tools there are. "health": what is loaded and how the '
                'calls went. "progress": what runs now.'
            ),
        ] = "capabilities",
        call_id: Annotated[
            str | None,
            Field(
                description="For mode=progress only: the one record to return, by "
                "its id or by the id of the delegating call it runs for "
                "(extra.caller_call_id); omitted, every record is "
                "listed. A finished ivy_status call is never listed. "
                "Refused with another mode."
            ),
        ] = None,
    ) -> dict:
        """Reports whether the Ivy tool server works.

        It covers whether Ivy can be imported, the tools offered, the runtime health, \
and running calls.

        Use it when a tool fails, answers strangely or seems stuck, and to check \
before ivy_verify or ivy_compile that Ivy can run here.

        Modes:
        - capabilities: whether Ivy can run, and which tools there are. Choose it \
first. cli_tools says for ivy_check, ivyc and ivy_show whether this server's \
interpreter can import each (PATH does not count); stored_indexes, there only before \
the stored indexes are loaded, gives each protocol's staleness → {cli_tools, \
mcp_tools, mcp_tool_count, workspace_index_loaded, staleness_detail, stored_indexes?, \
parsing_tiers, staging_health?, engine}
        - health: what this server has loaded and how its calls went. Choose it when \
answers look stale or empty. model_status and workspace_context say whether the model \
and the stored indexes are loaded, ivy_install which Ivy is imported, tool_metrics \
each tool's calls, errors and timeouts → {server, model_status, workspace_context, \
ivy_install, verification_cache, tool_metrics, capabilities, workspace_files, \
workspace_files_basis, protocols?, engine}
        - progress: every call and job in flight, or finished within \
progress_retention (900 s by default), of this server and its Language Server. Choose \
it when a call is slow or a build goes on in the background. Each record gives where \
it runs, its arguments, phase, detail, elapsed time and budget left → {records, host, \
retention_s}

        engine gives this server's engine commit and mode, its Language Server's, and \
whether they differ. Apart from engine, capabilities and health speak of this server \
alone, not of its Language Server.

        For a workflow's phase, build state and journal, use ivy_workflow_state; for \
the age of a stored index, ivy_index action=status.
        """
        if call_id is not None and mode != "progress":
            return invalid_argument(
                "ivy_status",
                f"Invalid 'call_id': only mode='progress' reads it, not mode={mode!r}.",
            )
        if mode == "capabilities":
            result = await _capabilities_impl(ctx)
        elif mode == "health":
            result = await _health_check_impl(ctx)
        else:  # mode == "progress"
            _tc = ToolTraceContext(
                "ivy_status", {"mode": "progress", "call_id": call_id}
            )
            result = _tc.finish(await progress_answer(call_id))
        return inject_dispatch_key(result, mode)

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_analysis(
        mode: Annotated[
            Literal["includes", "scope"],
            Field(
                description='"includes" (default): what a file includes and what '
                'includes it. "scope": the file\'s test scope, or the '
                "tests that hold it."
            ),
        ] = "includes",
        relative_path: Annotated[
            str | None,
            Field(
                description="The .ivy file, relative to the workspace root or to "
                'its protocol-testing/. Required by mode="scope"; '
                'without it mode="includes" answers for the whole '
                "workspace."
            ),
        ] = None,
        detail: Annotated[
            str,
            Field(
                description='"summary" (default): entry points and most included '
                'modules. "full": every file with its includes, as '
                "{files, total_files, truncated?, showing?}. Used by "
                'mode="includes" without relative_path; another value '
                "is refused in both modes."
            ),
        ] = "summary",
        limit: Annotated[
            int,
            Field(
                description="Most entries in each list, 0 or more (default 30). "
                'Used by mode="includes" without relative_path. 0 means '
                'no cap with detail="full", and empty lists with '
                '"summary".'
            ),
        ] = 30,
    ) -> dict:
        """Shows how Ivy files depend on each other.

        It covers include dependencies, test scopes, and endpoint mirrors.

        Use it to see which files include a file, which tests a change to it reaches, \
or which file an include leads to.

        Modes:
        - includes: what a file includes and what includes it. Choose it before you \
move or rename a file; without relative_path it gives the workspace's entry points and \
its most included modules → {file, includes: [{module, resolved_path, candidates?}], \
included_by, transitive_includes} (one file) or {total_files, entry_points, \
entry_point_count, most_included} (workspace)
        - scope: a file's test scope, or the tests that hold it. Choose it to find the \
tests to compile or verify after an edit → {file, test_scope, endpoint_mirrors, \
endpoint_mirror_count, mirror_roles?, partition?, collision_report?}; test_scope is \
{path, kind} and tester_role, include_closure, include_closure_size, exported_actions \
and imported_actions appear only for a file with its own test scope; a stack file gets \
its tests' roles in mirror_roles, test_scope null

        resolved_path is null for an include that leads to no file; candidates, there \
when several files have the module's name, lists them all. included_by lists the \
direct includers alone, by the module's name, so it can hold a file that includes \
another file of that name. endpoint_mirrors are the test entry points and harnesses \
whose scope holds the file, its own included. With no include resolver, includes of \
one file reads INCOMPLETE resolver_unavailable. scope reads the requirement graph: \
INCOMPLETE still_computing means try again shortly.

        For workspace-level collisions, use ivy_diagnostics mode=collisions; for how \
actions depend on each other, ivy_visualize mode=dependencies; for what a changed type \
reaches, ivy_propagation mode=impact.
        """
        if detail not in _DETAILS:
            return invalid_argument(
                _TOOL, f"Invalid 'detail' {detail!r}. Valid: {', '.join(_DETAILS)}."
            )
        refusal = least_or_error("limit", limit, _TOOL)
        if refusal is not None:
            return refusal
        if mode == "includes":
            result = await _include_graph_impl(relative_path, detail, limit, ctx)
        else:  # mode == "scope"
            if not relative_path:
                return invalid_argument(_TOOL, "mode='scope' requires 'relative_path'.")
            result = await _scope_impl(relative_path, ctx)
        return inject_dispatch_key(result, mode)

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_index(
        protocol: Annotated[
            str,
            Field(
                description="The name of a folder under protocol-testing/ (e.g. "
                '"quic"), or "all" (default). A name of no folder is '
                "refused."
            ),
        ] = "all",
        action: Annotated[
            Literal["build", "status", "stop"],
            Field(
                description='"build" (default) writes the index, "status" builds '
                'nothing, "stop" ends the protocol\'s build, or every '
                'one with protocol="all".'
            ),
        ] = "build",
        fast: Annotated[
            bool,
            Field(
                description="Read the files with the lexer only (Tier 2), which "
                "gives a weaker index sooner (default false: full "
                "parse). It never replaces a full-parse index: that "
                "build reads refused_tier_downgrade and writes nothing. "
                'For action="build" only; refused with another.'
            ),
        ] = False,
        force: Annotated[
            bool,
            Field(
                description="Read every file again and ignore the cache (default "
                "false). The cache is keyed on file content, so force "
                "repairs entries that are wrong, not stale. For "
                'action="build" only; refused with another.'
            ),
        ] = False,
    ) -> dict:
        """Builds or checks a protocol's stored index (.ivy-index/).

        It can also stop a running build. It never reloads a Language Server's model.

        Use it to see whether a stored index is still current, to build or renew it, \
or to repair one whose entries are wrong (force).

        Actions:
        - build: parse the files and store the result. Choose it when status reads \
stale → {"summaries": [...]}, one {protocol, files, status, parse_errors, ...} per \
protocol; status is ok, skipped_fresh ("all" only: nothing changed), \
refused_tier_downgrade (see fast), empty, failed or stopped (it keeps its index)
        - status: compare the index with the files. Choose it first → {protocol, \
status, changed_files, total_files}, or {"status_reports": [...]} for "all"; status is \
fresh, stale_minor (under a tenth of the files changed), stale_major (more, no index, \
a refused one, or other folders excluded) or empty (no file to index)
        - stop: end a build. Choose it when a build is no longer wanted → {stopped: \
[{job, where, stopped, finished, ended?}], message}. Finished protocols keep their new \
index. It can end another session's build in a shared Language Server

        A build that outlives the call answers {job, summaries, message}, INCOMPLETE \
still_computing, and goes on: do not build again. A build call for a protocol being \
built joins that build.

        A status adds refusal for an index the engine refuses, reason for one whose \
excluded folders changed, both with rebuild_with if a build helps. With no index, \
reason alone names a closed folder that hides every file.

        Read outcome.status for the verdict. In a Language Server, build and status \
name the files counted from text not on disk (unsaved_documents, changed_on_disk), \
which no rebuild reaches.

        IMPORTANT: a full build of hundreds of files can take over 10 min.

        Watch a build with ivy_status(mode="progress"). For errors in a file, use \
ivy_diagnostics.
        """
        started = time.monotonic()
        _tc = ToolTraceContext(
            "ivy_index",
            {"protocol": protocol, "action": action, "fast": fast, "force": force},
        )
        for name, given in (("fast", fast), ("force", force)):
            if given and action != "build":
                return _tc.finish(
                    invalid_argument(
                        "ivy_index",
                        f"Invalid {name!r}: only action='build' reads it, not "
                        f"action={action!r}.",
                    )
                )

        # "all" is reserved and joins nothing. Any other value is joined into a
        # path, so it must be an identifier that names a real directory: a
        # misspelt name would otherwise grade as an empty protocol.
        named_dir: str | None = None
        if protocol != "all":
            named_dir, refusal = existing_protocol_dir_or_error(
                ctx.root, protocol, "ivy_index"
            )
            if refusal is not None:
                return _tc.finish(refusal)
        named = None if named_dir is None else os.path.basename(named_dir)

        try:
            from ivy_lsp.core.workspace.context import (
                protocol_directories,
                second_name_refusal,
            )
            from ivy_lsp.core.workspace.detection import detect_ivy_workspace
            from ivy_lsp.lsp.index_builder import (
                IndexBuilder,
                IndexJob,
                default_workers,
            )
        except ImportError as exc:
            return _tc.finish(
                error_response(
                    f"Index builder not available: {exc}",
                )
            )

        def _left_out(protocol_dir: str) -> str | None:
            name = os.path.basename(protocol_dir)
            return folder_not_searched(ctx, f"protocol-testing/{name}")

        if named_dir is not None and action != "status":
            # A stop is refused for a second name alone: no build has that name.
            left_out = _left_out(named_dir) if action == "build" else None
            left_out = left_out or second_name_refusal(named_dir, ctx.root)
            if left_out is not None:
                return _tc.finish(
                    invalid_argument(
                        "ivy_index",
                        f"Invalid 'protocol': {left_out}. No index is built for it.",
                    )
                )
        if action == "stop":
            return _tc.finish(await _stop_builds(ctx, named))
        ws_config = detect_ivy_workspace(start_dir=ctx.root)

        if action == "status":
            builder = IndexBuilder(ctx.root, ws_config)
            warnings = []
            results = []
            for proto_dir in (
                [named_dir] if named_dir else protocol_directories(ctx.root)
            ):
                report = builder.check_status(proto_dir)
                left_out = _left_out(proto_dir)
                if left_out is not None:
                    # The status holds for what is stored, and names no build to run.
                    report.pop("rebuild_with", None)
                    warnings.append(f"{left_out}. A build of this protocol is refused.")
                results.append(report)
            status_result: dict = (
                results[0] if named_dir else {"status_reports": results}
            )
            if warnings:
                # Before the reports: the reply's body is cut at its end.
                status_result = {"warnings": warnings, **status_result}
            inject_counted_text(status_result, ctx.counted_text_report())
            return _tc.finish(status_result)

        def _on_complete() -> None:
            # IndexBuilder runs this on the build's thread before it releases
            # the build lock (68 Q11), so a build queued behind the index build
            # reads the rebuilt index instead of being discarded by this
            # invalidation. It holds the build lock: never wait on a builder here.

            # During the stored-index load no context is set yet: the load owes a reload
            # instead, and hands the builds the rebuilt index when it ends. Never waits.
            if getattr(ctx, "owe_stored_index_reload", lambda: False)():
                logger.info(
                    "[MCP-INDEX] Stored indexes are still loading; they are loaded "
                    "again when the load ends"
                )
            else:
                # Reload workspace context after build. The next model and graph of an
                # MCP process are made from it (McpServerState.workspace_context). A
                # Language Server keeps its own: its analysis passes read there which
                # stored index its live model was started from.
                ws_ctx = getattr(ctx, "workspace_context", None)
                if ws_ctx is not None:
                    try:
                        from ivy_lsp.core.workspace.context import WorkspaceContext
                        from ivy_lsp.mcp.server import keep_what_was_not_loaded

                        loaded = WorkspaceContext.load(ctx.root)
                        keep_what_was_not_loaded(ws_ctx, loaded)
                        ctx.workspace_context = loaded
                        logger.info("Reloaded WorkspaceContext after index build")
                    except Exception:
                        # An MCP process tries again before its next tool call.
                        logger.warning(
                            "[MCP-INDEX] The stored indexes could not be loaded after "
                            "the index build; the copy from before stays in use",
                            exc_info=True,
                        )

            # Invalidate semantic model and requirement graph caches so
            # ivy_coverage and other tools pick up the rebuilt index.
            ctx.invalidate_caches()
            logger.info("Invalidated model caches after index rebuild")

        def _protocols_to_build() -> list[str]:
            if named is not None:
                return [named]
            builder = IndexBuilder(ctx.root, ws_config)
            return [os.path.basename(d) for d in builder.protocols_to_build()]

        # On a thread: on a slow disk the look at every folder takes a while.
        to_build = await asyncio.to_thread(_protocols_to_build)

        def _new_job() -> tuple[IndexJob, Callable[[], list[dict]]]:
            # Invalidated before the build as well as after it (68 Q3): a model
            # build running now is superseded, and the index build waits on the
            # build lock for its thread to exit.
            ctx.invalidate_caches()
            logger.info("Invalidated model caches before index rebuild")
            job = IndexJob(
                ctx.root,
                to_build,
                every=named_dir is None,
                fast=fast,
                force=force,
            )
            # Parallel by default. This tool runs under a fixed call timeout, and a
            # sequential full parse of a large protocol cannot finish inside it --
            # which is what pushed callers onto fast=True, the one option that
            # silently downgrades the index it was meant to refresh.
            builder = IndexBuilder(
                ctx.root,
                ws_config,
                fast=fast,
                force=force,
                workers=default_workers(),
                job=job,
            )

            def build() -> list[dict]:
                if named_dir is None:
                    summaries = builder.build_all(on_complete=_on_complete)
                else:
                    summaries = [
                        builder.build_protocol(named_dir, on_complete=_on_complete)
                    ]
                # Refresh staging so ivy_verify/ivy_compile pick up renamed or newly
                # added .ivy files without a server restart.
                refresh_workspace_files_after_build(ctx)
                return summaries

            return job, build

        job, joined = _join_or_start(ctx.root, named, _new_job)
        if not joined:
            watch = asyncio.create_task(_stop_with_the_server(job))
            _build_watches.add(watch)
            watch.add_done_callback(_build_watches.discard)
        budget = get_config().effective_tool_timeout("ivy_index")
        deadline = started + _until_its_reply(budget)
        set_detail(job.how_far)
        if not await _has_answered(job, named, deadline, stops_it=not joined):
            told = _still_building(job, named, ctx.root)
            inject_counted_text(told, ctx.counted_text_report())
            return _tc.finish(told)

        # The action="status" returns above are a staleness report, not a build,
        # and keep default_outcome's PASS -- see its ivy_index comment.
        build_result: dict = {
            "summaries": _naming_the_full_build(job.summaries(named), ctx.root)
        }
        build_result["outcome"] = _outcome.compute_index_outcome(build_result)
        _name_the_failed(build_result)
        forced_tier = get_config().force_tier
        if forced_tier > 1 and not job.fast:
            _mark_the_forced_lexer(build_result["outcome"], forced_tier)
        if joined and (fast, force) != (job.fast, job.force):
            build_result["warnings"] = [
                f"This call joined the running build {job.job_id}, which was started "
                f"with fast={job.fast}, force={job.force}."
            ]
        inject_counted_text(build_result, ctx.counted_text_report())
        return _tc.finish(build_result)


#: The index builds this process runs, each until its thread has ended.
_running_builds: list[IndexJob] = []
_running_builds_lock = threading.Lock()

#: The task that waits beside each of them; the event loop alone holds none.
_build_watches: set[asyncio.Task] = set()

#: How often a call that waits for a build looks at it, in seconds.
_BUILD_POLL_S = 0.05

#: How often the task that waits beside a build looks whether it has ended.
_WATCH_POLL_S = 1.0

#: Seconds of a build call's budget kept for its reply, a quarter of a short one.
#: The runner cancels a call at its budget, and its reply would name no build.
_REPLY_RESERVE_S = 5.0

#: How long a stop waits for the files that were begun, in seconds: a quarter of a
#: short budget.
_STOP_WAIT_S = 10.0

#: The least time in which a host is asked to end its build, in seconds.
_LEAST_ASK_S = 1.0


def _until_its_reply(budget: float) -> float:
    """Seconds of *budget* after which a call that still waits writes its reply."""
    return budget - min(_REPLY_RESERVE_S, budget / 4)


def _join_or_start(
    root: str,
    protocol: str | None,
    new_job: Callable[[], tuple[IndexJob, Callable[[], list[dict]]]],
) -> tuple[IndexJob, bool]:
    """Find the running build that will answer a call, or start one.

    Args:
        root: The workspace root.
        protocol: The protocol asked for; None for all.
        new_job: Makes the job of a new build, and the call that builds. It runs
            on the event loop, under the lock, so it reads no folder.

    Returns:
        The job, and whether it was running already.
    """
    with _running_builds_lock:
        for job in _running_builds:
            if job.workspace_root == root and job.builds(protocol):
                return job, True
        job, build = new_job()
        _running_builds.append(job)

    def run() -> None:
        result: list[dict] | Exception = RuntimeError("The build's thread was ended.")
        try:
            result = build()
        except Exception as exc:
            logger.error("The build %s failed", job.job_id, exc_info=True)
            result = exc
        finally:
            job.end(result)
            with _running_builds_lock:
                _running_builds.remove(job)

    # The build's lines and rows carry the id of the call that started it. No daemon:
    # an MCP process that ends in order waits for it, so an index that is being written
    # is finished; _stop_with_the_server ends a build that is not writing yet. A
    # Language Server waits for no thread at its end (end_cleanly), and can cut a write:
    # no index is fresh by that (write_index_artifacts).
    thread = threading.Thread(
        target=contextvars.copy_context().run,
        args=(run,),
        name=f"{job.job_id}-build",
        daemon=False,
    )
    try:
        thread.start()
    except RuntimeError as exc:  # The system refuses the thread, so nothing builds.
        job.end(exc)
        with _running_builds_lock:
            _running_builds.remove(job)
    return job, False


async def _stop_with_the_server(job: IndexJob) -> None:
    """Stop *job* when the server's event loop ends: that cancels its tasks.

    The process then waits for the build's thread, which would read every file left. A
    Language Server's end comes at once and cancels nothing: its build ends with it.
    """
    try:
        while not job.answered(None):
            await asyncio.sleep(_WATCH_POLL_S)
    except asyncio.CancelledError:
        job.stop()
        raise


async def _has_answered(
    job: IndexJob, protocol: str | None, deadline: float, *, stops_it: bool
) -> bool:
    """Wait for a build's answer until *deadline*; say whether it came.

    A cancel of the call that started the build stops it, and is raised once the
    build has ended. The runner cancels a call at its budget too, which stops none.

    Args:
        job: The build.
        protocol: The protocol whose answer is waited for; None for the whole build.
        deadline: When the wait ends, on the monotonic clock.
        stops_it: Whether the call started the build.
    """
    try:
        while not job.answered(protocol):
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(_BUILD_POLL_S)
        return True
    except asyncio.CancelledError:
        if stops_it and time.monotonic() < deadline:
            job.stop()
            while not job.answered(None):
                await asyncio.sleep(_BUILD_POLL_S)
        raise


def _still_building(job: IndexJob, protocol: str | None, root: str) -> dict:
    """The reply of a call that ends before its build, INCOMPLETE ``still_computing``.

    Args:
        job: The build, which goes on.
        protocol: The protocol asked for; None for all.
        root: The workspace root.
    """
    folder = () if protocol is None else (os.path.join("protocol-testing", protocol),)
    command = [*BUILD_IN_A_SHELL, *(folder or ("--all",))]
    asked = f'protocol="{protocol or "all"}", action="stop"'
    message = (
        'Do not build again: ivy_status(mode="progress") shows how far the build is, '
        f"and ivy_index({asked}) ends it. To build in a shell instead, where no "
        f"timeout applies, end it first, then run in {root}: {shlex.join(command)}"
    )
    reply = {
        "job": job.job_id,
        "summaries": _naming_the_full_build(job.summaries(), root),
        "message": message,
    }
    _typed(reply, "ivy_index", _outcome.INCOMPLETE, "still_computing")
    # The state here, the advice in the message: a rendered reply shows both.
    state = f"the build goes on as job {job.job_id}: {job.how_far()}"
    reply["outcome"]["detail"] = state
    return reply


async def _stop_builds(ctx: Any, protocol: str | None) -> dict:
    """Answer ``ivy_index(action="stop")``: end the builds here and in the host.

    Args:
        ctx: The tool context.
        protocol: The protocol whose build is ended; None ends every build.

    Returns:
        ``{stopped, message}``, with ``warnings`` when the host could not be asked.
    """
    started = time.monotonic()
    with _running_builds_lock:
        jobs = [job for job in _running_builds if job.workspace_root == ctx.root]
    ended = []
    for job in jobs:
        stopped = job.stop(protocol)
        finished = [p for p in job.finished() if protocol in (None, p)]
        if stopped or finished:
            ended.append((job, stopped, finished))
    budget = get_config().effective_tool_timeout("ivy_index")
    until = started + min(_STOP_WAIT_S, budget / 4)
    # Asked now: a build there may be waiting for the lock that one here gives up.
    asked = asyncio.create_task(
        _stop_on_the_host(protocol, started + _until_its_reply(budget))
    )
    try:
        rows = []
        for job, stopped, finished in ended:
            row = {
                "job": job.job_id,
                "where": THIS_SERVER,
                "stopped": stopped,
                "finished": finished,
            }
            if stopped:
                while not job.answered(protocol) and time.monotonic() < until:
                    await asyncio.sleep(_BUILD_POLL_S)
                row["ended"] = job.answered(protocol)
            rows.append(row)
        hosts_rows, warnings, places = await asked
    finally:
        asked.cancel()
    rows += hosts_rows
    reply: dict = {"stopped": rows, "message": _stop_message(rows, protocol, places)}
    if warnings:
        reply["warnings"] = warnings
        reply["message"] = " ".join([reply["message"], *warnings])
    return reply


async def _stop_on_the_host(
    protocol: str | None, until: float
) -> tuple[list[dict], list[str], list[str]]:
    """End the builds that run in the held Language Server.

    Its table of jobs is read first, and it is asked to stop a build only when it
    lists one. An engine whose ``ivy_index`` has no ``action`` lists no build, and
    would start one if it were asked. The build can be another session's, as a Language
    Server can be shared: its table does not say whose build it runs.

    Args:
        protocol: The protocol whose build is ended; None ends every build.
        until: When the answer must be in, on the monotonic clock.

    Returns:
        The rows of its answer, the warnings, and the servers that were asked.
    """
    here = [THIS_SERVER]
    port = sidecar_client.get_sidecar_port()
    if port is None:
        return [], [], here
    server = f"the Language Server on port {port}"
    call_id = get_call_id()
    table, error = await _host_table(port, call_id, time.monotonic())
    if table is None:
        return (
            [],
            [f"A build in {server} is not ended: it was not read ({error})."],
            here,
        )
    if not any(
        row.get("kind") == "job"
        and str(row.get("id")).startswith("index:")
        and row.get("phase") not in FINISHED_PHASES
        for row in table
    ):
        engines = _engine_section()
        # A note says that the commits do not tell the whole engine code.
        if engines["comparison"] == "same commit" and "note" not in engines:
            return [], [], [*here, server]
        return (
            [],
            [
                f"{server[0].upper()}{server[1:]} lists no build. Its engine is not "
                "known to be this server's: an older one builds without listing it, "
                "and such a build ends only with that server."
            ],
            [*here, server],
        )
    within = until - time.monotonic()
    if within < _LEAST_ASK_S:
        return (
            [],
            [
                f"A build in {server} is not ended: this call had no time left to "
                "ask for it."
            ],
            here,
        )
    meta = None
    if call_id is not None:
        meta = meta_for_caller(call_id, get_session_logger().session_id)
    answer = await sidecar_client.call_sidecar_once(
        port,
        "ivy_index",
        {"protocol": protocol or "all", "action": "stop"},
        within,
        meta=meta,
    )
    data = getattr(answer, "structuredContent", None)
    rows = data.get("stopped") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return [], [f"{server} did not say whether it ended its build."], here
    where = f"host {port}"
    return [{**row, "where": where} for row in rows], [], [*here, server]


def _stop_message(rows: list[dict], protocol: str | None, places: list[str]) -> str:
    """Say what a stop ended, and what it left.

    Args:
        rows: The builds it met.
        protocol: The protocol asked for; None for all.
        places: The servers that were asked.
    """
    said = []
    for row in rows:
        parts = []
        if row["stopped"]:
            names = ", ".join(row["stopped"])
            parts.append(
                f"stopped {names}, which keep{'' if row['stopped'][1:] else 's'} the "
                "stored index from before, if there was one"
            )
        if row["finished"]:
            names = ", ".join(row["finished"])
            parts.append(f"{names} {'are' if row['finished'][1:] else 'is'} finished")
        if not row["stopped"] and protocol is not None and row["job"] == "index:all":
            parts.append(
                "nothing was stopped, and the build goes on with its other protocols, "
                "if any are left"
            )
        if row["stopped"] and not row["ended"]:
            parts.append(
                "the files that were begun are still read to their end, then the "
                "build is over"
            )
        said.append(f"{row['job']} ({row['where']}): {'; '.join(parts)}.")
    if said:
        return " ".join(said)
    what = "No index build" if protocol is None else f"No index build of {protocol}"
    nothing = f"{what} was running in {' or in '.join(places)}; nothing was ended."
    last = progress.get(f"index:{protocol or 'all'}")
    if last is not None and last["phase"] in FINISHED_PHASES:
        nothing += f" The last one, {last['id']}, ended {last['phase']}."
    return nothing


def refresh_workspace_files_after_build(ctx: Any) -> None:
    """Read the workspace's files again from disk after an index build.

    The resolver walks the workspace again and re-links its staging in place:
    the staging root keeps its path, files added since are linked and files
    gone are dropped (``refresh_from_disk``). In a Language Server the refresh
    is then followed up as the look at the folders before a tool call is: an
    added file gets the Live re-index an open gives it, and a removed one is
    forgotten as a Re-index forgets it. A refresh that found the same files is
    followed up too: an open document's list can have read an include that went
    and returned meanwhile. A failed refresh is logged at DEBUG.

    Args:
        ctx: The tool context of the process that ran the build.
    """
    resolver = ctx.include_resolver
    if resolver is None:
        return
    try:
        refresh = resolver.refresh_from_disk()
    except Exception:
        logger.debug("Staging refresh failed", exc_info=True)
        return
    if refresh.added or refresh.removed:
        ctx._basename_cache_invalidate()
    server = getattr(ctx, "_lsp_server_ref", None)
    if server is not None:
        from ivy_lsp.lsp.ui.monitoring import follow_disk_refresh

        follow_disk_refresh(server, refresh)


def _naming_the_full_build(summaries: list[dict], root: str) -> list[dict]:
    """Append the full build in a shell to each tier-downgrade refusal's error.

    The builder's refusal names no override and no route. Through this tool its
    caller is usually one whose full build did not finish within the call's
    timeout, so the reply names the escape that has none: the same build, run in
    a shell by this server's interpreter on the protocol's absolute directory.
    Called before the outcome is computed, so ``outcome.detail`` carries it too.

    Under a ``force_tier`` below the parser the same build in a shell may be refused
    too: the setting holds there as well when ``.ivy-lsp.yaml`` or the shell's
    environment carries it. The builder's text names the setting, so no route is added.

    Args:
        summaries: The builder's summaries. They stay as they are: each reply that
            hands them on names the route itself.
        root: The workspace root.

    Returns:
        The summaries, each refused one with its ``errors[0]`` extended.
    """
    if get_config().force_tier > 1:
        return summaries
    told = []
    for summary in summaries:
        if summary.get("status") == "refused_tier_downgrade":
            folder = os.path.abspath(
                os.path.join(root, "protocol-testing", summary["protocol"])
            )
            command = shlex.join([*BUILD_IN_A_SHELL, folder])
            error = (
                f"{summary['errors'][0]} If a full build does not finish within this "
                f"tool call's timeout, run it in a shell, where no timeout applies: "
                f"{command}"
            )
            summary = {**summary, "errors": [error, *summary["errors"][1:]]}
        told.append(summary)
    return told


def _name_the_failed(build_result: dict) -> None:
    """Make the outcome ERROR when the build of a protocol failed.

    One is enough, as it is for a refused one. The failure then gives the reason, as
    no other flag puts it right, and the refusal keeps its text and its evidence. A
    stop keeps its own outcome, which names each other protocol with its status.

    Args:
        build_result: The build's payload with its outcome, changed in place.
    """
    failed = [s for s in build_result["summaries"] if s.get("status") == "failed"]
    outcome = build_result["outcome"]
    if not failed or outcome["reason"] == "cancelled":
        return
    told = [f"{one['protocol']}: {one['errors'][0]}" for one in failed]
    if outcome["reason"] == "schema_downgrade":
        refused = outcome["evidence"]["witness"]["refused_protocols"]
        told.append(f"{', '.join(refused)}: {outcome['detail']}")
    build_result["outcome"] = _outcome.make(
        "ivy_index",
        _outcome.ERROR,
        reason="internal_error",
        detail=" ".join(told),
        evidence_=outcome["evidence"],
    )
    _outcome.validate(build_result["outcome"])


def _mark_the_forced_lexer(outcome: dict, forced_tier: int) -> None:
    """Keep ``lexer_tier_parse`` on a full build the setting held to the lexer.

    The index records the forced tier as its policy, and the outcome flags no
    lexer output a policy asked for. Here the call asked for the parser and only
    the ``force_tier`` setting stood in the way, so the reply still says that the
    index is weaker than the one asked for.

    Args:
        outcome: The build's outcome envelope, changed in place.
        forced_tier: The ``force_tier`` setting the build ran under.
    """
    if outcome["status"] != _outcome.PASS:
        return
    if not outcome["evidence"]["witness"]["parse_tiers"].get("lexer"):
        return
    outcome["detail"] = (
        f"the force_tier setting is {forced_tier}, so this full build read its "
        "files with the lexer and not with the parser"
    )
    confidence = outcome["confidence"]
    confidence["level"] = "potentially_spurious"
    if "lexer_tier_parse" not in confidence["qualifiers"]:
        confidence["qualifiers"].insert(0, "lexer_tier_parse")


# ---------------------------------------------------------------------------
# Collision diagnostics helper (used by ivy_diagnostics mode="collisions")
# ---------------------------------------------------------------------------


async def _handle_collisions_mode(ctx: Any) -> dict:
    """Report include-name collisions classified by layer relationship.

    Examines the resolver's ``collision_map`` and classifies each collision
    by whether the files involved span layer boundaries and whether those
    layers fall within the currently active workspace.

    Classification rules:

    - ``"intra-layer"`` / severity ``"error"``: two files with the same
      basename belong to the *same* layer — this is a build-system bug.
    - ``"cross-layer-in-scope"`` / severity ``"warning"``: the collision
      spans multiple layers and at least one of those layers is in the
      active workspace.
    - ``"cross-boundary"`` / severity ``"info"``: the collision spans
      multiple layers and none of the layers are active (safely isolated by
      the workspace boundary).

    Returns a dict with keys:
        - ``total_collisions``: int
        - ``by_severity``: dict with counts for "error", "warning", "info"
        - ``collisions``: list of collision entries sorted errors-first
        - ``outcome``: FAIL ``diagnostic_error`` on an intra-layer collision,
          counted by staged basename

    Args:
        ctx: MCP ``ToolContext`` (must have ``include_resolver`` attribute).

    Returns:
        Collision report dict, or ``{"error": ..., "collisions": []}`` read
        INCOMPLETE ``resolver_unavailable`` when no resolver answers.
    """
    resolver = ctx.include_resolver
    if not resolver or not hasattr(resolver, "collision_map"):
        unchecked = _outcome.make(
            "ivy_diagnostics",
            _outcome.INCOMPLETE,
            reason="resolver_unavailable",
            detail="no include resolver in this process, so no collision was checked",
        )
        _outcome.validate(unchecked)
        return {
            "collisions": [],
            "error": "Resolver not available",
            "outcome": unchecked,
        }

    collision_map = resolver.collision_map
    file_to_layer = getattr(resolver, "file_to_layer", {})
    active_layers = getattr(resolver, "active_layers", set())

    results = []
    for basename, paths in collision_map.items():
        layers_involved: set = set()
        for p in paths:
            real_p = os.path.realpath(p)
            layer = file_to_layer.get(real_p, "unknown")
            layers_involved.add(layer)

        # Classify severity based on layer relationship
        if len(layers_involved) <= 1:
            # All variants in the same layer — this is a real problem
            severity = "error"
            classification = "intra-layer"
        elif active_layers and layers_involved & active_layers:
            # At least one layer involved is currently active
            severity = "warning"
            classification = "cross-layer-in-scope"
        else:
            # Collision across an inactive boundary — safely isolated
            severity = "info"
            classification = "cross-boundary"

        results.append(
            {
                "basename": basename,
                "paths": list(paths),
                "layers": sorted(layers_involved),
                "severity": severity,
                "classification": classification,
            }
        )

    # Sort: errors first, then warnings, then info
    _severity_order = {"error": 0, "warning": 1, "info": 2}
    results.sort(key=lambda r: _severity_order.get(r["severity"], 3))

    report: dict[str, Any] = {
        "total_collisions": len(results),
        "by_severity": {
            "error": sum(1 for r in results if r["severity"] == "error"),
            "warning": sum(1 for r in results if r["severity"] == "warning"),
            "info": sum(1 for r in results if r["severity"] == "info"),
        },
        "collisions": results,
    }
    report["outcome"] = collisions_outcome(
        results, len(getattr(resolver, "staged_files", None) or ())
    )
    return report


def collisions_outcome(collisions: list[dict[str, Any]], staged: int) -> dict:
    """The collision report's outcome, counted by staged basename.

    Staging keeps one file per basename, flat or layered, so the basenames are
    the unit: an intra-layer collision refutes its basename, and the rest are
    discharged. No staged basename reads ERROR ``no_files_matched``, as a check
    over zero files would pass vacuously.

    Args:
        collisions: The classified collision entries.
        staged: How many basenames the resolver staged.

    Returns:
        A validated outcome envelope.
    """
    if staged <= 0:
        out = _outcome.make(
            "ivy_diagnostics",
            _outcome.ERROR,
            reason="no_files_matched",
            detail=(
                "the include resolver staged no file, so there is nothing to compare"
            ),
        )
        _outcome.validate(out)
        return out
    refuted = sorted(
        c["basename"] for c in collisions if c["classification"] == "intra-layer"
    )
    ev = _outcome.evidence(
        "files",
        evaluated=staged,
        discharged=max(staged - len(refuted), 0),
        refuted=len(refuted),
        subjects=refuted,
    )
    if refuted:
        out = _outcome.make(
            "ivy_diagnostics",
            _outcome.FAIL,
            reason="diagnostic_error",
            detail=f"{len(refuted)} intra-layer collision(s): " + ", ".join(refuted),
            evidence_=ev,
        )
    else:
        out = _outcome.make(
            "ivy_diagnostics",
            _outcome.PASS,
            detail=f"no intra-layer collision among {staged} staged basename(s)",
            evidence_=ev,
        )
    _outcome.validate(out)
    return out
