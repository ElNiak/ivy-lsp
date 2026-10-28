"""Analysis tools: ivy_status, ivy_analysis, ivy_index."""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import shlex
import sys
from typing import Any, Literal

from ivy_lsp.core.environment import ivy_entry_importable, recorded_ivy_install
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.engine_code import ivy_status_engine, running_engine
from ivy_lsp.infra.observability import ToolTraceContext
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import (
    error_response,
    inject_counted_text,
    inject_dispatch_key,
    safe_tool,
)
from ivy_lsp.mcp.tools._helpers import (
    _typed,
    deep_index_ended_early,
    existing_protocol_dir_or_error,
    files_honouring_exclude_paths,
    mark_includes_unchecked,
    read_req_graph,
    req_graph_unavailable,
    root_relative,
    validated_path_or_error,
)
from ivy_lsp.mcp.tools.workspace import protocols_summary

logger = logging.getLogger(__name__)

# Lexer tier only, so an include list never takes the parser lock (32 r4, 68 Q5);
# the semantic model's per-file list replaces it with ticket 30. probe_tiers reads
# no tier flag, so ivy_status's parsing_tiers is unaffected.
_extractor = TieredExtractor(parser_timeout=0.0, skip_tier1=True)


def _ivy_entry_capabilities() -> dict[str, bool]:
    """The ``ivy_status`` capability booleans, under their historical keys.

    Returns:
        ``ivy_check``, ``ivyc`` (the entry of ``ivy.ivy_to_cpp``) and
        ``ivy_show``, each :func:`ivy_entry_importable` of its module (False,
        with a WARNING, for a broken ``ivy`` package, so ``ivy_status`` still
        answers).
    """
    return {
        "ivy_check": ivy_entry_importable("ivy_check"),
        "ivyc": ivy_entry_importable("ivy_to_cpp"),
        "ivy_show": ivy_entry_importable("ivy_show"),
    }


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

        def _build_graph():
            graph: dict[str, list[str]] = {}
            skipped_count = 0
            cache = ctx.get_basename_cache()

            for discovered in ctx.find_ivy_files(ctx.root):
                # Standalone discovery is root-relative, the sidecar's absolute;
                # the graph is keyed root-relative either way.
                rel_path = root_relative(ctx.root, discovered)
                try:
                    abs_path = os.path.join(ctx.root, rel_path)
                    with open(abs_path, encoding="utf-8", errors="replace") as f:
                        source = f.read()
                    result = _extractor.extract(source, abs_path)
                    graph[rel_path] = result.includes
                except OSError as exc:
                    logger.warning("Skipping unreadable file %s: %s", rel_path, exc)
                    skipped_count += 1
                    continue

            return graph, cache, skipped_count

        loop = asyncio.get_running_loop()
        graph, basename_cache, _skipped = await loop.run_in_executor(
            ctx.tool_executor, _build_graph
        )

        if relative_path is not None:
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
                includes = []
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
                return root_relative(real_root, resolved_abs)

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
                    files_data = {k: files_data[k] for k in truncated_keys}
                    _trunc_result: dict[str, Any] = {
                        "files": files_data,
                        "total_files": len(graph),
                        "truncated": True,
                        "showing": limit,
                    }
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
                most_included = sorted(
                    include_counts.items(), key=lambda x: x[1], reverse=True
                )[:limit]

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
        abs_path, err = validated_path_or_error(ctx, relative_path)
        if err:
            return _tc.finish(err)
        assert abs_path is not None
        if not os.path.isfile(abs_path):
            return _tc.finish(error_response(f"File not found: {relative_path}"))

        result: dict[str, Any] = {
            "file": relative_path,
            "abs_path": abs_path,
        }

        # A reading of the test scopes waits for the deep index, which builds
        # them again once it has re-read every test entry point and harness.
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
        result["endpoint_mirrors"] = [os.path.relpath(t, ctx.root) for t in tests]
        result["endpoint_mirror_count"] = len(tests)
        ended_early = deep_index_ended_early(ctx)
        if ended_early is not None:
            result["deep_index_ended_early"] = ended_early

        # The figures are the path's own test scope's or none: a stack file's
        # holders differ in role and size, so no one of them speaks for it.
        scope = req_graph.get_test_scope(abs_path)
        if scope is None:
            result["test_scope"] = None
        else:
            result["test_scope"] = {
                "path": os.path.relpath(abs_path, ctx.root),
                "kind": scope.kind,
            }
            result["tester_role"] = scope.tester_role
            result["include_closure_size"] = len(scope.include_closure)
            result["include_closure"] = sorted(
                os.path.relpath(f, ctx.root) for f in scope.include_closure
            )
            result["exported_actions"] = sorted(scope.exported_actions)
            result["imported_actions"] = sorted(scope.imported_actions)

        if tests:
            roles = {}
            for t in tests:
                sc = req_graph.get_test_scope(t)
                if sc:
                    roles[os.path.relpath(t, ctx.root)] = sc.tester_role
            result["mirror_roles"] = roles

        resolver = ctx.include_resolver
        if resolver is not None:
            result["partition"] = resolver.get_partition_for_file(abs_path)
            collisions = resolver.collision_map
            basename = os.path.basename(abs_path)
            if basename in collisions:
                result["collision_report"] = {
                    "basename": basename,
                    "variants": [
                        os.path.relpath(p, ctx.root) for p in collisions[basename]
                    ],
                }

        return _tc.finish(result)

    async def _capabilities_impl(ctx: Any) -> dict:
        from ivy_lsp.mcp.tools import get_tool_metadata

        _tc = ToolTraceContext("ivy_status", {"mode": "capabilities"})
        result: dict[str, Any] = {
            "success": True,
            "cli_tools": _ivy_entry_capabilities(),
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
                ctx._lsp_server_ref, "_incremental_stats", None
            ),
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

        # Never waits: a stored-index load in progress reads as such, not as "not loaded".
        from ivy_lsp.mcp.server import StoredIndexLoad

        load = getattr(ctx, "get_stored_index_load", lambda: {})()
        if ctx.workspace_context is not None:
            health["workspace_context"] = "loaded"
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

        health["capabilities"] = _ivy_entry_capabilities()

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
        mode: Literal["capabilities", "health"] = "capabilities",
    ) -> dict:
        """Reports server state: whether Ivy is importable, MCP tool metadata, and runtime health.

        Modes:
        - capabilities: Ivy entry-module importability (cli_tools: ivy_check, ivyc, ivy_show booleans — importable by this server's interpreter, not on PATH), parsing tier, staging health → {cli_tools, mcp_tools, mcp_tool_count, workspace_index_loaded, parsing_tiers, staging_health, engine}
        - health: uptime, memory, cache status, tool call metrics → {server, model_status, verification_cache, tool_metrics, capabilities, workspace_files, workspace_files_basis, workspace_context, ivy_install, protocols, engine}

        engine: this server's engine commit and mode, the delegated Language Server's, and whether they differ.

        Use capabilities to check prerequisites before ivy_verify or ivy_compile.
        """
        if mode == "capabilities":
            result = await _capabilities_impl(ctx)
        else:  # mode == "health"
            result = await _health_check_impl(ctx)
        return inject_dispatch_key(result, mode)

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_analysis(
        mode: Literal["includes", "scope"] = "includes",
        relative_path: str | None = None,
        detail: str = "summary",
        limit: int = 30,
    ) -> dict:
        """Analyzes file relationships: include dependencies and endpoint mirror scoping.

        Modes:
        - includes: include dependency graph → {file, includes, included_by, transitive_includes} (single-file) or {total_files, entry_points, most_included} (summary)
        - scope: a file's test scope, or the tests that hold it → {file, test_scope, endpoint_mirrors, endpoint_mirror_count, mirror_roles, partition, collision_report}; test_scope is {path, kind} and tester_role, include_closure, include_closure_size, exported_actions and imported_actions appear only for a file with its own test scope; a stack file gets its tests' roles in mirror_roles, test_scope null

        For workspace-level collisions, use ivy_diagnostics mode=collisions.
        """
        if mode == "includes":
            result = await _include_graph_impl(relative_path, detail, limit, ctx)
        else:  # mode == "scope"
            if not relative_path:
                return error_response("mode='scope' requires 'relative_path'.")
            result = await _scope_impl(relative_path, ctx)
        return inject_dispatch_key(result, mode)

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_index(
        protocol: str = "all",
        fast: bool = False,
        status: bool = False,
        force: bool = False,
    ) -> dict:
        """Builds or checks a protocol's stored index (.ivy-index/); it never reloads a Language Server's model.

        Returns, by path -- these differ, and none of them is a flat
        ``{protocol, files_indexed, duration_s, tier}``:

        * build, one protocol or all: ``{"summaries": [...]}``, one entry per
          protocol from ``IndexBuilder.build_protocol`` --
          ``{protocol, files, status, parse_errors, ...}`` where ``status`` is
          ``ok`` | ``skipped_fresh`` | ``refused_tier_downgrade`` | ``empty``.
        * ``status=True``, one protocol: ``{protocol, status, changed_files,
          total_files}`` with ``status`` ``fresh`` | ``stale_minor`` |
          ``stale_major`` | ``empty`` (no ``.ivy`` sources).
        * ``status=True, protocol="all"``: ``{"status_reports": [...]}``,
          empty directories included.

        Every path also carries the ``outcome`` envelope
        (``ivy_lsp.mcp.outcome``); read ``outcome.status`` for the verdict
        rather than inferring one from these fields. In a Language Server, every
        path also names the files that server counts from text the disk does not
        hold (``unsaved_documents``, ``changed_on_disk``, each with a warning),
        which no rebuild of the index reaches.

        Use status=True to check staleness without rebuilding.

        IMPORTANT: full index build takes 30s-5min.

        Args:
            protocol: Protocol name (e.g. "quic") or "all" for all protocols.
            fast: Use Tier 2 (lexer) only, skip full parser.
            status: Check staleness without rebuilding.
            force: Re-extract every file, ignoring the per-file cache. Use to
                repair an index whose entries are wrong rather than stale --
                the cache is keyed on file content, so an entry that is wrong
                for any other reason is never invalidated by editing nothing.
        """
        _tc = ToolTraceContext(
            "ivy_index",
            {"protocol": protocol, "fast": fast, "status": status, "force": force},
        )

        # "all" is reserved and joins nothing. Any other value is joined into a
        # path, so it must be an identifier that names a real directory: a
        # misspelt name would otherwise grade as an empty protocol.
        named_dir: str | None = None
        if protocol != "all":
            named_dir, refusal = existing_protocol_dir_or_error(ctx.root, protocol)
            if refusal is not None:
                return _tc.finish(refusal)

        try:
            from ivy_lsp.core.workspace.context import protocol_directories
            from ivy_lsp.core.workspace.detection import detect_ivy_workspace
            from ivy_lsp.lsp.index_builder import IndexBuilder, default_workers
        except ImportError as exc:
            return _tc.finish(
                error_response(
                    f"Index builder not available: {exc}",
                )
            )

        ws_config = detect_ivy_workspace(start_dir=ctx.root)

        if status:
            builder = IndexBuilder(ctx.root, ws_config)
            if protocol == "all":
                results = [
                    builder.check_status(proto_dir)
                    for proto_dir in protocol_directories(ctx.root)
                ]
                status_result: dict = {"status_reports": results}
            else:
                status_result = builder.check_status(named_dir)
            inject_counted_text(status_result, ctx.counted_text_report())
            return _tc.finish(status_result)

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
        )
        loop = asyncio.get_running_loop()

        # Invalidated before the build as well as after it (68 Q3): a model
        # build running now is superseded, and the index build waits on the
        # build lock for its thread to exit.
        ctx.invalidate_caches()
        logger.info("Invalidated model caches before index rebuild")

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
                # Reload workspace context after build
                ws_ctx = getattr(ctx, "workspace_context", None)
                if ws_ctx is not None:
                    try:
                        from ivy_lsp.core.workspace.context import WorkspaceContext

                        ctx.workspace_context = WorkspaceContext.load(ctx.root)
                        logger.info("Reloaded WorkspaceContext after index build")
                    except Exception:
                        logger.debug("WorkspaceContext reload failed", exc_info=True)

            # Invalidate semantic model and requirement graph caches so
            # ivy_coverage and other tools pick up the rebuilt index.
            ctx.invalidate_caches()
            logger.info("Invalidated model caches after index rebuild")

        if protocol == "all":
            summaries = await loop.run_in_executor(
                ctx.tool_executor,
                functools.partial(builder.build_all, on_complete=_on_complete),
            )
        else:
            summary = await loop.run_in_executor(
                ctx.tool_executor,
                functools.partial(
                    builder.build_protocol, named_dir, on_complete=_on_complete
                ),
            )
            summaries = [summary]
        _name_the_full_build(
            summaries, [named_dir] if named_dir else protocol_directories(ctx.root)
        )

        # Refresh staging so ivy_verify/ivy_compile pick up renamed or newly
        # added .ivy files without a server restart.
        refresh_workspace_files_after_build(ctx)

        # The status=True returns above are a staleness report, not a build,
        # and keep default_outcome's PASS -- see its ivy_index comment.
        build_result: dict = {"summaries": summaries}
        build_result["outcome"] = _outcome.compute_index_outcome(build_result)
        inject_counted_text(build_result, ctx.counted_text_report())
        return _tc.finish(build_result)


def refresh_workspace_files_after_build(ctx: Any) -> None:
    """Read the workspace's files again from disk after an index build.

    The resolver walks the workspace again and re-links its staging in place:
    the staging root keeps its path, files added since are linked and files
    gone are dropped (``refresh_from_disk``). In a Language Server the refresh
    is then followed up as the look at the folders before a tool call is: an
    added file gets the Live re-index an open gives it, and a removed one is
    forgotten as a Re-index forgets it. A failed refresh is logged at DEBUG.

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
    if not (refresh.added or refresh.removed):
        return
    ctx._basename_cache_invalidate()
    server = getattr(ctx, "_lsp_server_ref", None)
    if server is not None:
        from ivy_lsp.lsp.ui.monitoring import follow_disk_refresh

        follow_disk_refresh(server, refresh)


def _name_the_full_build(summaries: list[dict], protocol_dirs: list[str]) -> None:
    """Append the full build in a shell to each tier-downgrade refusal's error.

    The builder's refusal names no override and no route. Through this tool its
    caller is usually one whose full build did not finish within the call's
    timeout, so the reply names the escape that has none: the same build, run in
    a shell by this server's interpreter on the protocol's absolute directory.
    Called before the outcome is computed, so ``outcome.detail`` carries it too.

    Args:
        summaries: The builder's summaries; each refused one's ``errors[0]`` is
            extended in place.
        protocol_dirs: The directories the build walked; a summary names its
            protocol by the directory's basename.
    """
    by_name = {os.path.basename(d): os.path.abspath(d) for d in protocol_dirs}
    for summary in summaries:
        if summary.get("status") != "refused_tier_downgrade":
            continue
        command = shlex.join(
            [sys.executable, "-m", "ivy_lsp", "index", by_name[summary["protocol"]]]
        )
        summary["errors"][0] = (
            f"{summary['errors'][0]} If a full build does not finish within this "
            f"tool call's timeout, run it in a shell, where no timeout applies: "
            f"{command}"
        )


# ---------------------------------------------------------------------------
# Collision diagnostics helper (used by ivy_diagnostics mode="collisions")
# ---------------------------------------------------------------------------


async def _handle_collisions_mode(ctx: Any) -> dict:
    """Report include-name collisions classified by layer relationship.

    Examines the resolver's ``_collision_map`` and classifies each collision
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
    if not resolver or not hasattr(resolver, "_collision_map"):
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

    collision_map = resolver._collision_map
    file_to_layer = getattr(resolver, "_file_to_layer", {})
    active_layers = getattr(resolver, "_active_layers", set())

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
        results, len(getattr(resolver, "_staged_files", None) or ())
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
            detail="the include resolver staged no file, so there is nothing to compare",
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
