"""Verification tools: ivy_verify, ivy_compile, ivy_model_info."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from typing import Any

from ivy_lsp.core.verification import run_ivy_check as shared_ivy_check
from ivy_lsp.core.verification import run_ivy_compile as shared_ivy_compile
from ivy_lsp.core.verification import run_ivy_show as shared_ivy_show
from ivy_lsp.infra.observability import trace_tool
from ivy_lsp.infra.utils.ivy_output import extract_error_summary, parse_ivy_output
from ivy_lsp.infra.utils.validation import validate_ivy_param as _validate_ivy_param
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import error_response, inject_scope_metadata, safe_tool
from ivy_lsp.mcp.tools._helpers import resolve_scope, validated_path_or_error
from ivy_lsp.mcp.tools.verification_cache import (
    CacheEntry,
    cache_is_fresh,
    cache_per_isolate_results,
    content_sha_for,
    create_cache,
    evict_oldest,
    get_cache_summary,
    get_file_mtime,
    get_include_mtimes,
)

logger = logging.getLogger(__name__)


def _with_verify_outcome(result: dict, isolate: str | None) -> dict:
    """Attach ivy_verify's outcome to a result that carries check evidence.

    Every return path of the handler goes through here, the cache hits
    included: a cached result is returned from an early branch, and leaving it
    to ``safe_tool``'s default outcome would read its ``success: True`` and
    answer PASS -- reinstating the vacuous PASS on the path a repeated verify
    actually takes.

    ``cache_per_isolate_results`` synthesises per-isolate entries from an
    ``isolate=None`` run's ``isolate X: PASS`` status lines; those carry no
    ``check_results`` at all, so computing a check-based outcome over one would
    report a genuinely passing isolate as VACUOUS and a failing one as aborted.
    They are skipped here and carry the outcome ``cache_per_isolate_results``
    built for them, which knows the isolate's verdict directly. Leaving them to
    the default outcome instead reported a failing isolate as ERROR --
    ``fix_environment`` when the model is what is wrong.

    Args:
        result: The dict the handler is about to return.
        isolate: The run's ``isolate=`` argument, if any.

    Returns:
        The same dict, for use in a return expression.
    """
    if "check_results" in result:
        result["outcome"] = _outcome.compute_verify_outcome(result, isolate)
    return result


def register_verification_tools(mcp: Any, ctx: Any) -> None:
    """Register verification-related MCP tools."""
    _verify_cache, _verify_cache_lock, _verify_in_flight = create_cache()

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_verify(
        relative_path: str,
        isolate: str | None = None,
        use_cache: bool = False,
        compact: bool = True,
        scope: str = "",
        timeout: float = 120.0,
    ) -> dict:
        """Runs ivy_check on an Ivy file to verify formal properties.

        Returns: {success: bool, diagnostics: [{file, line, severity, message}], check_results, cached: bool, duration_seconds, warnings: [str] when the run could not be journalled}

        Run ivy_compile first to catch compilation errors. For fast structural lint, use ivy_diagnostics mode=structural.

        IMPORTANT: verification takes 30s-10min depending on model complexity. Use compact=True (default) to reduce output size.

        Args:
            relative_path: Relative path to the .ivy file to check.
            isolate: Optional isolate name to check in isolation.
            use_cache: When True, return cached result if available.
            compact: When True (default), strip raw_output to reduce context
                window usage. Both the structured counterexample and its
                formatted counterexample_trace summary are kept.
            scope: Optional test scope name.  When set and the workspace
                context has a matching scope, the scope name is included in
                the result summary.  Empty string (default) = no scoping.
            timeout: Maximum seconds to wait for ivy_check (default 120).
                Complex models with many isolates may need longer timeouts.
        """
        if not shutil.which("ivy_check"):
            return error_response(
                "ivy_check CLI not found on PATH. "
                "This tool requires the Ivy compiler, typically available "
                "inside Docker containers built by PANTHER."
            )
        logger.debug(
            "[ivy_verify] workspace=%s, args=%r",
            ctx.root,
            {
                "relative_path": relative_path,
                "isolate": isolate,
                "use_cache": use_cache,
                "scope": scope,
            },
        )

        _resolved_scope = resolve_scope(ctx, scope, "ivy_verify")

        with trace_tool(
            "ivy_verify",
            {
                "relative_path": relative_path,
                "isolate": isolate,
                "use_cache": use_cache,
                "scope": scope,
            },
        ) as _tt:
            abs_path, err = validated_path_or_error(ctx, relative_path)
            if err:
                _tt[0] = err
                return err
            assert abs_path is not None
            if not os.path.isfile(abs_path):
                _tt[0] = error_response(f"File not found: {relative_path}")
                return _tt[0]

            if isolate:
                try:
                    _validate_ivy_param(isolate)
                except ValueError as exc:
                    _tt[0] = error_response(str(exc))
                    return _tt[0]

            cache_key = (abs_path, isolate)

            # Phase 1: Acquire lock, check cache / in-flight
            async with _verify_cache_lock:
                if use_cache and cache_key in _verify_cache:
                    entry = _verify_cache[cache_key]
                    if cache_is_fresh(entry, abs_path):
                        cached_result = dict(entry.result)
                        cached_result["cached"] = True
                        _tt[0] = _with_verify_outcome(cached_result, isolate)
                        return _tt[0]
                    else:
                        # Stale — remove from cache
                        del _verify_cache[cache_key]

                # In-flight dedup: ALWAYS check, regardless of use_cache.
                # Prevents spawning duplicate ivy_check for the same
                # (file, isolate) pair.  use_cache=False callers still
                # get a fresh run — just sequentially, not concurrently.
                if cache_key in _verify_in_flight:
                    need_wait = True
                else:
                    _verify_in_flight.add(cache_key)
                    need_wait = False

            # If another coroutine owns this key, wait for it to finish
            if need_wait:
                for _ in range(600):  # up to ~60s
                    await asyncio.sleep(0.1)
                    async with _verify_cache_lock:
                        if cache_key not in _verify_in_flight:
                            # Previous run finished.  If caching, try its result.
                            if use_cache and cache_key in _verify_cache:
                                entry = _verify_cache[cache_key]
                                if cache_is_fresh(entry, abs_path):
                                    cached_result = dict(entry.result)
                                    cached_result["cached"] = True
                                    _tt[0] = _with_verify_outcome(
                                        cached_result, isolate
                                    )
                                    return _tt[0]
                            # use_cache=False or cache miss — claim slot for fresh run
                            _verify_in_flight.add(cache_key)
                            break
                else:
                    # Timeout waiting — proceed with own run
                    async with _verify_cache_lock:
                        _verify_in_flight.add(cache_key)

            # Hash before the run, not after it. ivy_check can take ten
            # minutes; a file edited while it runs would otherwise be recorded
            # under the digest of its *new* bytes carrying the *old* verdict,
            # and nothing downstream could detect that. Taken here, such an
            # edit shows up as a mismatch and forces a re-verification.
            content_sha = content_sha_for(abs_path)

            # Phase 2: Run subprocess WITHOUT holding lock
            try:
                result = await shared_ivy_check(
                    filepath=abs_path,
                    workspace_root=ctx.root,
                    isolate=isolate,
                    staging_dir=ctx.staging_dir,
                    resolver=ctx.include_resolver,
                    timeout=timeout,
                )

                if not result.get("success", True):
                    from ivy_lsp.infra.utils.counterexample_parser import (
                        parse_counterexample,
                    )

                    raw = result.get("raw_output", "")
                    cex = parse_counterexample(raw)
                    if cex is not None:
                        result["counterexample"] = cex
                        from ivy_lsp.infra.utils.counterexample_formatter import (
                            format_counterexample,
                        )

                        result["counterexample_trace"] = format_counterexample(cex)

                result["cached"] = False

                # Phase 3: Write to cache under lock
                include_mtimes = get_include_mtimes(abs_path, ctx.include_resolver)
                async with _verify_cache_lock:
                    _verify_cache[cache_key] = CacheEntry(
                        result=dict(result),
                        file_mtime=get_file_mtime(abs_path),
                        include_mtimes=include_mtimes,
                        content_sha=content_sha,
                    )
                    evict_oldest(_verify_cache)

                    if isolate is None:
                        raw_output = result.get("raw_output", "")
                        cache_per_isolate_results(
                            _verify_cache,
                            abs_path,
                            raw_output,
                            result,
                            include_mtimes=include_mtimes,
                            content_sha=content_sha,
                        )

                    _verify_in_flight.discard(cache_key)
            except Exception:
                async with _verify_cache_lock:
                    _verify_in_flight.discard(cache_key)
                raise

            # Strip verbose fields in compact mode. The structured
            # counterexample stays: it is the machine-addressable form
            # (assertion, assertion_line, per-step assignments) callers need to
            # locate a failure, and it is bounded in size unlike raw_output.
            if compact:
                result.pop("raw_output", None)

            # Trim raw output regardless of compact mode
            from ivy_lsp.infra.config import get_config

            max_raw = get_config().max_raw_output_length
            if max_raw > 0 and "raw_output" in result:
                raw = result["raw_output"]
                if len(raw) > max_raw:
                    result["raw_output"] = (
                        raw[:max_raw] + f"\n... [truncated at {max_raw} chars,"
                        " full output in /tmp/ivy-lsp-latest.log]"
                    )

            inject_scope_metadata(result, scope, _resolved_scope)

            from ivy_lsp.mcp.tools.verify_journal import journal_verify_result

            journal_warnings = journal_verify_result(
                ctx, relative_path, isolate, result
            )
            if journal_warnings:
                result.setdefault("warnings", []).extend(journal_warnings)

            _tt[0] = _with_verify_outcome(result, isolate)
            return _tt[0]

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_compile(
        relative_path: str,
        target: str = "test",
        isolate: str | None = None,
        scope: str = "",
    ) -> dict:
        """Compiles an Ivy file to a test executable using ivyc. Runs inside Docker when configured, falls back to native.

        Returns: {success: bool, diagnostics: [{file, line, severity, message}], executable_path — path to compiled binary}

        Run before ivy_iut_test. For property checking without compilation, use ivy_verify instead.

        IMPORTANT: compilation takes 1-6 minutes. Use ivy_diagnostics mode=structural for fast lint.

        Args:
            relative_path: Relative path to the .ivy file to compile.
            target: Compilation target (default: "test").
            isolate: Optional isolate name to compile in isolation.
            scope: Optional test scope name.  When set and the workspace
                context has a matching scope, the scope name is included in
                the result summary.  Empty string (default) = no scoping.
        """
        if not shutil.which("ivyc") and ctx.executor is None:
            return error_response(
                "ivyc CLI not found on PATH and no Docker image configured. "
                "This tool requires the Ivy compiler, typically available "
                "inside Docker containers built by PANTHER."
            )
        logger.debug(
            "[ivy_compile] workspace=%s, args=%r",
            ctx.root,
            {
                "relative_path": relative_path,
                "target": target,
                "isolate": isolate,
                "scope": scope,
            },
        )

        _resolved_scope = resolve_scope(ctx, scope, "ivy_compile")
        with trace_tool(
            "ivy_compile",
            {"relative_path": relative_path, "target": target, "isolate": isolate},
        ) as _tt:
            abs_path, err = validated_path_or_error(ctx, relative_path)
            if err:
                _tt[0] = err
                return err
            assert abs_path is not None
            if not os.path.isfile(abs_path):
                _tt[0] = error_response(f"File not found: {relative_path}")
                return _tt[0]

            try:
                _validate_ivy_param(target)
                if isolate:
                    _validate_ivy_param(isolate)
            except ValueError as exc:
                _tt[0] = error_response(str(exc))
                return _tt[0]

            t0 = time.monotonic()
            _docker_fallback_reason: str | None = None

            if ctx.executor is not None and ctx.base_path is not None:
                try:
                    from pathlib import Path as P

                    from panther_ivy.api.compiler import (  # type: ignore[import-not-found]
                        generate_compile_commands,
                    )

                    compile_result = generate_compile_commands(
                        ivy_file=P(abs_path),
                        base_path=ctx.base_path,
                    )

                    start = time.monotonic()
                    loop = asyncio.get_running_loop()
                    setup_result = await loop.run_in_executor(
                        ctx.tool_executor,
                        lambda: ctx.executor.execute(
                            compile_result.setup_commands,
                            workspace_root=ctx.root,
                            timeout=30,
                        ),
                    )
                    if (
                        hasattr(setup_result, "exit_code")
                        and setup_result.exit_code != 0
                    ):
                        setup_fail = {
                            "success": False,
                            "message": f"Docker setup failed (exit {setup_result.exit_code})",
                            "raw_output": getattr(setup_result, "stderr", ""),
                            "duration_seconds": round(time.monotonic() - t0, 2),
                        }
                        _tt[0] = setup_fail
                        return _tt[0]
                    exec_result = await loop.run_in_executor(
                        ctx.tool_executor,
                        lambda: ctx.executor.execute(
                            compile_result.compile_commands,
                            workspace_root=ctx.root,
                            timeout=300,
                        ),
                    )
                    duration = time.monotonic() - start

                    raw_output = (
                        exec_result.stderr + "\n" + exec_result.stdout
                    ).strip()
                    diagnostics = parse_ivy_output(raw_output)
                    compile_result_dict = {
                        "success": exec_result.exit_code == 0
                        and not any(d["severity"] == "error" for d in diagnostics),
                        "diagnostics": diagnostics,
                        "diagnostic_count": len(diagnostics),
                        "error_summary": extract_error_summary(raw_output, diagnostics),
                        "raw_output": raw_output,
                        "target": exec_result.target,
                        "duration_seconds": round(duration, 2),
                    }
                    inject_scope_metadata(compile_result_dict, scope, _resolved_scope)
                    _tt[0] = compile_result_dict
                    return _tt[0]
                except ImportError:
                    logger.debug(
                        "panther_ivy.api not available; falling back to direct subprocess"
                    )
                except (ConnectionError, OSError, RuntimeError) as exc:
                    logger.error(
                        "Docker compile failed unexpectedly: %s",
                        exc,
                        exc_info=True,
                    )
                    _docker_fallback_reason = str(exc)

            result = await shared_ivy_compile(
                filepath=abs_path,
                workspace_root=ctx.root,
                target=target,
                isolate=isolate,
                staging_dir=ctx.staging_dir,
                resolver=ctx.include_resolver,
            )

            if _docker_fallback_reason:
                result["fallback"] = "subprocess"
                result["fallback_reason"] = _docker_fallback_reason

            inject_scope_metadata(result, scope, _resolved_scope)

            _tt[0] = result
            return _tt[0]

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_model_info(
        relative_path: str,
        isolate: str | None = None,
    ) -> dict:
        """Displays the structure of an Ivy model using ivy_show.

        Returns: {isolates: [{name, actions[], state_vars[]}], includes[], exports[]}

        Use to inspect model structure before ivy_verify or ivy_compile.

        Args:
            relative_path: Relative path to the .ivy file to inspect.
            isolate: Optional isolate name for a specific isolate.
        """
        if not shutil.which("ivy_show"):
            return error_response(
                "ivy_show CLI not found on PATH. "
                "This tool requires the Ivy compiler, which is typically "
                "available inside Docker containers built by PANTHER. "
                "Run 'panther run' with a config to build the Docker environment first."
            )
        logger.debug(
            "[ivy_model_info] workspace=%s, args=%r",
            ctx.root,
            {"relative_path": relative_path, "isolate": isolate},
        )
        with trace_tool(
            "ivy_model_info", {"relative_path": relative_path, "isolate": isolate}
        ) as _tt:
            abs_path, err = validated_path_or_error(ctx, relative_path)
            if err:
                _tt[0] = err
                return err
            assert abs_path is not None
            if not os.path.isfile(abs_path):
                _tt[0] = error_response(f"File not found: {relative_path}")
                return _tt[0]

            if isolate:
                try:
                    _validate_ivy_param(isolate)
                except ValueError as exc:
                    _tt[0] = error_response(str(exc))
                    return _tt[0]

            # Auto-redirect: if no isolate specified, try finding a test
            # entry point that includes this file so ivy_show has context.
            effective_path = abs_path
            if not isolate:
                try:
                    graph = await ctx.get_req_graph()
                    if graph is not None and hasattr(graph, "get_tests_for_file"):
                        tests = sorted(graph.get_tests_for_file(abs_path))
                        if tests:
                            effective_path = tests[0]
                            logger.debug(
                                "[ivy_model_info] auto-redirected %s → %s",
                                os.path.basename(abs_path),
                                os.path.basename(effective_path),
                            )
                except Exception:
                    pass

            # When no isolate is specified, disable cone-of-influence
            # to match ivyc behavior.  ivy_show (unlike ivy_check) does
            # not iterate over isolates itself, so it fails with
            # "no isolate specified on command line" when the compiled
            # module contains isolates and coi is enabled.
            result = await shared_ivy_show(
                filepath=effective_path,
                workspace_root=ctx.root,
                isolate=isolate,
                staging_dir=ctx.staging_dir,
                resolver=ctx.include_resolver,
                coi=bool(isolate),
            )

            # If redirected, note the original file in the result
            if effective_path != abs_path:
                result["redirected_from"] = relative_path
                result["redirected_to"] = os.path.relpath(effective_path, ctx.root)

            _tt[0] = result
            return _tt[0]

    from ivy_lsp.mcp.tools.diagnostics_tool import register_diagnostic_tools

    def _cache_summary() -> dict:
        return get_cache_summary(_verify_cache)

    ctx.get_verify_cache_summary = _cache_summary
    register_diagnostic_tools(mcp, ctx, _cache_summary)
