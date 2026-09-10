"""MCP tool modules for ivy-lsp.

Each sub-module registers a logical group of ``@mcp.tool()`` handlers.
``register_all_tools()`` is the single entry-point called by
``mcp_server.start_mcp()``.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import time
import types
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Any

import anyio
from mcp.types import CallToolResult, TextContent  # type: ignore[import-not-found]

from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tool_budgets import DEFAULT_TIMEOUT, TOOL_TIMEOUTS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-tool timeout configuration (seconds)
# ---------------------------------------------------------------------------

# The table itself lives in ivy_lsp.mcp.tool_budgets so the stdio bridge --
# the outermost timeout layer -- can read the same numbers without importing
# the whole tool registry.
_TOOL_TIMEOUTS = TOOL_TIMEOUTS
_DEFAULT_TIMEOUT = DEFAULT_TIMEOUT

# ---------------------------------------------------------------------------
# Per-tool metadata (cost, category, model dependency)
# `local_only`: skip sidecar delegation — tool runs faster locally than via HTTP round-trip.
# ---------------------------------------------------------------------------

_TOOL_METADATA: dict[str, dict[str, Any]] = {
    "ivy_verify": {
        "cost": "high",
        "category": "verification",
        "needs_model": False,
        "rendering": "hook",
        "tier": "blocking",
    },
    "ivy_assumptions": {
        "cost": "medium",
        "category": "verification",
        "needs_model": False,
        "rendering": "raw",
        "tier": "slow",
    },
    "ivy_compile": {
        "cost": "high",
        "category": "verification",
        "needs_model": False,
        "rendering": "hook",
        "tier": "blocking",
    },
    "ivy_model_info": {
        "cost": "medium",
        "category": "analysis",
        "needs_model": False,
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_diagnostics": {
        "cost": "medium",
        "category": "analysis",
        "needs_model": True,
        "rendering": "hook",
        "tier": "fast",
    },
    "ivy_analysis": {
        "cost": "medium",
        "category": "analysis",
        "needs_model": True,
        "rendering": "raw",
        "tier": "slow",
    },
    "ivy_status": {
        "cost": "low",
        "category": "analysis",
        "needs_model": False,
        "local_only": True,
        "rendering": "raw",
        "tier": "instant",
    },
    "ivy_index": {
        "cost": "high",
        "category": "analysis",
        "needs_model": False,
        "rendering": "raw",
        "tier": "blocking",
    },
    "ivy_coverage": {
        "cost": "high",
        "category": "traceability",
        "needs_model": True,
        "rendering": "hook",
        "tier": "slow",
    },
    "ivy_extract_requirements": {
        "cost": "low",
        "category": "traceability",
        "needs_model": False,
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_manifest": {
        "cost": "medium",
        "category": "traceability",
        "needs_model": False,
        "rendering": "raw",
        "tier": "fast",
    },
    # needs_model is False: ivy_readback reads source, requirement manifests
    # and readbacks.json, never the semantic model. Marking it True would make
    # _check_model_readiness return INCOMPLETE while the model builds, for a
    # tool that would have succeeded.
    "ivy_readback": {
        "cost": "medium",
        "category": "traceability",
        "needs_model": False,
        "rendering": "raw",
        "tier": "fast",
    },
    # needs_model is False despite ivy_search reading the requirement graph:
    # _check_model_readiness gates on ctx.semantic_model, a different object.
    # _build_requirement_graph takes no semantic model -- it *populates* one
    # via populate_semantic_model_fn, which no-ops while the model is None.
    # So the corpus is readable before the model is, and marking this True
    # would return INCOMPLETE for a tool that would have succeeded. The real
    # guard is the handler's own `graph is None` branch.
    "ivy_search": {
        "cost": "low",
        "category": "analysis",
        "needs_model": False,
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_visualize": {
        "cost": "medium",
        "category": "visualization",
        "needs_model": True,
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_patterns": {
        "cost": "medium",
        "category": "patterns",
        "needs_model": False,
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_quality": {
        "cost": "medium",
        "category": "quality",
        "needs_model": True,
        "rendering": "hook",
        "tier": "slow",
    },
    "ivy_propagation": {
        "cost": "medium",
        "category": "propagation",
        "needs_model": True,
        "rendering": "raw",
        "tier": "slow",
    },
    "ivy_rfc": {
        "cost": "low",
        "category": "rfc",
        "needs_model": False,
        "local_only": True,
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_workspace": {
        "cost": "low",
        "category": "workspace",
        "needs_model": False,
        "local_only": True,
        "rendering": "raw",
        "tier": "instant",
    },
    "ivy_workflow_state": {
        "cost": "low",
        "category": "workflow",
        "needs_model": False,
        "local_only": True,
        "rendering": "raw",
        "tier": "instant",
    },
    "ivy_iut_test": {
        "cost": "high",
        "category": "testing",
        "needs_model": False,
        "rendering": "raw",
        "tier": "blocking",
    },
}


_LOCAL_ONLY_TOOLS: frozenset[str] = frozenset(
    name for name, meta in _TOOL_METADATA.items() if meta.get("local_only")
)


def get_tool_metadata(tool_name: str | None = None) -> dict[str, Any]:
    """Return metadata for *tool_name*, or all metadata if *tool_name* is None."""
    if tool_name is not None:
        return dict(_TOOL_METADATA.get(tool_name, {}))
    return {k: dict(v) for k, v in _TOOL_METADATA.items()}


def _model_not_ready_response(tool_name: str) -> dict:
    """Return a structured dict when the semantic model is still building."""
    return {
        "success": False,
        "tool": tool_name,
        "message": (
            "Model is still building (~30s remaining). "
            "Use ivy_diagnostics(mode='structural') for immediate results, "
            "or retry this tool in 30 seconds."
        ),
        "retry_after_seconds": 30,
    }


# ---------------------------------------------------------------------------
# Tool metrics (Phase 7 telemetry will consume these)
# ---------------------------------------------------------------------------


@dataclass
class ToolMetrics:
    """Per-tool call metrics."""

    call_count: int = 0
    total_duration: float = 0.0
    error_count: int = 0
    timeout_count: int = 0


_tool_metrics: dict[str, ToolMetrics] = {}

# Lazily initialised semaphore for concurrency enforcement.
_tool_semaphore: asyncio.Semaphore | None = None


def get_tool_metrics() -> dict[str, ToolMetrics]:
    """Return a shallow copy of per-tool metrics."""
    return dict(_tool_metrics)


def _get_effective_timeout(tool_name: str) -> float:
    """Compute the effective timeout for *tool_name*.

    Resolution order:
    1. Per-tool env override  ``IVY_LSP_TOOL_TIMEOUT_<TOOL_NAME_UPPER>``
    2. Base timeout from ``_TOOL_TIMEOUTS`` (or ``_DEFAULT_TIMEOUT``)
       scaled by ``get_config().tool_timeout_scale``
    """
    # Lazy import to avoid circular dependency (config -> tools -> config).
    from ivy_lsp.infra.config import get_config

    cfg = get_config()

    # 1. Per-tool env var override (unscaled – explicit value wins)
    env_key = f"IVY_LSP_TOOL_TIMEOUT_{tool_name.upper()}"
    env_val = os.environ.get(env_key)
    if env_val is not None:
        try:
            return max(1.0, float(env_val))
        except (ValueError, TypeError):
            pass

    # 2. Base * scale
    base = _TOOL_TIMEOUTS.get(tool_name, _DEFAULT_TIMEOUT)
    return max(1.0, base * cfg.tool_timeout_scale)


def _ensure_semaphore() -> asyncio.Semaphore:
    """Return the module-level semaphore, creating it on first use.

    Must be called from within a running event loop.
    """
    global _tool_semaphore
    if _tool_semaphore is None:
        from ivy_lsp.infra.config import get_config

        _tool_semaphore = asyncio.Semaphore(get_config().max_concurrent_tools)
    return _tool_semaphore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def error_response(message: str) -> dict:
    """Return an error response dict."""
    return {"success": False, "message": message}


# ---------------------------------------------------------------------------
# Markdown formatting layer
# ---------------------------------------------------------------------------

from ivy_lsp.mcp.client import call_sidecar_once, get_sidecar_port


async def _cleanup_sidecar(client: Any) -> None:
    """Background cleanup of a stale sidecar client session.

    Uses ``anyio.CancelScope(shield=True)`` to prevent the cancel scope
    from leaking into the server's task group when the sidecar async
    generator is closed from a different task context (upstream MCP SDK
    bug: github.com/modelcontextprotocol/python-sdk/issues/577).
    """
    try:
        from ivy_lsp.mcp.client import disconnect_sidecar

        with anyio.CancelScope(shield=True):
            await asyncio.wait_for(disconnect_sidecar(client), timeout=3.0)
    except BaseException as exc:
        logger.warning("[SIDECAR-CLEANUP] Cleanup failed (non-fatal): %s", exc)


from ivy_lsp.mcp.tools.formatters import format_error, format_tool_result, has_formatter


def _truncate_if_needed(result_str: str) -> str:
    """Truncate result string if it exceeds the configured max_result_chars."""
    from ivy_lsp.infra.config import get_config

    max_chars = get_config().max_result_chars
    if max_chars > 0 and len(result_str) > max_chars:
        return (
            result_str[:max_chars]
            + "\n\n---\n*Truncated at "
            + str(max_chars)
            + " chars. Use more specific parameters to narrow results.*"
        )
    return result_str


def _error_result(
    data: dict,
    *,
    status: str = _outcome.ERROR,
    reason: str = "internal_error",
) -> CallToolResult:
    """Build a ``CallToolResult`` with ``isError=True`` from an error dict.

    FastMCP's ``convert_result`` passes ``CallToolResult`` through unchanged,
    so ``isError=True`` is preserved all the way to the JSON-RPC response.

    ``structuredContent`` carries the same dict, matching the success envelope.
    Claude Code delivers ``structuredContent`` rather than the rendered text, so
    omitting it here left every decorator-level failure -- timeout, queue
    starvation, cancellation -- with no machine-readable payload at exactly the
    moment a consumer most needs one, while successes carried the full dict.

    The outcome is attached here rather than inferred downstream from
    ``success``, because ``safe_tool``'s own insertion point sits in the success
    branch and never sees these returns. Each caller passes the *status* and
    *reason* its branch knows: a queued-out call and a crashed one are both
    falsy, and only the caller can say which.

    Args:
        data: The error payload. Mutated in place to carry ``outcome`` unless
            it already has one -- a caller that computed a richer verdict keeps
            it.
        status: Contract status for this failure. ERROR is an environment
            fault; INCOMPLETE is a run that reached no verdict.
        reason: A member of ``REASONS_BY_STATUS[status]``. It also decides
            ``partial``, via :func:`~ivy_lsp.mcp.outcome.is_partial` -- the
            status cannot, because a queue_timeout and a run timeout are both
            INCOMPLETE and only the first never started.

    Returns:
        The error envelope, with ``structuredContent`` carrying *data*.
    """
    if "outcome" not in data:
        data["outcome"] = _outcome.make(
            data.get("tool", "unknown"),
            status,
            reason=reason,
            detail=str(data.get("message") or data.get("error") or "unknown error"),
            partial=_outcome.is_partial(reason),
        )
        _outcome.validate(data["outcome"])
    return CallToolResult(
        content=[TextContent(type="text", text=format_error(data))],
        structuredContent=data,
        isError=True,
    )


from ivy_lsp.mcp.client import (  # moved here to avoid circular import
    _cancel_safe_wait_for,
)


def _format_result(tool_name: str, result: object) -> str | object:
    """Post-process a tool result into markdown.

    Handles two cases:
    - ``str``: Parse JSON, then dispatch to the per-tool formatter.
    - ``dict``: Dispatch directly (Phase 2 — tools returning dicts).

    If the result is neither, or parsing fails, return it unchanged.

    Set ``IVY_LSP_RAW_JSON=1`` to disable formatting (useful for tests
    that assert on the raw JSON structure).
    """
    if os.environ.get("IVY_LSP_RAW_JSON"):
        return result
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except (json.JSONDecodeError, TypeError):
            return _truncate_if_needed(result)
        if isinstance(parsed, dict):
            if _is_error_envelope(tool_name, parsed):
                return format_error(parsed)
            return _truncate_if_needed(format_tool_result(tool_name, parsed))
        return _truncate_if_needed(result)
    if isinstance(result, dict):
        if _is_error_envelope(tool_name, result):
            return format_error(result)
        return _truncate_if_needed(format_tool_result(tool_name, result))
    return result


def _is_error_envelope(tool_name: str, data: dict) -> bool:
    """Whether ``data`` is an error to report rather than a result to render.

    ``success: False`` alone conflates two different things, and routing both to
    ``format_error`` made the second one unreachable:

    - an **error envelope** -- "File not found", "Docker setup failed (exit 1)" --
      which carries a human ``message``/``error`` and has no per-tool shape; and
    - a **domain failure** -- a verification that ran to completion and found
      errors -- which carries the tool's full result shape.

    ``_format_ivy_verify`` is written for the second case: it renders
    ``## Verification: FAIL`` and sections for Diagnostics, Error Summary, Failed
    Checks and Counterexample, none of which appear on a pass. All of it was dead
    code, because every failing verify was short-circuited to ``format_error``
    before that formatter ran, and the reader got one line naming no file.

    The discriminator is the payload, not the tool. ``core/verification.py``
    builds a verify result from ``success``/``diagnostics``/``error_summary``/
    ``check_results``/``raw_output`` and sets no ``message``; the error paths set
    one. So a falsy ``success`` with a ``message`` or ``error`` is an envelope,
    and anything else with a real per-tool formatter is a result worth rendering.

    Args:
        tool_name: The MCP tool that produced ``data``.
        data: The result dict.

    Returns:
        True when ``format_error`` is the right renderer.
    """
    if data.get("success", True):
        return False
    if data.get("message") or data.get("error"):
        return True
    # No per-tool formatter means nothing richer to fall back on; keep the
    # pre-existing behaviour rather than dropping the failure into _format_generic.
    return not has_formatter(tool_name, data)


def _summarize_for_log(value: Any, max_len: int = 240) -> Any:
    """Return a compact, JSON-safe summary for observability logs."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, str) and len(value) > max_len:
            return value[:max_len] + "..."
        return value

    if isinstance(value, dict):
        summary: dict[str, Any] = {}
        for idx, (key, item) in enumerate(value.items()):
            if idx >= 8:
                summary["..."] = f"{len(value)} keys"
                break
            summary[str(key)] = _summarize_for_log(item, max_len=max_len)
        return summary

    if isinstance(value, (list, tuple, set)):
        seq = list(islice(value, 8))
        compact = [_summarize_for_log(item, max_len=max_len) for item in seq]
        if len(value) > len(seq):
            compact.append(f"... ({len(value)} total)")
        return compact

    rendered = repr(value)
    if len(rendered) > max_len:
        rendered = rendered[:max_len] + "..."
    return rendered


# ---------------------------------------------------------------------------
# safe_tool helpers – extracted phases for readability and testability
# ---------------------------------------------------------------------------


async def _try_sidecar_delegation(tool_name: str, kwargs: dict) -> Any | None:
    """Delegate a tool call to the sidecar process if available.

    Returns the sidecar result on success, or ``None`` to fall through
    to local execution.
    """
    if tool_name in _LOCAL_ONLY_TOOLS:
        logger.debug("[TOOL-ROUTE] %s -> local (local_only)", tool_name)
        return None
    port = get_sidecar_port()
    if port is None:
        logger.debug("[TOOL-ROUTE] %s -> local (no sidecar)", tool_name)
        return None
    from ivy_lsp.infra.config import get_config as _get_cfg

    # The delegation budget has to cover the tool's own execution, not just the
    # handshake -- _cancel_safe_wait_for wraps session.call_tool itself. A flat
    # 8s is shorter than every blocking tool's budget (ivy_verify: 900s), so the
    # wait always expired, the caller fell through to local execution, and the
    # sidecar's already-running call was orphaned: every delegated verify ran
    # twice, at full cost, and the delegation saved nothing. The configured
    # value is a floor for fast tools, never a cap on slow ones.
    sidecar_timeout = max(
        _get_cfg().sidecar_delegation_timeout, _get_effective_timeout(tool_name)
    )
    logger.debug(
        "[TOOL-ROUTE] %s -> sidecar (port %s, timeout=%.1fs)",
        tool_name,
        port,
        sidecar_timeout,
    )
    result = await call_sidecar_once(port, tool_name, kwargs, sidecar_timeout)
    if result is not None:
        return result
    logger.debug("[TOOL-ROUTE] %s -> local (sidecar fallback)", tool_name)
    return None


def _check_model_readiness(ctx: Any, tool_name: str) -> dict | None:
    """Return an early-exit error if the tool needs a model that isn't ready.

    Returns ``None`` when the tool can proceed.
    """
    meta = _TOOL_METADATA.get(tool_name, {})
    if not meta.get("needs_model"):
        return None
    if ctx is None or not hasattr(ctx, "semantic_model"):
        return None
    if ctx.semantic_model is None:
        status = ctx.get_model_status()
        if status.get("state") in ("pending", "building"):
            logger.info(
                "[TOOL-SKIP] %s: model not ready (state=%s)",
                tool_name,
                status.get("state"),
            )
            # The model is building, and the response says so: "retry this
            # tool in 30 seconds". Waiting is the action, so this is
            # INCOMPLETE, not an environment fault to go repair. ERROR belongs
            # to a build that already failed -- see model_unavailable_response.
            return _error_result(
                _model_not_ready_response(tool_name),
                status=_outcome.INCOMPLETE,
                reason="still_computing",
            )
    return None


# ---------------------------------------------------------------------------
# safe_tool – the single decorator applied to every MCP tool handler
# ---------------------------------------------------------------------------


def safe_tool(_fn=None, *, ctx=None):
    """Decorator that adds timeout, concurrency, metrics, crash safety, and context injection.

    Supports both ``@safe_tool`` (bare) and ``@safe_tool(ctx=ctx)`` (factory).

    Applied to every MCP tool handler.  Responsibilities:

    1. Acquires a concurrency semaphore (lazy-init from config).
    2. Enforces a per-tool timeout via ``asyncio.wait_for``.
    3. Records call metrics (count, duration, errors, timeouts).
    4. Catches unhandled exceptions and returns a JSON error instead of
       crashing the sidecar process.
    5. Injects workspace context metadata into dict results before formatting
       (when *ctx* is provided).

    The wrapper is rebuilt with the original function's ``__globals__`` so
    that FastMCP can resolve ``ForwardRef`` type annotations (``Literal``,
    etc.) that result from ``from __future__ import annotations``.
    """

    def _decorator(fn):
        @functools.wraps(fn)
        async def _wrapper(*args, **kwargs):
            tool_name = fn.__name__
            base_timeout = _get_effective_timeout(tool_name)
            # Extend decorator timeout when user supplies a higher timeout param
            user_timeout = kwargs.get("timeout")
            if user_timeout is not None and isinstance(user_timeout, (int, float)):
                timeout = max(base_timeout, float(user_timeout) + 30.0)
            else:
                timeout = base_timeout

            # --- Sidecar delegation ---
            sidecar_result = await _try_sidecar_delegation(tool_name, kwargs)
            if sidecar_result is not None:
                return sidecar_result

            # --- Model readiness pre-check ---
            from ivy_lsp.infra.config import get_config
            from ivy_lsp.infra.observability import get_session_logger

            model_err = _check_model_readiness(ctx, tool_name)
            if model_err is not None:
                return model_err

            sem = _ensure_semaphore()
            cfg = get_config()
            call_id = (
                f"{tool_name}-{int(time.time() * 1000)}-{id(asyncio.current_task())}"
            )
            logger_session = get_session_logger()

            arg_summary = [_summarize_for_log(arg) for arg in list(args)[:4]]
            kw_summary = {k: _summarize_for_log(v) for k, v in list(kwargs.items())[:8]}

            # Ensure per-tool metrics bucket exists.
            if tool_name not in _tool_metrics:
                _tool_metrics[tool_name] = ToolMetrics()
            metrics = _tool_metrics[tool_name]

            start = time.monotonic()
            try:
                if cfg.debug_log:
                    logger.debug(
                        "[TOOL-START] %s call_id=%s timeout=%.1fs",
                        tool_name,
                        call_id,
                        timeout,
                    )
                    logger_session.log_event(
                        channel="mcp",
                        event_type="call_start",
                        name=tool_name,
                        status="started",
                        payload={"args": arg_summary, "kwargs": kw_summary},
                        call_id=call_id,
                    )

                sem_timeout = timeout * 0.5
                try:
                    await asyncio.wait_for(sem.acquire(), timeout=sem_timeout)
                except asyncio.TimeoutError:
                    metrics.timeout_count += 1
                    metrics.error_count += 1
                    logger.error(
                        "MCP tool %s timed out waiting for concurrency slot (%.1fs)",
                        tool_name,
                        sem_timeout,
                    )
                    return _error_result(
                        {
                            "success": False,
                            "message": f"Tool queued too long (>{sem_timeout:.0f}s). Other tools may be stuck.",
                            "timeout": True,
                            "tool": tool_name,
                        },
                        status=_outcome.INCOMPLETE,
                        reason="queue_timeout",
                    )
                try:
                    result = await _cancel_safe_wait_for(
                        fn(*args, **kwargs), timeout=timeout
                    )
                finally:
                    sem.release()

                # Inject workspace context metadata into dict results
                raw_dict = None
                if ctx is not None and isinstance(result, dict):
                    _ctx_meta = ctx.build_context_metadata()
                    # Enrich with mirror info if handler provided scope
                    scope_role = result.get("scope_role")
                    if scope_role:
                        _ctx_meta["ivy_role"] = scope_role
                        _ctx_meta["tests_role"] = {
                            "client": "server",
                            "server": "client",
                            "mim": "network",
                        }.get(scope_role, "unknown")
                    scope_name = result.get("scope")
                    if scope_name:
                        _ctx_meta["mirror"] = scope_name
                    # Propagate closure size from handler result
                    closure_size = result.get("include_closure_size")
                    if closure_size is not None:
                        _ctx_meta["closure_size"] = closure_size
                    if _ctx_meta:
                        result["_context"] = _ctx_meta
                    raw_dict = result  # Capture before formatting
                elif isinstance(result, dict):
                    raw_dict = result

                result = _format_result(tool_name, result)

                if cfg.debug_log:
                    elapsed_ms = (time.monotonic() - start) * 1000
                    logger.debug(
                        "[TOOL-END] %s call_id=%s duration_ms=%.0f",
                        tool_name,
                        call_id,
                        elapsed_ms,
                    )
                    logger_session.log_event(
                        channel="mcp",
                        event_type="call_end",
                        name=tool_name,
                        status="ok",
                        duration_ms=elapsed_ms,
                        payload={
                            "result_type": type(result).__name__,
                            "result": _summarize_for_log(result),
                        },
                        call_id=call_id,
                    )

                # Return CallToolResult with both formatted content AND
                # structuredContent so Claude Code can display the output.
                if raw_dict is not None and isinstance(result, str):
                    # One insertion point covers every tool that returns a
                    # dict, including the ones with no dedicated formatter. A
                    # handler that already computed a richer outcome keeps it.
                    if "outcome" not in raw_dict:
                        raw_dict["outcome"] = _outcome.default_outcome(
                            tool_name, raw_dict
                        )
                    return CallToolResult(
                        content=[TextContent(type="text", text=result)],
                        structuredContent=raw_dict,
                        isError=False,
                    )
                return result
            except asyncio.CancelledError:
                # User cancelled the tool call (MCP -32001).
                # Catch here so CancelledError doesn't propagate up to
                # the MCP transport and crash the server.
                elapsed = time.monotonic() - start
                metrics.error_count += 1
                logger.info(
                    "MCP tool %s cancelled by user after %.1fs",
                    tool_name,
                    elapsed,
                )
                if cfg.debug_log:
                    logger_session.log_event(
                        channel="mcp",
                        event_type="call_end",
                        name=tool_name,
                        status="cancelled",
                        duration_ms=elapsed * 1000,
                        call_id=call_id,
                    )
                return _error_result(
                    {
                        "success": False,
                        "message": f"Tool {tool_name} was cancelled.",
                        "cancelled": True,
                        "tool": tool_name,
                    },
                    status=_outcome.INCOMPLETE,
                    reason="cancelled",
                )
            except asyncio.TimeoutError:
                elapsed = time.monotonic() - start
                metrics.timeout_count += 1
                metrics.error_count += 1
                logger.error(
                    "MCP tool %s timed out after %.1fs (limit %.0fs)",
                    tool_name,
                    elapsed,
                    timeout,
                )
                if cfg.debug_log:
                    logger_session.log_event(
                        channel="mcp",
                        event_type="call_end",
                        name=tool_name,
                        status="timeout",
                        duration_ms=elapsed * 1000,
                        payload={"timeout_s": timeout},
                        call_id=call_id,
                    )
                return _error_result(
                    {
                        "success": False,
                        "message": f"Tool timed out after {timeout:.0f}s",
                        "timeout": True,
                        "tool": tool_name,
                    },
                    status=_outcome.INCOMPLETE,
                    reason="timeout",
                )
            except RuntimeError as exc:
                # Defensive catch for anyio cancel-scope mismatches (mcp SDK bug).
                # Return a graceful error instead of crashing the MCP server.
                if "cancel scope" in str(exc).lower():
                    metrics.error_count += 1
                    logger.warning(
                        "MCP cancel scope error in %s (anyio bug): %s",
                        tool_name,
                        exc,
                    )
                    return _error_result(
                        {
                            "success": False,
                            "message": f"Internal concurrency error in {tool_name}. Please retry.",
                            "tool": tool_name,
                        },
                        status=_outcome.INCOMPLETE,
                        reason="aborted",
                    )
                raise  # re-raise non-cancel-scope RuntimeErrors
            except Exception as exc:
                metrics.error_count += 1
                logger.error(
                    "Unhandled exception in MCP tool %s: %s",
                    tool_name,
                    exc,
                    exc_info=True,
                )
                if cfg.debug_log:
                    logger_session.log_event(
                        channel="mcp",
                        event_type="call_end",
                        name=tool_name,
                        status="error",
                        duration_ms=(time.monotonic() - start) * 1000,
                        payload={
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                        },
                        call_id=call_id,
                    )
                return _error_result(
                    {
                        "success": False,
                        "message": f"Internal error in {tool_name}: {exc}",
                        "tool": tool_name,
                    },
                    status=_outcome.ERROR,
                    reason="internal_error",
                )
            finally:
                elapsed = time.monotonic() - start
                metrics.call_count += 1
                metrics.total_duration += elapsed

        # FastMCP resolves ForwardRef type annotations using func.__globals__.
        # The wrapper lives in tools/__init__.py whose globals lack Literal and
        # other imports from tool modules.  Rebuild the wrapper with fn's
        # __globals__ — all names the wrapper body references (logger,
        # error_response, _get_effective_timeout, _ensure_semaphore,
        # _tool_metrics, ToolMetrics, asyncio, time) are also available there
        # via each tool module's own imports *or* via closure.  We inject the
        # missing names into fn's globals so the rebuilt function can find them.
        _injected_names = {
            "logger": logger,
            "error_response": error_response,
            "_get_effective_timeout": _get_effective_timeout,
            "_ensure_semaphore": _ensure_semaphore,
            "_tool_metrics": _tool_metrics,
            "ToolMetrics": ToolMetrics,
            "asyncio": asyncio,
            "time": time,
            "format_error": format_error,
            "format_tool_result": format_tool_result,
            "_format_result": _format_result,
            "_truncate_if_needed": _truncate_if_needed,
            "_summarize_for_log": _summarize_for_log,
            "call_sidecar_once": call_sidecar_once,
            "get_sidecar_port": get_sidecar_port,
            "_error_result": _error_result,
            "_cancel_safe_wait_for": _cancel_safe_wait_for,
            "_TOOL_METADATA": _TOOL_METADATA,
            "_model_not_ready_response": _model_not_ready_response,
            "_try_sidecar_delegation": _try_sidecar_delegation,
            "_check_model_readiness": _check_model_readiness,
            "json": json,
            "CallToolResult": CallToolResult,
            "TextContent": TextContent,
            "_outcome": _outcome,
        }
        patched_globals = {**fn.__globals__, **_injected_names}

        wrapper = types.FunctionType(
            _wrapper.__code__,  # type: ignore[attr-defined]
            patched_globals,
            _wrapper.__name__,  # type: ignore[attr-defined]
            _wrapper.__defaults__,  # type: ignore[attr-defined]
            _wrapper.__closure__,  # type: ignore[attr-defined]
        )
        functools.update_wrapper(wrapper, fn)
        return wrapper

    if _fn is not None:
        return _decorator(_fn)
    return _decorator


def inject_scope_metadata(
    result: dict, scope: str, resolved_scope: object | None
) -> None:
    """Inject scope, role, and closure size into a tool result dict.

    Call from tool handlers after resolving a test scope.  No-op when
    *resolved_scope* is ``None``.
    """
    if resolved_scope is None:
        return
    result["scope"] = scope
    result["scope_role"] = getattr(resolved_scope, "tester_role", "unknown")
    closure = getattr(resolved_scope, "include_closure", ())
    result["include_closure_size"] = len(closure)


def inject_dispatch_key(result: Any, value: str, key: str = "mode") -> Any:
    """Inject the dispatch key (mode/view/action) into a consolidated-tool result.

    The formatter registry routes by result[key], so every dispatch branch
    must stamp the value before the result is serialized or rendered.
    """
    if isinstance(result, dict):
        result[key] = value
    return result


from ivy_lsp.mcp.tools.analysis import register_analysis_tools
from ivy_lsp.mcp.tools.assumptions import register_assumption_tools
from ivy_lsp.mcp.tools.iut_testing import register_iut_testing_tools
from ivy_lsp.mcp.tools.patterns import register_pattern_tools
from ivy_lsp.mcp.tools.propagation import register_propagation_tools
from ivy_lsp.mcp.tools.quality import register_quality_tools
from ivy_lsp.mcp.tools.readback import register_readback_tools
from ivy_lsp.mcp.tools.rfc_tools import register_rfc_tools
from ivy_lsp.mcp.tools.search import register_search_tools
from ivy_lsp.mcp.tools.traceability import register_traceability_tools
from ivy_lsp.mcp.tools.verification import register_verification_tools
from ivy_lsp.mcp.tools.visualization import register_visualization_tools
from ivy_lsp.mcp.tools.workflow_state import register_workflow_state_tools
from ivy_lsp.mcp.tools.workspace import register_workspace_tools

if TYPE_CHECKING:
    from ivy_lsp.mcp.context import ToolContext


def register_all_tools(mcp: Any, ctx: ToolContext) -> None:
    """Register every MCP tool group on *mcp* using shared *ctx*."""
    register_verification_tools(mcp, ctx)
    register_analysis_tools(mcp, ctx)
    register_traceability_tools(mcp, ctx)
    register_readback_tools(mcp, ctx)
    register_search_tools(mcp, ctx)
    register_visualization_tools(mcp, ctx)
    register_pattern_tools(mcp, ctx)
    register_quality_tools(mcp, ctx)
    register_workspace_tools(mcp, ctx)
    register_propagation_tools(mcp, ctx)
    register_iut_testing_tools(mcp, ctx)
    register_workflow_state_tools(mcp, ctx)
    register_rfc_tools(mcp, ctx)
    register_assumption_tools(mcp, ctx)


__all__ = [
    "ToolMetrics",
    "error_response",
    "get_tool_metadata",
    "get_tool_metrics",
    "inject_dispatch_key",
    "inject_scope_metadata",
    "register_all_tools",
    "register_assumption_tools",
    "register_workspace_tools",
    "safe_tool",
]
