"""MCP tool modules for ivy-lsp.

Each sub-module registers a logical group of ``@mcp.tool()`` handlers.
``register_all_tools()`` is the single entry-point called by
``mcp_server.start_mcp()``.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import inspect
import json
import logging
import math
import threading
import time
import types
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Any, Callable

import anyio

# A REAL import, deliberately not under TYPE_CHECKING like this module's other
# imports. FastMCP finds the context parameter with ``get_type_hints``, and
# every module here uses ``from __future__ import annotations`` -- so a
# TYPE_CHECKING-only ``Context`` makes that call raise, the parameter goes
# unrecognised, and registration then fails at import with
# ``PydanticUserError: ivy_verifyArguments is not fully defined``.
from mcp.server.fastmcp import Context  # type: ignore[import-not-found]
from mcp.types import CallToolResult, TextContent  # type: ignore[import-not-found]

from ivy_lsp.mcp import outcome as _outcome

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Client tool-description budget
# ---------------------------------------------------------------------------

# Facts about the MCP client (Claude Code), measured from its truncation log
# on connect, not tunables -- so they live here as code constants rather than
# in the configuration (whose ``tool_timeouts`` map holds the per-tool
# timeouts, defaulting to ivy_lsp.mcp.tool_budgets). CLIENT_DESCRIPTION_LIMIT
# is the client's hard cutoff for a tool's `description`; DESCRIPTION_BUDGET is
# the ceiling this project enforces, leaving headroom below the client's own
# limit.
CLIENT_DESCRIPTION_LIMIT = 2048
DESCRIPTION_BUDGET = 1900

# ---------------------------------------------------------------------------
# Per-tool metadata (cost, category, rendering, tier)
# `local_only`: skip sidecar delegation — tool runs faster locally than via HTTP round-trip.
# `install_gate`: what an Ivy install mismatch does to the tool (see
# _check_ivy_install) -- "refuse" or "warn"; absent means no effect.
# ---------------------------------------------------------------------------

_TOOL_METADATA: dict[str, dict[str, Any]] = {
    "ivy_verify": {
        "cost": "high",
        "category": "verification",
        "rendering": "hook",
        "tier": "blocking",
        "install_gate": "refuse",
    },
    "ivy_assumptions": {
        "cost": "medium",
        "category": "verification",
        # The MCP process compiles it through its own compile manager, and a
        # Language Server's sidecar through one it builds for itself; never
        # through the Language Server's own.
        "local_only": True,
        "rendering": "raw",
        "tier": "slow",
        "install_gate": "refuse",
    },
    "ivy_compile": {
        "cost": "high",
        "category": "verification",
        "rendering": "hook",
        "tier": "blocking",
        "install_gate": "refuse",
    },
    "ivy_model_info": {
        "cost": "medium",
        "category": "analysis",
        "rendering": "raw",
        "tier": "fast",
        "install_gate": "warn",
    },
    "ivy_diagnostics": {
        "cost": "medium",
        "category": "analysis",
        "rendering": "hook",
        "tier": "fast",
    },
    "ivy_analysis": {
        "cost": "medium",
        "category": "analysis",
        "rendering": "raw",
        "tier": "slow",
    },
    "ivy_status": {
        "cost": "low",
        "category": "analysis",
        "local_only": True,
        "rendering": "raw",
        "tier": "instant",
    },
    "ivy_index": {
        "cost": "high",
        "category": "analysis",
        "rendering": "raw",
        "tier": "blocking",
    },
    "ivy_coverage": {
        "cost": "high",
        "category": "traceability",
        "rendering": "hook",
        "tier": "slow",
    },
    "ivy_extract_requirements": {
        "cost": "low",
        "category": "traceability",
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_manifest": {
        "cost": "medium",
        "category": "traceability",
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_readback": {
        "cost": "medium",
        "category": "traceability",
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_search": {
        "cost": "low",
        "category": "analysis",
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_visualize": {
        "cost": "medium",
        "category": "visualization",
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_patterns": {
        "cost": "medium",
        "category": "patterns",
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_quality": {
        "cost": "medium",
        "category": "quality",
        "rendering": "hook",
        "tier": "slow",
    },
    "ivy_propagation": {
        "cost": "medium",
        "category": "propagation",
        "rendering": "raw",
        "tier": "slow",
    },
    "ivy_rfc": {
        "cost": "low",
        "category": "rfc",
        "local_only": True,
        "rendering": "raw",
        "tier": "fast",
    },
    "ivy_workspace": {
        "cost": "low",
        "category": "workspace",
        "local_only": True,
        "rendering": "raw",
        "tier": "instant",
    },
    "ivy_workflow_state": {
        "cost": "low",
        "category": "workflow",
        "local_only": True,
        "rendering": "raw",
        "tier": "instant",
    },
    "ivy_iut_test": {
        "cost": "high",
        "category": "testing",
        "rendering": "raw",
        "tier": "blocking",
        "install_gate": "refuse",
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


def queued_waiting_for(status: dict) -> str:
    """Name what a ``queued`` model build waits for, for a tool's answer (68 Q2).

    Args:
        status: A ``get_model_status()`` dict whose state is ``queued``.

    Returns:
        ``"the stored-index load"`` for a build queued behind the MCP
        process's stored-index load; else ``"the <behind> build"``, or
        ``"the build lock"`` when no holder is named.
    """
    from ivy_lsp.mcp.server import WAITING_FOR_STORED_INDEX_LOAD

    if status.get("waiting_for") == WAITING_FOR_STORED_INDEX_LOAD:
        return "the stored-index load"
    behind = status.get("behind")
    return f"the {behind} build" if behind else "the build lock"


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

    The resolution order (per-tool env override, then the file's row, then the
    built-in row, the last two scaled by ``tool_timeout_scale``) lives in
    :meth:`ServerConfig.effective_tool_timeout`, so the runner and the sidecar
    delegation read the same budgets.
    """
    # Lazy import, like this module's other config reads.
    from ivy_lsp.infra.config import get_config

    return get_config().effective_tool_timeout(tool_name)


def _render_timeout(value: int | float) -> str:
    """Render a caller ``timeout`` for a message without ever raising.

    ``:g`` converts an int to float, which overflows for an int too large for
    one; such an int is described by its size, never through ``str()``, which
    can exceed the int-to-str digit limit.

    Args:
        value: The caller's numeric ``timeout``.

    Returns:
        The ``:g`` rendering, or ``"an integer of N bits"`` (``"a negative
        integer of N bits"``) for an int too large to format.
    """
    try:
        return f"{value:g}"
    except OverflowError:
        sign = "a negative" if value < 0 else "an"
        return f"{sign} integer of {int(value).bit_length()} bits"


def _runner_deadline(tool_name: str, kwargs: dict) -> float:
    """Return the runner deadline for a call to *tool_name*.

    The runner deadline is what ``safe_tool`` enforces on a call in the process
    that runs it: the tool's effective budget, or the caller's numeric
    ``timeout`` plus 30 s when that is larger. The cancelled-reply filter reads
    it on the stdio read path, so it must never raise.

    Args:
        tool_name: The tool's registered name.
        kwargs: The call's keyword arguments. Only an ``int`` or ``float``
            ``timeout`` that is not a ``bool`` and converts to a finite float
            counts; a non-finite one (``inf``, ``nan``, or an ``int`` too large
            for a float) is logged at WARNING and the budget applies.

    Returns:
        The deadline in seconds.
    """
    base_timeout = _get_effective_timeout(tool_name)
    user_timeout = kwargs.get("timeout")
    if isinstance(user_timeout, bool) or not isinstance(user_timeout, (int, float)):
        return base_timeout
    try:
        seconds = float(user_timeout)
    except OverflowError:
        seconds = math.nan
    if not math.isfinite(seconds):
        logger.warning(
            "[TOOL-TIMEOUT-IGNORED] %s: caller timeout %s is not a finite number "
            "of seconds; the runner deadline is the %g s budget",
            tool_name,
            _render_timeout(user_timeout),
            base_timeout,
        )
        return base_timeout
    return max(base_timeout, seconds + 30.0)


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

from ivy_lsp.core.workspace.active_workspace import (
    describe_selection,
    selection_summary,
)
from ivy_lsp.mcp.client import (
    LostInFlight,
    call_sidecar_once,
    get_sidecar_port,
    sidecar_host_selection,
    sidecar_host_session,
    sidecar_route_rule,
    slot_answer_warning,
)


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


from ivy_lsp.infra.observability.core import call_context, waits_scope
from ivy_lsp.mcp.tools import full_output, preserved
from ivy_lsp.mcp.tools.caller_meta import caller_fields, meta_for_caller
from ivy_lsp.mcp.tools.formatters import (
    format_error,
    format_reply,
    format_tool_body,
    format_tool_result,
    has_formatter,
)
from ivy_lsp.mcp.tools.formatters.primitives import _format_context_banner


def _structured_for(data: Any) -> Any:
    """A reply's ``structuredContent``: *data* on the delegated hop, else None.

    Only that hop reads ``structuredContent``. Claude Code delivers it in place
    of the text, so a reply on stdio carries the markdown alone, opening with
    its reply header. ``safe_tool`` records the call's transport in
    :data:`full_output.reply_on_http` at its start.
    """
    return data if full_output.reply_on_http.get() else None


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

    The text opens with the reply header, as a success's does, so every
    decorator-level failure -- timeout, queue starvation, cancellation -- states
    its outcome where the model and the hooks read it. ``structuredContent``
    carries the dict on the delegated hop only (:func:`_structured_for`).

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
        The error envelope: the reply header and the error's markdown, with
        ``structuredContent`` carrying *data* on the delegated hop.
    """
    tool = data.get("tool", "unknown")
    if "outcome" not in data:
        data["outcome"] = _outcome.make(
            tool,
            status,
            reason=reason,
            detail=str(data.get("message") or data.get("error") or "unknown error"),
            partial=_outcome.is_partial(reason),
        )
        _outcome.validate(data["outcome"])
    text = format_reply(tool, data, _truncate_if_needed(format_error(data)))
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent=_structured_for(data),
        isError=True,
    )


from ivy_lsp.mcp.client import (  # moved here to avoid circular import
    _cancel_safe_wait_for,
)


def _format_result(tool_name: str, result: object) -> str | object:
    """Post-process a tool result into markdown that opens with its reply header.

    Handles two cases:
    - ``str``: Parse JSON, then dispatch to the per-tool formatter; text that
      is not a JSON object is the body as it stands.
    - ``dict``: Dispatch directly (Phase 2 — tools returning dicts).

    The ``max_result_chars`` cut applies to the body only, so it never removes
    a header line: the hooks read the header, and a cut header would lose the
    values they read. A result that is neither a string nor a dict is returned
    unchanged.

    Set ``raw_json`` (``IVY_LSP_RAW_JSON=1``) to disable formatting (useful for
    tests that assert on the raw JSON structure).
    """
    from ivy_lsp.infra.config import get_config

    if get_config().raw_json:
        return result
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if not isinstance(parsed, dict):
            return format_reply(tool_name, {}, _truncate_if_needed(result))
        result = parsed
    if isinstance(result, dict):
        if _is_error_envelope(tool_name, result):
            body = format_error(result)
        else:
            body = format_tool_body(tool_name, result)
        # The reply header states the outcome, so a result without one gets the
        # floor here, from the whole result. One insertion point covers every
        # tool that returns a dict, including the ones with no dedicated
        # formatter, and the dict the delegated hop carries is this same
        # object. A handler that already computed a richer outcome keeps it.
        # After the body: no formatter reads the floor as the handler's own
        # verdict. A raw JSON reply returned above gains none.
        if "outcome" not in result:
            result["outcome"] = _outcome.default_outcome(tool_name, result)
        return format_reply(tool_name, result, _truncate_if_needed(body))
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


def _selection_mismatch(tool_name: str, port: int, ctx: Any) -> str | None:
    """Why the host on *port* may not run this call, or ``None`` when it may.

    A host holds analysis for its own selection only, so a call goes to it
    only when its layers in scope equal this process's. The host's selection
    is the one its ``/health`` stated at the monitor's last poll; this
    process's is read now. A host that stated none is not sent the call.

    Args:
        tool_name: The tool being called, for the route line.
        port: The held host's port.
        ctx: This process's tool context; without a selection it holds no
            workspace.

    Returns:
        The ``not_sent`` reason, after logging the route line; ``None`` when
        the selections are equal.
    """
    own = selection_summary(getattr(ctx, "active_workspace", None))
    host = sidecar_host_selection(port)
    if host is None:
        logger.debug(
            "[TOOL-ROUTE] %s -> local (the host on port %s states no selection; "
            "this session holds %s)",
            tool_name,
            port,
            describe_selection(own),
        )
        return "the host states no workspace selection"
    if set(host["layers"]) == set(own["layers"]):
        return None
    logger.debug(
        "[TOOL-ROUTE] %s -> local (the host on port %s holds another selection: "
        "%s; this session holds %s)",
        tool_name,
        port,
        describe_selection(host),
        describe_selection(own),
    )
    return "the host holds another workspace selection"


async def _try_sidecar_delegation(
    tool_name: str,
    kwargs: dict,
    runner_deadline: float,
    *,
    call: dict | None = None,
    ctx: Any = None,
) -> Any | None:
    """Delegate a tool call to the sidecar process if available.

    An ``ivy_verify`` call asks the host for the checker's whole output in the
    request's ``_meta``. This process then applies ``compact`` and the cut to
    the result, keeps what they leave out in its own Session folder, and names
    the file in the ``delegation_end`` row; see
    :mod:`ivy_lsp.mcp.tools.full_output`.

    Every result this returns for a call it sent is stamped with this
    process's ``_context`` and the route that ran it, and rendered again
    (:func:`_stamp_delegated`); a reply lost in flight is stamped too.

    A call is sent only to a host whose selection, as its ``/health`` stated
    it, holds the same layers in scope as this process's
    (:func:`_selection_mismatch`); otherwise both rows are written, the end
    row ``not_sent`` with the reason, and the call runs here. One rule for
    the session's own Language Server and the workspace slot's host.

    Args:
        tool_name: The tool being called.
        kwargs: The call's arguments, forwarded unchanged.
        runner_deadline: The call's runner deadline (``_runner_deadline``):
            what the sidecar's own ``safe_tool`` enforces on it.
        call: The call's arguments with the tool's own defaults filled in,
            read when this process shapes the result; *kwargs* when omitted.
        ctx: This process's tool context, whose metadata the stamp carries
            and whose selection the host's is compared with; ``None`` stamps
            the route alone and holds no workspace.

    Once a sidecar is held for the call, this process records it in its own
    session's event file: a ``delegation_start`` row before the send and a
    ``delegation_end`` row once the outcome is known, both naming the port,
    the rule that chose it and the session id the host logs under, so the
    host's own lines can be found in its Session folder. ``call_start`` and
    ``call_end`` stay the record of a tool run in this process. The rows are
    written under the same switch as a local run's.

    Returns:
        The sidecar's result; an INCOMPLETE ``still_computing`` error result
        when the call was sent and its reply lost (it is never re-run here);
        or ``None`` when the call was not delegated or not sent, so the caller
        runs it locally.
    """
    if tool_name in _LOCAL_ONLY_TOOLS:
        logger.debug("[TOOL-ROUTE] %s -> local (local_only)", tool_name)
        return None
    port = get_sidecar_port()
    if port is None:
        logger.debug("[TOOL-ROUTE] %s -> local (no sidecar)", tool_name)
        return None
    from ivy_lsp.infra.config import get_config as _get_cfg

    # The wait is this call's delegation deadline: its runner deadline -- the
    # deadline the sidecar enforces on the same call, caller extension
    # included -- plus delegation_margin, so the sidecar's own timeout result
    # arrives before this side stops waiting (Engine Landing 61, R1). The old
    # max(8 s floor, budget) wait equalled the sidecar's deadline: a reply
    # 0.24 s late was discarded and the call re-run here for another 900 s.
    cfg = _get_cfg()
    margin = cfg.delegation_margin
    deadline = runner_deadline + margin
    rule = sidecar_route_rule(port)
    mismatch = _selection_mismatch(tool_name, port, ctx)
    if mismatch is not None:
        _DelegationRecord.open(cfg, tool_name, kwargs, port, rule).close(
            "not_sent", reason=mismatch
        )
        return None
    # Whose server the call goes to: "own" is this session's Language Server,
    # "slot" the host that last took the workspace slot. The rule follows the
    # port, so a reader keyed on "(port N," still matches.
    logger.debug(
        "[TOOL-ROUTE] %s -> sidecar (port %s, %s, delegation deadline %g s = runner "
        "deadline %g s + margin %g s)",
        tool_name,
        port,
        rule or "rule not recorded",
        deadline,
        runner_deadline,
        margin,
    )
    record = _DelegationRecord.open(cfg, tool_name, kwargs, port, rule)
    # Read at the send, with the rule: why this session's own Language Server
    # did not take a call another session's server answers.
    warning = slot_answer_warning(port, rule, record.host_session_id)
    # The host writes these ids on its call rows, so the two records of one
    # delegated call join even when the reply is lost (ivy-lsp-performance 04, R5).
    meta = meta_for_caller(record.call_id, record.session.session_id)
    if tool_name == "ivy_verify":
        meta[full_output.META_KEY] = {"max_file_bytes": cfg.full_output_max_file_bytes}
    try:
        result = await call_sidecar_once(port, tool_name, kwargs, deadline, meta=meta)
    except asyncio.CancelledError:
        record.close("cancelled")
        raise
    if isinstance(result, LostInFlight):
        # Sent, and the reply lost: the sidecar may still be running the call,
        # so it is never re-run here (61, R2 and R3). Task 34 adds the retry
        # clause and ``recoverable`` once its store keeps the result (R8).
        logger.debug("[TOOL-ROUTE] %s -> lost in flight, not re-run", tool_name)
        record.close("lost")
        lost = {
            "success": False,
            "tool": result.tool,
            "elapsed_s": round(result.elapsed_s, 1),
            "message": (
                f"Connection to the Ivy engine was lost "
                f"{round(result.elapsed_s)} s into {result.tool}; the call "
                "may still complete on the engine."
            ),
        }
        lost["_context"] = {**_context_for(ctx), **record.route_fields()}
        return _error_result(
            lost,
            status=_outcome.INCOMPLETE,
            reason="still_computing",
        )
    if result is not None:
        fields = _returned_outcome(result)
        result = _stamp_delegated(
            result,
            tool_name,
            ctx,
            record.route_fields(),
            fields,
            call=kwargs if call is None else call,
            warning=warning,
        )
        record.close("returned", **fields)
        return result
    logger.debug("[TOOL-ROUTE] %s -> local (sidecar fallback)", tool_name)
    record.close("not_sent", reason="the sidecar was not reached before the send")
    return None


def _returned_outcome(result: Any) -> dict:
    """The outcome a sidecar's result carries, for its ``delegation_end`` row.

    Args:
        result: The sidecar's ``CallToolResult``.

    Returns:
        ``{"outcome": status, "reason": reason}`` from the result's
        ``structuredContent["outcome"]``, or ``{"outcome": None}`` when the
        result carries none.
    """
    structured = getattr(result, "structuredContent", None)
    outcome = structured.get("outcome") if isinstance(structured, dict) else None
    if not isinstance(outcome, dict):
        return {"outcome": None}
    return {"outcome": outcome.get("status"), "reason": outcome.get("reason")}


def _verify_call(fn: Any, kwargs: dict) -> dict:
    """An ``ivy_verify`` call's arguments, with the tool's own defaults filled in.

    Args:
        fn: The tool function ``safe_tool`` wraps.
        kwargs: The arguments the call was made with.

    Returns:
        Every parameter's value; *kwargs* unchanged if they do not bind.
    """
    try:
        bound = inspect.signature(fn).bind_partial(**kwargs)
    except (TypeError, ValueError):
        return dict(kwargs)
    bound.apply_defaults()
    return dict(bound.arguments)


def _preserve_local_verify(result: dict, ctx: Any, call: dict) -> None:
    """Preserve a verify run's whole output in the home the call named.

    A fresh run, a fan-out's merged run and a cache hit all carry the
    checker's whole ``raw_output`` here; a cache hit preserves the same bytes
    again, which names the file already there. An empty ``raw_output`` came
    from no check (a refusal by the cached probe, a fan-out that ran nothing),
    so the result gets no field.

    Args:
        result: The tool's result, changed in place.
        ctx: The tool context, for the workspace root.
        call: The call's arguments with the tool's defaults (`_verify_call`).
    """
    raw = result.get("raw_output")
    if isinstance(raw, str) and raw:
        preserved.keep_tool_output(
            result, ctx, call.get("protocol"), raw.encode("utf-8")
        )


def _shape_local_verify(result: dict, mcp_ctx: Any, call: dict) -> None:
    """Apply ``compact`` and the cut to a verify result this process ran.

    A landed delegator asked for the whole output (``_meta``): it goes back
    uncut and marked. Another process that did not ask gets today's cut and
    no file. A call from this session's own client keeps what the result
    leaves out in this session's folder.

    Args:
        result: The tool's result, changed in place.
        mcp_ctx: The call's FastMCP context, or ``None``.
        call: The call's arguments with the tool's defaults (`_verify_call`).
    """
    from ivy_lsp.infra.config import get_config

    cfg = get_config()
    asked = full_output.requested_max_file_bytes(mcp_ctx)
    if asked is not None:
        full_output.hand_back(result, asked)
    elif full_output.arrived_from_another_process(mcp_ctx):
        full_output.cut_for_older_caller(
            result, compact=bool(call.get("compact")), max_raw=cfg.max_raw_output_length
        )
    else:
        full_output.keep(
            result,
            compact=bool(call.get("compact")),
            call=call,
            max_raw=cfg.max_raw_output_length,
            max_file_bytes=cfg.full_output_max_file_bytes,
            total_bytes=cfg.full_output_total_bytes,
            folder=full_output.session_folder(),
        )


def _shape_delegated_verify(data: dict, call: dict) -> str | None:
    """Apply ``compact`` and the cut to a host's verify result, on this side.

    A marked result carries the whole output (or its head and tail): it is
    cut here and what is left out is kept in this session's folder. An
    unmarked one was already cut by its host, and the result says so.

    Args:
        data: A copy of the host's structured result, changed in place.
        call: The call's arguments; ``compact`` absent means the tool's own
            default, on.

    Returns:
        The ``full_output`` field's value, or ``None`` when it carries none.
    """
    from ivy_lsp.infra.config import get_config

    cfg = get_config()
    compact = bool(call.get("compact", True))
    if full_output.WHOLE_MARK in data:
        return full_output.keep(
            data,
            compact=compact,
            call=call,
            max_raw=cfg.max_raw_output_length,
            max_file_bytes=cfg.full_output_max_file_bytes,
            total_bytes=cfg.full_output_total_bytes,
            folder=full_output.session_folder(),
        )
    return full_output.unmarked_from_host(data, compact=compact)


def _context_for(ctx: Any) -> dict:
    """The ``_context`` block this process gives a result: its workspace metadata.

    Nothing is read from the result itself. What a coverage call read its path
    as is the result's own ``scope_reading``, said once there; the banner reads
    it from the result.

    Args:
        ctx: This process's tool context, or ``None`` for no metadata.

    Returns:
        The block; empty when there is nothing to say.
    """
    return ctx.build_context_metadata() if ctx is not None else {}


def _stamp_delegated(
    result: Any,
    tool_name: str,
    ctx: Any,
    route: dict,
    fields: dict,
    *,
    call: dict,
    warning: str | None = None,
) -> Any:
    """Give a host's result this process's ``_context`` and the route, rendered.

    The block is the one a local run of the call would carry, computed from
    the result, plus the route that ran it; a block the host sent is
    replaced. A verify result is shaped first (:func:`_shape_delegated_verify`).
    The text is rendered again from the stamped result, so it opens with the
    context banner; an error envelope renders as an error, with no banner. A
    result with no structured dict gets the route's banner line in front of
    its text and is otherwise left as sent.

    A *warning* joins the result's ``warnings`` list, and the text shows it
    once: where the tool's formatter prints ``warnings``, there; otherwise as
    a line after the banner's line, or first when there is no banner.

    Args:
        result: The host's ``CallToolResult``.
        tool_name: The delegated tool.
        ctx: This process's tool context, or ``None``.
        route: ``route`` and ``host_session_id``, from the delegation record.
        fields: The ``delegation_end`` row's payload fields; gains
            ``host_context`` (whether the host sent a block) and, for a
            verify result, ``full_output`` when it carries one.
        call: The call's arguments, for the verify shaping.
        warning: The ``slot_host_answered:`` warning
            (:func:`~ivy_lsp.mcp.client.slot_answer_warning`), or ``None``.

    Returns:
        The stamped result.
    """
    structured = getattr(result, "structuredContent", None)
    fields["host_context"] = isinstance(structured, dict) and "_context" in structured
    if not isinstance(structured, dict):
        return _with_route_line(result, route, warning)
    data = dict(structured)
    if tool_name == "ivy_verify":
        kept = _shape_delegated_verify(data, call)
        if kept is not None:
            fields["full_output"] = kept
    # The host preserves; this side only passes its field on, or says none came.
    if tool_name in preserved.PRESERVING_TOOLS and preserved.FIELD not in data:
        data[preserved.FIELD] = preserved.REASON_NO_FIELD
    data["_context"] = {**_context_for(ctx), **route}
    if warning is not None:
        _attach_install_warning(tool_name, data, warning)
    rendered = _format_result(tool_name, data)
    text = rendered if isinstance(rendered, str) else json.dumps(data, default=str)
    if warning is not None and warning not in text:
        text = _with_warning_line(text, _format_context_banner(data), warning)
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent=_structured_for(data),
        isError=bool(getattr(result, "isError", False)),
    )


def _warning_line(warning: str) -> str:
    """*warning* as a line of a delegated result's text."""
    return f"> **Warning**: {warning}"


#: The last outcome line of a reply header; the banner follows it.
_LAST_OUTCOME_LINE = "**Contract**: "


def _with_header_line(text: str, line: str, after: tuple[str, ...]) -> str:
    """*text* with *line* added inside its reply header.

    Args:
        text: A rendered result.
        line: The line to add; a trailing newline (the banner ends with one)
            is dropped inside a header, where a blank line would end it.
        after: Prefixes of the header lines *line* follows; it goes after the
            last header line starting with one of them, else at the header's
            end.

    Returns:
        The text with the line added. A text that opens with no reply header
        gets the line first.
    """
    if _outcome.parse_reply_header(text) is None:
        return line + "\n" + text
    lines = text.split("\n")
    end = lines.index("") if "" in lines else len(lines)
    at = end
    for index in range(end):
        if lines[index].startswith(after):
            at = index + 1
    return "\n".join([*lines[:at], line.rstrip("\n"), *lines[at:]])


def _with_warning_line(text: str, banner: str, warning: str) -> str:
    """*text* with *warning*'s line under the banner's, inside the reply header.

    A text with no reply header (an older host's) keeps the shape it had: the
    warning right under a leading banner line, else first.

    Args:
        text: A rendered result.
        banner: The result's banner, or ``""``; with none, the warning follows
            the header's last outcome line.
        warning: The warning to show.

    Returns:
        The text with the line added.
    """
    line = _warning_line(warning)
    if _outcome.parse_reply_header(text) is None:
        if banner and text.startswith(banner.rstrip("\n")):
            first, _, rest = text.partition("\n")
            return first + "\n" + line + "\n" + rest
        return line + "\n" + text
    after = ("> ", _LAST_OUTCOME_LINE) if banner else (_LAST_OUTCOME_LINE,)
    return _with_header_line(text, line, after)


def _with_route_line(result: Any, route: dict, warning: str | None = None) -> Any:
    """*result* with the route's banner line in its first text block's header.

    Args:
        result: A host's result that carries no structured dict.
        route: ``route`` and ``host_session_id``.
        warning: A warning shown as a line after the banner's, or after the
            header's outcome lines when the banner is switched off
            (:func:`_with_warning_line`).

    Returns:
        A copy with the lines added after the reply header's outcome lines
        (first, for a text with no header), or *result* unchanged when it has
        no leading text block, or when the banner is switched off and there is
        no warning.
    """
    line = _format_context_banner({"_context": route})
    content = getattr(result, "content", None)
    if not (line or warning) or not isinstance(content, list) or not content:
        return result
    first = content[0]
    if not isinstance(first, TextContent):
        return result
    text = first.text
    if line:
        text = _with_header_line(text, line, (_LAST_OUTCOME_LINE,))
    if warning is not None:
        text = _with_warning_line(text, line, warning)
    return CallToolResult(
        content=[TextContent(type="text", text=text), *content[1:]],
        structuredContent=_structured_for(getattr(result, "structuredContent", None)),
        isError=bool(getattr(result, "isError", False)),
    )


@dataclass
class _DelegationRecord:
    """This process's record of one call it sends to a sidecar host.

    Attributes:
        tool_name: The delegated tool.
        port: The host's port.
        route: The rule the port is held by (``own`` or ``slot``), or
            ``None`` for a port set without the monitor.
        host_session_id: The session id the host's ``/health`` named, or
            ``None``.
        call_id: Pairs the start row with the end row.
        started: ``time.monotonic()`` at the send.
        session: The session event logger; the rows are written whatever
            ``debug_log`` says (ivy-lsp-performance 04, R2).
        trace: Whether ``debug_log`` is on, which writes the ``[TOOL-ROUTE]``
            trace line too.
    """

    tool_name: str
    port: int
    route: str | None
    host_session_id: str | None
    call_id: str
    started: float
    session: Any
    trace: bool

    @classmethod
    def open(
        cls, cfg: Any, tool_name: str, kwargs: dict, port: int, route: str | None
    ) -> "_DelegationRecord":
        """Write the ``delegation_start`` row and return the open record.

        Args:
            cfg: The engine config; ``debug_log`` turns the trace line on.
            tool_name: The delegated tool.
            kwargs: The call's arguments, summarised as a local run's are.
            port: The host's port.
            route: The rule the port is held by.

        Returns:
            The record, whose :meth:`close` writes the end row.
        """
        from ivy_lsp.infra.observability import get_session_logger

        record = cls(
            tool_name=tool_name,
            port=port,
            route=route,
            host_session_id=sidecar_host_session(port),
            call_id=_new_call_id(tool_name),
            started=time.monotonic(),
            session=get_session_logger(),
            trace=cfg.debug_log,
        )
        kw_summary = {k: _summarize_for_log(v) for k, v in list(kwargs.items())[:8]}
        record.session.log_event(
            channel="mcp",
            event_type="delegation_start",
            name=tool_name,
            status="started",
            payload={"kwargs": kw_summary, **record._host()},
            call_id=record.call_id,
        )
        return record

    def _host(self) -> dict:
        """The port, its rule and the host's session id, for both rows."""
        return {"port": self.port, **self.route_fields()}

    def route_fields(self) -> dict:
        """The rule and the host's session id, as a delegated result carries them."""
        return {"route": self.route, "host_session_id": self.host_session_id}

    def close(self, status: str, **fields: Any) -> None:
        """Write the ``delegation_end`` row and its server log line.

        Args:
            status: How the delegation ended: ``returned``, ``not_sent``,
                ``lost`` or ``cancelled``. Never the result's verdict.
            **fields: Further payload fields: ``outcome`` and ``reason``; on a
                returned call also ``host_context`` (whether the host's result
                carried its own ``_context``) and, for a verify result,
                ``full_output``; on a call not sent, ``reason`` alone.
        """
        elapsed_ms = (time.monotonic() - self.started) * 1000
        if self.trace:
            logger.debug(
                "[TOOL-ROUTE] %s -> sidecar %s (port %s, host session %s) "
                "call_id=%s duration_ms=%.0f",
                self.tool_name,
                status,
                self.port,
                self.host_session_id or "not named",
                self.call_id,
                elapsed_ms,
            )
        self.session.log_event(
            channel="mcp",
            event_type="delegation_end",
            name=self.tool_name,
            status=status,
            duration_ms=elapsed_ms,
            payload={**self._host(), **fields},
            call_id=self.call_id,
        )


def _new_call_id(tool_name: str) -> str:
    """Return a fresh id for one call of *tool_name* in this process."""
    return f"{tool_name}-{int(time.time() * 1000)}-{id(asyncio.current_task())}"


@dataclass
class _CallRecord:
    """This process's record of one tool call it runs, or refuses to run.

    ``call_start`` and ``call_end`` are written whatever ``debug_log`` says
    (ivy-lsp-performance 04, R2), every way the call ends included (R8). A
    call a delegator sent carries the delegator's ids on both rows (R5).

    Attributes:
        tool_name: The called tool.
        call_id: Pairs the start row with the end row.
        started: ``time.monotonic()`` at the start row.
        caller: ``caller_call_id`` and ``caller_session``, or nothing for a
            call this process's own client made.
        session: The session event logger.
    """

    tool_name: str
    call_id: str
    started: float
    caller: dict
    session: Any

    @classmethod
    def open(
        cls, tool_name: str, args: tuple, kwargs: dict, caller: dict
    ) -> "_CallRecord":
        """Write the ``call_start`` row and return the open record.

        Args:
            tool_name: The called tool.
            args: The call's positional arguments, summarised.
            kwargs: The call's keyword arguments, summarised.
            caller: The delegator's ids, from :func:`caller_fields`.

        Returns:
            The record, whose :meth:`close` writes the end row.
        """
        from ivy_lsp.infra.observability import get_session_logger

        record = cls(
            tool_name=tool_name,
            call_id=_new_call_id(tool_name),
            started=time.monotonic(),
            caller=caller,
            session=get_session_logger(),
        )
        record.session.log_event(
            channel="mcp",
            event_type="call_start",
            name=tool_name,
            status="started",
            payload={
                "args": [_summarize_for_log(arg) for arg in list(args)[:4]],
                "kwargs": {
                    k: _summarize_for_log(v) for k, v in list(kwargs.items())[:8]
                },
                **caller,
            },
            call_id=record.call_id,
        )
        return record

    def close(
        self,
        status: str,
        *,
        queue_ms: float | None = None,
        waits: Any = None,
        **fields: Any,
    ) -> None:
        """Write the ``call_end`` row.

        Args:
            status: How the call ended: ``ok``, ``error``, ``timeout``,
                ``cancelled``, ``incomplete`` or ``refused``.
            queue_ms: The wait for a concurrency slot, when the call reached it.
            waits: The call's waits scope, whose executor and parser-lock waits
                the row carries (R6).
            **fields: Further payload fields, such as ``reason``.
        """
        payload: dict = {**fields, **self.caller}
        if queue_ms is not None:
            payload["queue_ms"] = round(queue_ms, 2)
        if waits is not None:
            payload["executor_ms"] = round(waits.executor_ms, 2)
            payload["parser_lock_ms"] = round(waits.parser_lock_ms, 2)
        self.session.log_event(
            channel="mcp",
            event_type="call_end",
            name=self.tool_name,
            status=status,
            duration_ms=(time.monotonic() - self.started) * 1000,
            payload=payload or None,
            call_id=self.call_id,
        )


async def _follow_workspace_files(ctx: Any) -> None:
    """Bring the workspace-file list of the process running a tool to the disk.

    Run before every tool body this process runs itself, never in a process
    that delegates the call. It looks at the folders the last walk of the
    workspace's files read (a stat each) and reads the list again only when
    one moved, off the event loop. A failed look is logged and the call goes
    on with the list it has.

    Args:
        ctx: The tool context, or None for a tool registered without one.
    """
    follow = getattr(ctx, "follow_workspace_files", None)
    if follow is None:
        return
    try:
        await asyncio.to_thread(follow)
    except Exception:
        logger.warning(
            "The look at the workspace's folders before a tool call failed",
            exc_info=True,
        )


def _check_ivy_install(tool_name: str) -> tuple[CallToolResult | None, str | None]:
    """Apply *tool_name*'s Ivy-install gate against this process's record.

    Called after the sidecar-delegation branch has returned, so a delegated
    call is gated inside the sidecar, by the sidecar's own record, and never
    by the delegating process's.

    Args:
        tool_name: The tool being called. Its ``install_gate`` metadata
            (``"refuse"``, ``"warn"``, or absent) decides the effect.

    Returns:
        ``(refusal, warning)``. *refusal* is the ERROR ``ivy_install_mismatch``
        envelope to return instead of running the tool: a ``"refuse"`` tool
        with ``ivy_install.refuse_on_mismatch`` on. *warning* is the entry to
        append to the tool's ``warnings`` when it returns a dict: a ``"warn"``
        tool in either flag state, or a ``"refuse"`` tool with the flag off.
        Both are None when the tool has no gate, this process has no record,
        or the record's ``match`` is not False (None means "cannot tell").
    """
    gate = _TOOL_METADATA.get(tool_name, {}).get("install_gate")
    if gate is None:
        return None, None
    # Lazy imports, like this module's other config reads.
    from ivy_lsp.core.environment import recorded_ivy_install
    from ivy_lsp.infra.config import get_config

    record = recorded_ivy_install()
    if record is None or record.match is not False:
        return None, None
    if gate == "refuse" and get_config().ivy_install.refuse_on_mismatch:
        logger.info(
            "[TOOL-SKIP] %s: refused, ivy_install.refuse_on_mismatch is on: %s",
            tool_name,
            record.mismatch_message(),
        )
        refusal = _error_result(
            {
                "success": False,
                "tool": tool_name,
                "message": record.mismatch_message(),
                "ivy_install": record.as_dict(),
            },
            status=_outcome.ERROR,
            reason="ivy_install_mismatch",
        )
        return refusal, None
    return None, "ivy_install_mismatch: " + record.mismatch_message()


def _attach_install_warning(tool_name: str, result: Any, warning: str) -> None:
    """Append *warning* to a dict result's ``warnings`` list, creating it when absent.

    A result that is not a dict (a JSON string, a ``CallToolResult``), or a
    ``warnings`` value that is not a list, is left as the tool returned it, and
    the dropped warning is logged at WARNING rather than lost silently.

    Args:
        tool_name: The tool that produced *result*, for the log line.
        result: The tool's result; a dict is mutated in place.
        warning: The entry to add: the one :func:`_check_ivy_install`
            returned, or a delegated result's ``slot_host_answered:`` warning.
    """
    if not isinstance(result, dict):
        logger.warning(
            "%s returned a %s result, which cannot carry warnings; not adding: %s",
            tool_name,
            type(result).__name__,
            warning,
        )
        return
    existing = result.setdefault("warnings", [])
    if isinstance(existing, list):
        existing.append(warning)
        return
    logger.warning(
        "%s returned a non-list warnings field (%s); not adding: %s",
        tool_name,
        type(existing).__name__,
        warning,
    )


def _with_install_warning(data: dict, warning: str | None) -> dict:
    """Return *data*, one of ``safe_tool``'s own error envelopes, with *warning*.

    Every result of a call made under a mismatched install carries the warning
    (Engine Landing 19, ruling 5), including the envelopes ``safe_tool`` builds
    itself -- queue timeout, cancellation, timeout, abort, internal error --
    and not only a dict the tool returned.

    Args:
        data: The envelope payload, mutated in place.
        warning: The entry :func:`_check_ivy_install` returned, or None.

    Returns:
        *data*, with ``warnings: [warning]`` when *warning* is set.
    """
    if warning is not None:
        data["warnings"] = [warning]
    return data


# ---------------------------------------------------------------------------
# Progress heartbeat
# ---------------------------------------------------------------------------

#: Seconds between progress beats, and the delay before the first one. A call
#: that finishes inside this window emits nothing, which is why the heartbeat
#: needs no per-tool list: fast tools are silent by construction rather than by
#: configuration, and no table can drift out of step with ``tool_budgets``.
HEARTBEAT_INTERVAL_S: float = 10.0

#: Per-call holder for the phase a tool body is in.
#:
#: A ContextVar holding a **mutable cell**, not the phase string itself, and
#: this is load-bearing. ``asyncio.create_task`` snapshots the current context,
#: so the heartbeat task captures whatever the var held at creation time -- a
#: later ``set()`` by the tool body lands in the *caller's* context and the beat
#: never sees it. Measured: the beat kept reporting the wrapper's phase while
#: the body had already set its own. Holding one shared list means both
#: contexts reference the same object, so mutation crosses the boundary that
#: rebinding cannot.
_phase_cell: contextvars.ContextVar[list] = contextvars.ContextVar(
    "ivy_tool_phase_cell"
)


class _ToolPhase:
    """What a tool body can tell the progress heartbeat about itself.

    Only reaches the beat when the body runs in **this** process. Under sidecar
    delegation the body is in another process entirely, so nothing it sets
    could arrive without a second channel between the two. Today the only
    writer is ``_run_isolates``, so an isolate counter appears only when
    ``fan_out=True`` *and* no sidecar is up. That absence is by construction --
    do not file it as a defect.
    """

    def begin_call(self) -> None:
        """Install a fresh cell. Must run before the heartbeat task is created."""
        _phase_cell.set([None])

    def set(self, value: str | None) -> None:
        """Name the current phase, e.g. ``isolate 3 of 16``."""
        try:
            _phase_cell.get()[0] = value
        except LookupError:
            # Called outside a tool call -- nothing is listening.
            pass

    def get(self) -> str | None:
        """The phase last set for this call, or None."""
        try:
            return _phase_cell.get()[0]
        except LookupError:
            return None


tool_phase = _ToolPhase()


#: Seconds a completed call stays visible after it returned. A session crash
#: inside this window may have eaten that call's reply, so the sidecar's
#: closed-stream filter keeps the SDK's ERROR and names the call
#: (map #9 ticket 05, ruling 3). A code constant, not a config key: it
#: is a fact about how late a closed stream can still take a reply with it,
#: not a tunable.
_COMPLETED_TAIL_S: float = 5.0


class InFlightRegistry:
    """The tool calls this process is running, plus the ones that just returned.

    Generalises ``safe_tool``'s enter/exit bracket -- the ``try/finally`` around
    each local call -- into state another component can read, instead of a
    third table beside ``_phase_cell`` and ``_verify_in_flight``, which stay
    what they are (map #9 ticket 05, ruling 4). Today's reader is the
    sidecar's closed-stream filter; a later task extends the entries in place.

    Guarded by a ``threading.Lock``, not an asyncio one: the sidecar runs tools
    on its own event loop in a daemon thread, and a logging filter runs on
    whichever thread logged.

    Each entry is ``{call_id, tool, started, state, completed}``: ``state`` is
    ``"running"`` or ``"completed"``, ``started`` and ``completed`` are
    ``time.monotonic()`` values, and ``completed`` is None while running.
    Completed entries older than ``_COMPLETED_TAIL_S`` are pruned on every
    access, so the registry never grows past the calls of the last few seconds.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}

    def enter(self, call_id: str, tool: str, started: float) -> None:
        """Record *call_id* as running.

        Args:
            call_id: The runner's id for this call; a reused id replaces the
                earlier entry.
            tool: The tool's name.
            started: ``time.monotonic()`` when the call began.
        """
        with self._lock:
            self._prune_locked(time.monotonic())
            self._entries[call_id] = {
                "call_id": call_id,
                "tool": tool,
                "started": started,
                "state": "running",
                "completed": None,
            }

    def exit(self, call_id: str) -> None:
        """Mark *call_id* completed, however the call ended.

        Args:
            call_id: An id passed to :meth:`enter`. An unknown id is ignored:
                the runner's ``finally`` must never raise.
        """
        with self._lock:
            now = time.monotonic()
            entry = self._entries.get(call_id)
            if entry is not None:
                entry["state"] = "completed"
                entry["completed"] = now
            self._prune_locked(now)

    def snapshot(
        self,
    ) -> tuple[list[tuple[str, float, str]], list[tuple[str, float, str]]]:
        """Return the running calls and the calls in the completed tail.

        Tail membership is decided by the completion's age against
        ``_COMPLETED_TAIL_S``, never by the entry still being present: a later
        task keeps completed entries far longer, and that must not widen the
        window the closed-stream filter reports on.

        Returns:
            ``(running, tail)``. ``running`` holds ``(tool, elapsed_s,
            call_id)`` per running call; ``tail`` holds ``(tool,
            completed_ago_s, call_id)`` per call completed within
            ``_COMPLETED_TAIL_S``. Seconds are rounded to 0.1; membership uses
            the unrounded age.
        """
        with self._lock:
            now = time.monotonic()
            self._prune_locked(now)
            running = []
            tail = []
            for entry in self._entries.values():
                if entry["state"] == "running":
                    elapsed = round(now - entry["started"], 1)
                    running.append((entry["tool"], elapsed, entry["call_id"]))
                elif now - entry["completed"] <= _COMPLETED_TAIL_S:
                    ago = round(now - entry["completed"], 1)
                    tail.append((entry["tool"], ago, entry["call_id"]))
        return running, tail

    def clear(self) -> None:
        """Forget every entry, running or completed."""
        with self._lock:
            self._entries.clear()

    def _prune_locked(self, now: float) -> None:
        """Drop completed entries older than the tail. Caller holds the lock."""
        stale = [
            call_id
            for call_id, entry in self._entries.items()
            if entry["completed"] is not None
            and now - entry["completed"] > _COMPLETED_TAIL_S
        ]
        for call_id in stale:
            del self._entries[call_id]


in_flight = InFlightRegistry()


async def _heartbeat(mcp_ctx: Any, tool_name: str, phase: str, started: float) -> None:
    """Beat ``report_progress`` every `HEARTBEAT_INTERVAL_S` until cancelled.

    **DORMANT BY MEASUREMENT, NOT BROKEN -- do not delete this as dead code.**
    On Claude Code 2.1.268 these frames reach the client and are never
    rendered: measured 2026-09-11 against a live ``progressToken``, with every
    ``report_progress`` returning cleanly and the user seeing nothing on the
    spinner across a 70 s and a 25 s call. The route this was built for does
    not exist in that client, and the only alternative (``claude/channel``) is
    flag-gated and unusable for a ``--plugin-dir`` server. Kept deliberately:
    it is protocol-correct, costs one task per call, can never fail a tool, and
    lights up on its own if a future client renders MCP progress. Its silence
    is the measured state of the client, not a defect here -- see wayfinder
    ticket 12 before "fixing" it.

    Reports **elapsed time and a phase name, never a percentage.** The only
    total available here is the tool's time budget, and sending it would render
    a clock as a completion bar -- on tools whose runs routinely end at 100% of
    the clock with no verdict. ``total`` is optional, so the spinner simply
    shows the message.

    An isolate counter *is* allowed in the message, because "isolate 3 of 16"
    counts work actually done. The banned ratio is elapsed-over-budget, which
    is a clock wearing a progress costume.

    **Sending a total has already been tried, and it does not help.** A probe
    set ``total=100.0`` on the theory that the client's ``<message> (NN%)``
    render format needs a percentage, so ``total=None`` might be why nothing
    appears. That theory is refuted: ticket 12 measured that this client
    renders **no MCP progress at all**, and the failure is client-side, so no
    value of ``total`` changes it. Do not re-try it -- and note it would break
    ``test_a_total_is_never_sent``, which guards exactly this.

    Args:
        mcp_ctx: The FastMCP context for this call, or None when the runtime
            injected none (then this coroutine does nothing).
        tool_name: Tool being awaited, for the message.
        phase: What the wrapper is waiting on -- see the call sites.
        started: ``time.monotonic()`` when the call began.
    """
    if mcp_ctx is None:
        return
    while True:
        await asyncio.sleep(HEARTBEAT_INTERVAL_S)
        elapsed = time.monotonic() - started
        detail = tool_phase.get() or phase
        try:
            await mcp_ctx.report_progress(
                progress=elapsed,
                total=None,
                message=f"{tool_name} — {detail}, {elapsed:.0f}s elapsed",
            )
        except Exception:  # noqa: BLE001 - a spinner must never fail a tool
            logger.debug("[HEARTBEAT] %s: emit failed", tool_name, exc_info=True)
            return


class _Heartbeat:
    """Run a `_heartbeat` for the duration of a block, then stop it cleanly.

    ``cancel()`` alone is not enough. A beat cancelled but never awaited can be
    mid-``send_progress_notification`` while the tool's result is written to the
    same stdio session, interleaving two frames on one pipe. This awaits the
    cancellation before the caller returns -- the same care
    `_cancel_safe_wait_for` exists to take for the sidecar call.
    """

    def __init__(self, mcp_ctx: Any, tool_name: str, phase: str, started: float):
        self._args = (mcp_ctx, tool_name, phase, started)
        self._task: asyncio.Task | None = None

    async def __aenter__(self) -> _Heartbeat:
        if self._args[0] is not None:
            self._task = asyncio.create_task(_heartbeat(*self._args))
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass  # the awaited cancellation is the expected outcome
        except Exception:  # noqa: BLE001 - a spinner must never fail a tool
            logger.warning(
                "[HEARTBEAT] %s: cancellation raised", self._args[1], exc_info=True
            )
        self._task = None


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
       (when *ctx* is provided). A result a sidecar host returns is stamped
       with this process's metadata too, plus the route that ran it.

    The wrapper is rebuilt with the original function's ``__globals__`` so
    that FastMCP can resolve ``ForwardRef`` type annotations (``Literal``,
    etc.) that result from ``from __future__ import annotations``.
    """

    def _decorator(fn):
        @functools.wraps(fn)
        async def _wrapper(*args, **kwargs):
            tool_name = fn.__name__
            # MANDATORY, not tidiness -- do not remove this as a redundant pop.
            # The decorator advertises ``mcp_ctx: Context`` on the wrapper's
            # annotations (see the end of this function), so FastMCP injects it
            # here as a keyword. The wrapped tool functions do not declare it,
            # so forwarding it raises ``TypeError: got an unexpected keyword
            # argument 'mcp_ctx'``. Popping it at the top also keeps it out of
            # the kwargs dict handed to the sidecar, which would otherwise ship
            # a junk ``"mcp_ctx": {}`` key over HTTP on every delegated call.
            mcp_ctx = kwargs.pop("mcp_ctx", None)
            full_output.note_transport(mcp_ctx)
            caller = caller_fields(mcp_ctx)
            _hb_started = time.monotonic()
            # Before any heartbeat task exists: create_task snapshots the
            # context, so a cell installed later would never reach the beat.
            tool_phase.begin_call()
            base_timeout = _get_effective_timeout(tool_name)
            # A caller ``timeout`` above the tool's effective budget is refused
            # here, before delegation, so a refused call is never run anywhere.
            # Equal to the budget is accepted.
            user_timeout = kwargs.get("timeout")
            if (
                isinstance(user_timeout, (int, float))
                and not isinstance(user_timeout, bool)
                and user_timeout > base_timeout
            ):
                logger.info(
                    "[TOOL-SKIP] %s: refused, timeout=%s exceeds the %.0f s budget",
                    tool_name,
                    user_timeout,
                    base_timeout,
                )
                _CallRecord.open(tool_name, args, kwargs, caller).close(
                    "refused", reason="timeout_refused"
                )
                return _error_result(
                    {
                        "success": False,
                        "tool": tool_name,
                        "message": (
                            f"Invalid 'timeout': {_render_timeout(user_timeout)} "
                            "s is above "
                            f"{tool_name}'s budget of {base_timeout:g} s. Pass "
                            f"'timeout' at or below {base_timeout:g}, or raise "
                            f"the budget with tool_timeouts.{tool_name} in "
                            ".ivy-lsp.yaml."
                        ),
                    },
                    status=_outcome.ERROR,
                    reason="internal_error",
                )
            timeout = _runner_deadline(tool_name, kwargs)

            # --- Sidecar delegation ---
            async with _Heartbeat(
                mcp_ctx, tool_name, "delegated to the LSP sidecar", _hb_started
            ):
                sidecar_result = await _try_sidecar_delegation(
                    tool_name,
                    kwargs,
                    timeout,
                    call=(
                        _verify_call(fn, kwargs) if tool_name == "ivy_verify" else None
                    ),
                    ctx=ctx,
                )
            if sidecar_result is not None:
                return sidecar_result

            from ivy_lsp.infra.config import get_config

            # --- Ivy install gate (after delegation: this process's record) ---
            install_refusal, install_warning = _check_ivy_install(tool_name)
            if install_refusal is not None:
                _CallRecord.open(tool_name, args, kwargs, caller).close(
                    "refused", reason="install_gate"
                )
                return install_refusal

            # --- The workspace files, as the disk holds them now ---
            await _follow_workspace_files(ctx)

            sem = _ensure_semaphore()
            cfg = get_config()
            record = _CallRecord.open(tool_name, args, kwargs, caller)
            call_id = record.call_id
            # The call's id and waits reach every thread its work runs in:
            # the executors copy this context (ivy-lsp-performance 04, R6).
            scope = contextlib.ExitStack()
            scope.enter_context(call_context(call_id))
            waits = scope.enter_context(waits_scope())
            queue_ms: float | None = None

            # Ensure per-tool metrics bucket exists.
            if tool_name not in _tool_metrics:
                _tool_metrics[tool_name] = ToolMetrics()
            metrics = _tool_metrics[tool_name]

            start = time.monotonic()
            # Registered here, and completed first thing in this try's
            # finally, so every way out -- queue timeout, cancel, any
            # exception -- leaves the entry completed, never stuck running. A
            # call still waiting for a concurrency slot counts as running.
            in_flight.enter(call_id, tool_name, start)
            try:
                if cfg.debug_log:
                    logger.debug(
                        "[TOOL-START] %s call_id=%s timeout=%.1fs",
                        tool_name,
                        call_id,
                        timeout,
                    )

                sem_timeout = timeout * 0.5
                queued = time.monotonic()
                try:
                    # The wait nobody can currently see. A call can sit here for
                    # half its budget -- 450s on ivy_verify -- and to anyone
                    # watching, a queued call and a working one look identical.
                    async with _Heartbeat(
                        mcp_ctx,
                        tool_name,
                        "queued for a concurrency slot",
                        _hb_started,
                    ):
                        await asyncio.wait_for(sem.acquire(), timeout=sem_timeout)
                except asyncio.TimeoutError:
                    queue_ms = (time.monotonic() - queued) * 1000
                    metrics.timeout_count += 1
                    metrics.error_count += 1
                    logger.error(
                        "MCP tool %s timed out waiting for concurrency slot (%.1fs)",
                        tool_name,
                        sem_timeout,
                    )
                    record.close(
                        "incomplete",
                        queue_ms=queue_ms,
                        waits=waits,
                        reason="queue_timeout",
                    )
                    return _error_result(
                        _with_install_warning(
                            {
                                "success": False,
                                "message": f"Tool queued too long (>{sem_timeout:.0f}s). Other tools may be stuck.",
                                "timeout": True,
                                "tool": tool_name,
                            },
                            install_warning,
                        ),
                        status=_outcome.INCOMPLETE,
                        reason="queue_timeout",
                    )
                queue_ms = (time.monotonic() - queued) * 1000
                try:
                    # The one path where a tool body can name its own phase:
                    # it runs in this process, so `tool_phase` reaches the beat.
                    async with _Heartbeat(
                        mcp_ctx, tool_name, "running locally", _hb_started
                    ):
                        result = await _cancel_safe_wait_for(
                            fn(*args, **kwargs), timeout=timeout
                        )
                finally:
                    sem.release()

                # A verify result's compact strip and cut, after the run and
                # every cache hit alike, before either rendering reads it. The
                # whole output is preserved first, on the server that ran the
                # check, before a delegator's hand-back can trim it.
                if tool_name == "ivy_verify" and isinstance(result, dict):
                    verify_call = _verify_call(fn, kwargs)
                    _preserve_local_verify(result, ctx, verify_call)
                    _shape_local_verify(result, mcp_ctx, verify_call)

                # Before _format_result, so the rendered text and
                # structuredContent both carry the install warning.
                if install_warning is not None:
                    _attach_install_warning(tool_name, result, install_warning)

                # Inject workspace context metadata into dict results
                raw_dict = None
                if ctx is not None and isinstance(result, dict):
                    _ctx_meta = _context_for(ctx)
                    if _ctx_meta:
                        result["_context"] = _ctx_meta
                    raw_dict = result  # Capture before formatting
                elif isinstance(result, dict):
                    raw_dict = result

                result = _format_result(tool_name, result)

                if cfg.debug_log:
                    logger.debug(
                        "[TOOL-END] %s call_id=%s duration_ms=%.0f",
                        tool_name,
                        call_id,
                        (time.monotonic() - start) * 1000,
                    )
                record.close(
                    "ok",
                    queue_ms=queue_ms,
                    waits=waits,
                    result_type=type(result).__name__,
                    result=_summarize_for_log(result),
                )

                # The markdown is the reply; the dict rides along only on the
                # delegated hop, whose delegator re-renders from it.
                if raw_dict is not None and isinstance(result, str):
                    return CallToolResult(
                        content=[TextContent(type="text", text=result)],
                        structuredContent=_structured_for(raw_dict),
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
                record.close("cancelled", queue_ms=queue_ms, waits=waits)
                return _error_result(
                    _with_install_warning(
                        {
                            "success": False,
                            "message": f"Tool {tool_name} was cancelled.",
                            "cancelled": True,
                            "tool": tool_name,
                        },
                        install_warning,
                    ),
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
                record.close(
                    "timeout", queue_ms=queue_ms, waits=waits, timeout_s=timeout
                )
                return _error_result(
                    _with_install_warning(
                        {
                            "success": False,
                            "message": f"Tool timed out after {timeout:.0f}s",
                            "timeout": True,
                            "tool": tool_name,
                        },
                        install_warning,
                    ),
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
                    record.close(
                        "incomplete", queue_ms=queue_ms, waits=waits, reason="aborted"
                    )
                    return _error_result(
                        _with_install_warning(
                            {
                                "success": False,
                                "message": f"Internal concurrency error in {tool_name}. Please retry.",
                                "tool": tool_name,
                            },
                            install_warning,
                        ),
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
                record.close(
                    "error",
                    queue_ms=queue_ms,
                    waits=waits,
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
                return _error_result(
                    _with_install_warning(
                        {
                            "success": False,
                            "message": f"Internal error in {tool_name}: {exc}",
                            "tool": tool_name,
                        },
                        install_warning,
                    ),
                    status=_outcome.ERROR,
                    reason="internal_error",
                )
            finally:
                in_flight.exit(call_id)
                scope.close()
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
            "full_output": full_output,
            "_structured_for": _structured_for,
            "_cancel_safe_wait_for": _cancel_safe_wait_for,
            # The wrapper is rebuilt with these globals, so a helper it calls
            # that is missing here is a NameError at call time, not at import.
            "_Heartbeat": _Heartbeat,
            "tool_phase": tool_phase,
            "in_flight": in_flight,
            "_TOOL_METADATA": _TOOL_METADATA,
            "_try_sidecar_delegation": _try_sidecar_delegation,
            "_runner_deadline": _runner_deadline,
            "_render_timeout": _render_timeout,
            "_check_ivy_install": _check_ivy_install,
            "_follow_workspace_files": _follow_workspace_files,
            "_attach_install_warning": _attach_install_warning,
            "_with_install_warning": _with_install_warning,
            "_verify_call": _verify_call,
            "_preserve_local_verify": _preserve_local_verify,
            "_shape_local_verify": _shape_local_verify,
            "_context_for": _context_for,
            "_CallRecord": _CallRecord,
            "caller_fields": caller_fields,
            "call_context": call_context,
            "waits_scope": waits_scope,
            "contextlib": contextlib,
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
        # AFTER update_wrapper, which copies fn's __annotations__ over the
        # wrapper's -- doing this first would silently lose it.
        #
        # This is how all 21 tools get a FastMCP Context without any of them
        # declaring one. FastMCP finds the context parameter by scanning
        # annotations (`find_context_parameter`), and excludes that name when
        # it builds the schema (`skip_names=[context_kwarg]`) -- measured:
        # `context_kwarg = mcp_ctx`, schema properties unchanged, so the model
        # never sees it and cannot pass it. The matching `kwargs.pop` at the
        # top of _wrapper is what keeps it from reaching the tool body.
        wrapper.__annotations__ = {**fn.__annotations__, "mcp_ctx": Context}
        return wrapper

    if _fn is not None:
        return _decorator(_fn)
    return _decorator


def inject_counted_text(result: Any, report: dict) -> None:
    """Name the files this server counts from text the disk does not hold.

    Adds ``unsaved_documents`` (open documents, with the client's version) and
    ``changed_on_disk`` (files changed on disk after the server read them), each
    only when *report* holds some, with one warning for each. The counts and
    the outcome are left as they are.

    Args:
        result: A tool result dict; anything else is left untouched.
        report: What ``ToolContext.counted_text_report`` returned.
    """
    if not isinstance(result, dict) or not report:
        return
    warnings = []
    unsaved = report.get("unsaved_documents")
    if unsaved:
        result["unsaved_documents"] = unsaved
        named = ", ".join(f"{d['path']} (version {d['version']})" for d in unsaved)
        pronoun = "it" if len(unsaved) == 1 else "them"
        warnings.append(
            f"This server's counts include unsaved text of {named}; save or close "
            f"{pronoun}, or start a fresh session."
        )
    changed = report.get("changed_on_disk")
    if changed:
        result["changed_on_disk"] = changed
        named = ", ".join(d["path"] for d in changed)
        warnings.append(
            "This server's counts include text read before these files changed on "
            f"disk: {named}; start a fresh session."
        )
    if warnings:
        result.setdefault("warnings", []).extend(warnings)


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


class _DedentedToolRegistrar:
    """Proxy for the FastMCP app that registers dedented tool descriptions.

    FastMCP's ``.tool()`` decorator sends the raw handler docstring to the
    client as the tool's description (``func_doc = description or
    fn.__doc__ or ""`` in ``mcp/server/fastmcp/tools/base.py``). Every
    handler under ``ivy_lsp/mcp/tools/`` is nested eight spaces deep, so
    that raw docstring spends most of a client's 2,048-char description
    budget on indentation rather than content.

    This proxy is handed to every ``register_*`` function in *mcp*'s place.
    Its ``.tool()`` computes ``inspect.cleandoc(fn.__doc__ or "")`` and
    passes that as ``description``, unless the caller already passed one
    explicitly. It also passes ``structured_output=False`` unless the caller
    set it: a stdio reply carries no ``structuredContent``, and FastMCP would
    reject every reply of a tool that declares an output schema, as it did
    ``ivy_iut_test``'s ``dict[str, Any]`` (engine-landing 395). Every other
    attribute forwards to the wrapped app unchanged, so every handler stays
    spelled ``@mcp.tool(...)``.
    """

    def __init__(self, mcp: Any) -> None:
        """Wrap *mcp*, the real FastMCP app.

        Args:
            mcp: The FastMCP instance to wrap.
        """
        self._mcp = mcp

    def tool(self, *args: Any, **kwargs: Any) -> Callable[[Any], Any]:
        """Return a decorator that registers *fn* with a dedented description.

        Args:
            *args: Forwarded to the wrapped app's ``.tool()``.
            **kwargs: Forwarded to the wrapped app's ``.tool()``. If
                ``description`` or ``structured_output`` is already present,
                it is left as given.

        Returns:
            A decorator that registers the handler on the wrapped app.
        """

        def decorator(fn: Any) -> Any:
            if "description" not in kwargs:
                kwargs["description"] = inspect.cleandoc(fn.__doc__ or "")
            # A stdio reply carries no structuredContent (154), so no
            # tool may declare an output schema FastMCP would check it
            # against.
            kwargs.setdefault("structured_output", False)
            return self._mcp.tool(*args, **kwargs)(fn)

        return decorator

    def __getattr__(self, name: str) -> Any:
        """Forward any attribute other than ``tool`` to the wrapped app."""
        return getattr(self._mcp, name)


def register_all_tools(mcp: Any, ctx: ToolContext) -> None:
    """Register every MCP tool group on *mcp* using shared *ctx*.

    Wraps *mcp* once in a :class:`_DedentedToolRegistrar` so every
    handler's registered description is the dedented docstring rather
    than the raw, indented one FastMCP would otherwise send to the
    client. No handler file changes: every handler stays ``@mcp.tool()``.
    """
    registrar = _DedentedToolRegistrar(mcp)
    register_verification_tools(registrar, ctx)
    register_analysis_tools(registrar, ctx)
    register_traceability_tools(registrar, ctx)
    register_readback_tools(registrar, ctx)
    register_search_tools(registrar, ctx)
    register_visualization_tools(registrar, ctx)
    register_pattern_tools(registrar, ctx)
    register_quality_tools(registrar, ctx)
    register_workspace_tools(registrar, ctx)
    register_propagation_tools(registrar, ctx)
    register_iut_testing_tools(registrar, ctx)
    register_workflow_state_tools(registrar, ctx)
    register_rfc_tools(registrar, ctx)
    register_assumption_tools(registrar, ctx)


__all__ = [
    "ToolMetrics",
    "error_response",
    "get_tool_metadata",
    "get_tool_metrics",
    "inject_dispatch_key",
    "register_all_tools",
    "register_assumption_tools",
    "register_workspace_tools",
    "safe_tool",
]
