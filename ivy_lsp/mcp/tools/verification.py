"""Verification tools: ivy_verify, ivy_compile, ivy_model_info."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from pydantic import Field

from ivy_lsp.core.environment import ivy_entry_importable
from ivy_lsp.core.verification import detect_isolates_for_file
from ivy_lsp.core.verification import run_ivy_check as shared_ivy_check
from ivy_lsp.core.verification import run_ivy_compile as shared_ivy_compile
from ivy_lsp.core.verification import run_ivy_show as shared_ivy_show
from ivy_lsp.infra.observability import trace_tool
from ivy_lsp.infra.utils.ivy_output import extract_error_summary, parse_ivy_output
from ivy_lsp.infra.utils.validation import validate_ivy_param as _validate_ivy_param
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import (
    error_response,
    inject_scope_metadata,
    safe_tool,
    tool_phase,
)
from ivy_lsp.mcp.tools._helpers import (
    _typed,
    identifier_problem,
    resolve_effective_protocol,
    resolve_scope,
    validated_path_or_error,
)
from ivy_lsp.mcp.tools.verification_cache import (
    FAN_OUT_CACHE_SLOT,
    INDEX_DIR_NAME,
    CacheEntry,
    IncludeClosure,
    append_fingerprint,
    cache_is_fresh,
    cache_per_isolate_results,
    content_sha_for,
    create_cache,
    evict_oldest,
    get_cache_summary,
    get_file_mtime,
    resolve_include_closure,
)
from ivy_lsp.mcp.tools.workflow_state import _resolve_protocol_dir

logger = logging.getLogger(__name__)

#: Fold order for a fan-out's per-isolate outcomes, most severe first. A
#: refutation outranks an unfinished neighbour: FAIL is a fact about the model
#: that no amount of unfinished work elsewhere can undo, and collapsing it into
#: the timeout would send the caller to ``retry_with_budget`` for a defect a
#: longer budget cannot fix. The timed-out isolate is not lost either -- it is
#: named in ``evidence.unevaluated``, the field built for exactly this.
_STATUS_RANK = {
    _outcome.FAIL: 0,
    _outcome.INCOMPLETE: 1,
    _outcome.VACUOUS: 2,
    _outcome.PASS: 3,
}

#: Ivy's name for the top-level scope, the one a whole-file ``ivy_check``
#: attempts and a fan-out never does. ``detect_isolates_for_file`` reads declared
#: symbols and ``this`` is not one, so no fan-out can ever have it as a subject.
#: A fan-out therefore always names it in ``evidence.unevaluated`` -- the field
#: the contract documents as what makes "56 passed, 0 failed" self-refuting.
#: Without it a fan-out PASS was silent about a scope it had not attempted.
_TOP_LEVEL_SCOPE = "this"


def _fingerprint_status(result: dict) -> str:
    """The status to date this result under in the fingerprint ledger.

    Prefers the outcome contract's own word when the envelope is present.
    Falls back to ``SUCCESS``/``FAILURE``, which describe the *tool call* --
    never ``PASS``, which would mint a verification verdict for a tool
    (``ivy_compile``) that evaluated no check. A fingerprint dates a result;
    it must not upgrade one.
    """
    status = (result.get("outcome") or {}).get("status")
    if isinstance(status, str) and status:
        return status
    return "SUCCESS" if result.get("success") else "FAILURE"


def _record_fingerprint(
    ctx: Any,
    relative_path: str,
    key: tuple[str, str | None],
    entry: CacheEntry,
    *,
    tool: str,
    result: dict,
) -> None:
    """Persist one result's freshness fingerprint, or log why it could not be.

    The protocol is derived from the file's own path, never from the active
    workspace: verifying a bgp file while the workspace is set to quic must
    date bgp's result, not quic's. Uses the same resolver pair the verify
    journal uses, so a file the journal cannot place is one this cannot
    either -- one rule, not two.

    Never raises. `append_fingerprint` is deliberate about telling "recorded"
    from "silently dropped", but a ledger is an observability artefact and a
    failure to write one must not cost a verification that may have taken ten
    minutes.

    Args:
        ctx: The tool context, for ``root`` and ``workspace_context``.
        relative_path: The path the caller asked about, used to place the
            protocol.
        key: The ``(abs_path, isolate)`` pair the result was cached under.
        entry: The cache entry holding the closure fingerprint.
        tool: Name of the tool that produced *result*.
        result: The result being dated, read only for its status.
    """
    protocol = resolve_effective_protocol(
        None, relative_path, getattr(ctx, "workspace_context", None)
    )
    problem = identifier_problem("protocol", protocol) if protocol else None
    if problem is not None:
        logger.warning(
            "[fingerprint] not recorded for %s: the protocol inferred from its "
            "path is unusable. %s",
            relative_path,
            problem,
        )
        return
    protocol_dir = _resolve_protocol_dir(ctx, protocol)
    if protocol_dir is None:
        logger.debug(
            "[fingerprint] no protocol dir for %s; not recorded", relative_path
        )
        return
    try:
        append_fingerprint(
            os.path.join(protocol_dir, INDEX_DIR_NAME),
            key,
            entry,
            tool=tool,
            status=_fingerprint_status(result),
        )
    except OSError as exc:
        logger.warning("[fingerprint] could not record %s: %s", relative_path, exc)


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

    A fan-out result is skipped for a third reason: its outcome is folded from
    the per-isolate outcomes by `_fold_fan_out_outcome`, and recomputing one
    from the merged ``check_results`` would read the merged dict as a single
    run. ``compute_verify_outcome`` tests ``timed_out`` before it reads a
    single check, so one stalled isolate would erase a refutation another
    isolate proved.

    Args:
        result: The dict the handler is about to return.
        isolate: The run's ``isolate=`` argument, if any.

    Returns:
        The same dict, for use in a return expression.
    """
    if result.get("fan_out"):
        return result
    if "check_results" in result:
        result["outcome"] = _outcome.compute_verify_outcome(result, isolate)
    return result


def _enrich_counterexample(result: dict) -> None:
    """Attach a parsed counterexample to a failing run, in place.

    Args:
        result: One ``run_ivy_check`` result. Left untouched when the run
            succeeded or its output carries no counterexample.
    """
    if result.get("success", True):
        return
    from ivy_lsp.infra.utils.counterexample_parser import parse_counterexample

    cex = parse_counterexample(result.get("raw_output", ""))
    if cex is None:
        return
    from ivy_lsp.infra.utils.counterexample_formatter import format_counterexample

    result["counterexample"] = cex
    result["counterexample_trace"] = format_counterexample(cex)


async def _detect_isolates(
    ctx: Any, abs_path: str, closure: IncludeClosure
) -> list[str] | None:
    """Name the isolates declared by a file and everything it includes.

    Ivy's declared ``isolate`` boundary is the model's own unit of independent
    attack, which is what makes it the unit to fan out over. The closure is
    searched too, not just the entry file: an entry point typically declares
    none of its own and includes the stack that does.

    Detection is skipped unless the model is **already built**, which is what
    ``state == "ready"`` means: on the MCP wiring ``ctx.get_model`` is
    ``LazyAsyncBuilder.get``, and that performs the full build in the
    ``not_built`` state -- including the first call after
    ``invalidate_caches()``, which clears the value and so reports
    ``not_built`` again. A verify is the wrong place to pay for that: the wait
    falls inside ``safe_tool``'s budget but is charged neither to the caller's
    ``timeout`` nor to the fan-out deadline, which starts afterwards.

    ``"ready"`` only, therefore -- not the ``("ready", "not_built")`` pair
    ``_helpers.get_model_if_ready`` admits, which would gate out exactly the two
    states (``building`` and a failed build's cooldown) where the builder
    already returns immediately, and let through the one state that blocks. The
    shared helper is left alone deliberately: tightening it would change
    ``ivy_traceability``'s behaviour too, and it lives in a file another session
    is currently editing.

    Args:
        ctx: The MCP ToolContext, for its semantic model.
        abs_path: Absolute path of the entry file.
        closure: The entry file's include closure.

    Returns:
        Isolate and extract names in discovery order, deduplicated; ``[]`` when
        the model was read and this file's closure declares none; or ``None``
        when the model could not be read at all, so nothing was asked. Both
        empty answers leave the caller to run the whole file, never to verify
        nothing -- but they are different facts and the caller says so
        differently. Collapsing them told the caller "this file declares no
        isolate" whenever the model happened to be unbuilt, which is a claim
        about the file that nothing had checked.
    """
    try:
        if (ctx.get_model_status() or {}).get("state") != "ready":
            logger.debug("[ivy_verify] model not built; skipping isolate detection")
            return None
        model = await ctx.get_model()
    except Exception:  # a model miss must not fail the verification
        logger.debug("[ivy_verify] no semantic model for isolate detection")
        return None
    if model is None or not hasattr(model, "get_nodes_in_file"):
        return None

    paths: list[str] = []
    for path in [abs_path, *sorted(closure.mtimes)]:
        for candidate in (path, os.path.realpath(path)):
            if candidate not in paths:
                paths.append(candidate)

    names: list[str] = []
    for path in paths:
        try:
            nodes = model.get_nodes_in_file(path)
        except Exception:
            logger.warning(
                "[ivy_verify] could not read isolates from %s", path, exc_info=True
            )
            continue
        symbols = [
            {"name": getattr(n, "name", None), "kind": getattr(n, "kind", None)}
            for n in nodes
        ]
        for name in detect_isolates_for_file(symbols):
            if name and name not in names:
                names.append(name)
    return names


async def _run_isolates(
    run_one: Callable[[str, float], Awaitable[dict]],
    isolates: list[str],
    total_budget: float,
) -> tuple[list[tuple[str, float, dict]], list[str]]:
    """Run each isolate under its fair share of one total budget.

    The share is ``remaining / isolates_left``, recomputed before each run. The
    property that buys is the one this exists for: a stalling isolate cannot
    spend the budget of the isolates after it, which is what the 600-second
    whole-file wall does.

    It does **not** bound the fan-out's wall time by *total_budget*. The
    deadline is only tested *between* runs, and a run can overshoot its granted
    share on its own: ``run_ivy_subprocess`` acquires the global concurrency
    semaphore before its per-run ``wait_for`` starts, so a sub-run's wall time
    is semaphore-wait plus its budget. A fan-out makes N such acquisitions where
    a whole-file run made one, so it is *more* exposed to the ``safe_tool``
    decorator's own budget (``max(900, timeout + 30)``), not less. What handles
    the overshoot is the fold, not the schedule: an isolate the deadline never
    reached is named in ``evidence.unevaluated`` and denies the fan-out a PASS.

    Runs are sequential. Ivy spawns a solver per run, and the verdicts are
    worth more than the overlap: an ordered sequence is what lets the budget be
    re-divided from what the previous isolate actually spent.

    Args:
        run_one: Coroutine function taking ``(isolate, budget_seconds)``.
        isolates: The isolates to verify, in order.
        total_budget: Seconds the whole fan-out may spend.

    Returns:
        ``(runs, skipped)`` -- ``runs`` holds ``(isolate, budget, result)`` for
        each isolate that ran, in order; ``skipped`` names the tail the budget
        never reached.
    """
    runs: list[tuple[str, float, dict]] = []
    deadline = time.monotonic() + total_budget
    # The clear is in a finally because this loop has two exits. Leaving the
    # phase set on the budget-exhausted return would keep "isolate 4 of 16" on
    # the spinner for the whole tail of the call -- the merge, the cache write,
    # the fingerprint -- naming an isolate that finished long before.
    try:
        for index, isolate in enumerate(isolates):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return runs, list(isolates[index:])
            budget = remaining / (len(isolates) - index)
            # The only place any tool tells the progress heartbeat what it is
            # actually doing. A count of isolates finished is work done, not
            # time spent, which is the one kind of ratio that belongs in a
            # progress reading. It reaches the spinner only when this fan-out
            # runs in the same process as the beat -- `fan_out=True` and no
            # sidecar up. Its usual absence is by construction, not a defect.
            tool_phase.set(f"isolate {index + 1} of {len(isolates)}")
            runs.append((isolate, budget, await run_one(isolate, budget)))
        return runs, []
    finally:
        tool_phase.set(None)


def _unevaluated_entry(isolate: str) -> dict:
    """A check-results summary entry for an isolate that evaluated nothing.

    Shaped like ``parse_check_results`` output, including the ``by_type`` map
    ``extract_error_summary`` indexes into. Zero passed and zero failed is how
    the rest of the stack already spells "listed but never evaluated": it is
    what ``check_evaluated`` tests, so the journal writes no verdict for it and
    ``unevaluated_isolates`` names it.

    Args:
        isolate: The isolate that produced no verdict.

    Returns:
        One summary entry.
    """
    return {"name": isolate, "passed": 0, "failed": 0, "by_type": {}}


def _fold_fan_out_outcome(
    per_isolate: list[tuple[str, dict]], skipped: list[str]
) -> dict:
    """Fold N per-isolate outcomes into the one outcome ivy_verify returns.

    Severity follows `_STATUS_RANK`: FAIL, then INCOMPLETE, then VACUOUS, then
    PASS. Every isolate that reached no verdict of its own -- timed out,
    aborted, or never started because the budget ran out -- is named in
    ``evidence.unevaluated``, so a PASS or a FAIL can never be read as a
    statement about isolates nobody checked.

    Args:
        per_isolate: ``(isolate, outcome)`` for each isolate that ran.
        skipped: Isolates the budget never reached.

    Returns:
        A validated outcome envelope carrying ``mode: "fan_out"``.

    Raises:
        ContractViolation: If the fold produced an outcome that cannot be
            true. Raised by ``outcome.validate``, never caught here: a
            composed verdict nobody can justify must not reach a caller.
    """
    evaluated = discharged = refuted = checks_skipped = 0
    subjects: list[str] = []
    unevaluated: list[str] = []
    details: list[str] = []
    status = _outcome.PASS
    reason: str | None = None

    for _name, out in per_isolate:
        ev = out.get("evidence") or {}
        evaluated += ev.get("evaluated", 0)
        discharged += ev.get("discharged", 0)
        refuted += ev.get("refuted", 0)
        checks_skipped += ev.get("skipped", 0)
        for subject in ev.get("subjects") or []:
            if subject not in subjects:
                subjects.append(subject)
        for name in ev.get("unevaluated") or []:
            if name not in unevaluated:
                unevaluated.append(name)
        sub_status = out.get("status")
        if _STATUS_RANK.get(sub_status, 0) < _STATUS_RANK.get(status, 3):
            status, reason = sub_status, out.get("reason")
        if sub_status != _outcome.PASS:
            details.append(f"{_name}: {out.get('reason')}")

    # Second pass: an isolate whose own run named it nowhere evaluated nothing.
    # Done after the first so a later isolate's subjects still count.
    for name, _out in per_isolate:
        if name not in subjects and name not in unevaluated:
            unevaluated.append(name)
    for name in skipped:
        if name not in unevaluated:
            unevaluated.append(name)
    if skipped:
        details.append(f"{len(skipped)} isolate(s) skipped: budget exhausted")
    # The top-level scope is never a fan-out subject, so a fan-out must say so
    # rather than let a PASS over the declared isolates read as a verdict on the
    # whole file. See `_TOP_LEVEL_SCOPE`.
    if _TOP_LEVEL_SCOPE not in unevaluated and _TOP_LEVEL_SCOPE not in subjects:
        unevaluated.append(_TOP_LEVEL_SCOPE)

    if not per_isolate:
        # The budget was gone before the first isolate started. Nothing was
        # evaluated, so PASS is not available and INCOMPLETE is the truth.
        status, reason = _outcome.INCOMPLETE, "timeout"
    elif skipped and status == _outcome.PASS:
        # Isolates nobody checked cannot ride the PASS of the ones that ran.
        # They are already named in ``unevaluated``, but a status of PASS beside
        # a populated ``isolates_skipped`` is a contradictory envelope, and it is
        # the ``success: True`` that a caller branches on. INCOMPLETE says the
        # true thing -- part of the scope was never reached -- and its action,
        # retry_with_budget, is exactly the right one here.
        status, reason = _outcome.INCOMPLETE, "timeout"

    out = _outcome.make(
        "ivy_verify",
        status,
        reason=reason,
        detail="; ".join(details),
        evidence_=_outcome.evidence(
            "checks",
            evaluated=evaluated,
            discharged=discharged,
            refuted=refuted,
            skipped=checks_skipped,
            subjects=subjects,
            unevaluated=unevaluated,
        ),
        mode="fan_out",
    )
    out["partial"] = _outcome.is_partial(reason)
    _outcome.validate(out)
    return out


def _merge_fan_out(runs: list[tuple[str, float, dict]], skipped: list[str]) -> dict:
    """Compose one ``ivy_verify`` result from N per-isolate runs.

    An interrupted run contributes a zero-count summary entry and none of its
    check totals. Its partial output is deliberately not mined: a PASS derived
    from half a run would close an open counterexample falsely, which is the
    same rule ``_partial_verify`` and ``verify_result_events`` already apply to
    a whole-file run that died.

    Args:
        runs: ``(isolate, budget, result)`` for each isolate that ran.
        skipped: Isolates the budget never reached.

    Returns:
        A ``run_ivy_check``-shaped dict with the fan-out's own fields added:
        ``fan_out``, ``isolates``, ``isolates_skipped``, ``isolate_budgets``
        and the folded ``outcome``.
    """
    per_isolate: list[tuple[str, dict]] = []
    diagnostics: list[dict] = []
    summary: list[dict] = []
    failed_checks: list[dict] = []
    raw_parts: list[str] = []
    error_bits: list[str] = []
    budgets: dict[str, float] = {}
    total = passed = failed = 0
    duration = 0.0

    for isolate, budget, sub in runs:
        budgets[isolate] = round(budget, 2)
        out = _outcome.compute_verify_outcome(sub, isolate)
        per_isolate.append((isolate, out))
        duration += sub.get("duration_seconds") or 0.0
        diagnostics.extend(sub.get("diagnostics") or [])
        raw = sub.get("raw_output") or ""
        if raw:
            raw_parts.append(f"=== isolate {isolate} ===\n{raw}")
        if out["status"] != _outcome.PASS:
            error_bits.append(f"{isolate}: {out.get('detail') or out['status']}")
        if out["status"] == _outcome.INCOMPLETE:
            summary.append(_unevaluated_entry(isolate))
            continue
        checks = sub.get("check_results") or {}
        total += checks.get("total", 0)
        passed += checks.get("passed", 0)
        failed += checks.get("failed", 0)
        summary.extend(checks.get("isolate_summary") or [])
        failed_checks.extend(checks.get("failed_checks") or [])

    for isolate in skipped:
        summary.append(_unevaluated_entry(isolate))

    outcome = _fold_fan_out_outcome(per_isolate, skipped)
    return {
        "success": outcome["status"] == _outcome.PASS,
        "diagnostics": diagnostics,
        "diagnostic_count": len(diagnostics),
        "error_summary": "; ".join(error_bits),
        "check_results": {
            "total": total,
            "passed": passed,
            "failed": failed,
            "isolate_summary": summary,
            "failed_checks": failed_checks,
        },
        "raw_output": "\n".join(raw_parts),
        "duration_seconds": round(duration, 2),
        "fan_out": True,
        "isolates": [isolate for isolate, _b, _r in runs] + list(skipped),
        "isolates_skipped": list(skipped),
        "isolate_budgets": budgets,
        "outcome": outcome,
    }


def register_verification_tools(mcp: Any, ctx: Any) -> None:
    """Register verification-related MCP tools."""
    _verify_cache, _verify_cache_lock, _verify_in_flight = create_cache()

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_verify(
        relative_path: Annotated[
            str, Field(description="Relative path to the .ivy file to check.")
        ],
        isolate: Annotated[
            str | None,
            Field(description="Optional isolate name to check in isolation."),
        ] = None,
        use_cache: Annotated[
            bool,
            Field(
                description="When True, return the cached result if one is "
                "available."
            ),
        ] = False,
        compact: Annotated[
            bool,
            Field(
                description="When True (default), strip raw_output; the "
                "structured counterexample and its counterexample_trace "
                "summary are kept."
            ),
        ] = True,
        scope: Annotated[
            str,
            Field(
                description="Optional test scope name; when the workspace "
                "context has a matching scope, the result summary names it. "
                "Empty (default) means no scoping."
            ),
        ] = "",
        timeout: Annotated[
            float,
            Field(
                description="Maximum seconds to wait for ivy_check (default "
                "120); models with many isolates may need longer. Under "
                "fan_out it is the budget for the whole fan-out, shared "
                "between the isolates. A value above the tool's effective "
                "budget (900 s by default; tool_timeouts.ivy_verify in "
                ".ivy-lsp.yaml raises it) is refused."
            ),
        ] = 120.0,
        fan_out: Annotated[
            bool,
            Field(
                description="When True and no isolate is named, verify each "
                "declared isolate in its own run with a fair share of "
                "timeout; the result names every isolate that reached no "
                "verdict. Ignored with isolate=."
            ),
        ] = False,
        protocol: Annotated[
            str | None,
            Field(
                description="Where this run's verify_result rows are "
                'journalled: the workflow\'s protocol, or "plugin". Never '
                "derived from relative_path; omitted means not journalled, "
                "and warnings say so."
            ),
        ] = None,
    ) -> dict:
        """Runs ivy_check on an Ivy file to verify formal properties.

        Returns: {success, diagnostics: [{file, line, severity, message}], check_results, cached, duration_seconds, warnings?, journal_event_ids?, journal_protocol_dir?}

        Run ivy_compile first to catch compilation errors. For fast structural lint, use ivy_diagnostics mode=structural.

        IMPORTANT: verification takes 30s-10min depending on model complexity. Use compact=True (default) to reduce output size.
        """
        # Importability, not PATH: the runner launches `sys.executable -c
        # "from ivy.ivy_check import main"` (core/verification.py's
        # _ivy_entry_command), so a console script on PATH is never used. A
        # broken ivy package reads as not importable (with a WARNING), so this
        # stays an environment_missing ERROR rather than an internal_error.
        if not ivy_entry_importable("ivy_check"):
            return _typed(
                error_response(
                    "ivy.ivy_check is not importable by this server's "
                    f"interpreter ({sys.executable}). ivy_verify runs Ivy in "
                    "that interpreter, so Ivy must be installed into it."
                ),
                "ivy_verify",
                _outcome.ERROR,
                "environment_missing",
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
                "fan_out": fan_out,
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

            # A fan-out and a whole-file run over the same file are different
            # verifications over different scopes, so they get different keys.
            # Sharing ``(abs_path, None)`` let a plain request be answered from
            # cache with a fan-out's PASS -- for the top-level scope, which a
            # fan-out never attempts. The slot is chosen so no real isolate name
            # can produce it; see `FAN_OUT_CACHE_SLOT`.
            #
            # Keyed on what the caller *asked for*, not on what fan-out turned
            # out to do: detection happens after the run is claimed. A fan-out
            # that degrades to a whole-file run therefore stores that result in
            # the fan-out slot, where a later fan-out request finds a verdict
            # over a wider scope than it asked for -- never a narrower one.
            entry_slot = FAN_OUT_CACHE_SLOT if fan_out and isolate is None else isolate
            cache_key = (abs_path, entry_slot)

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

            # Everything from here to the cache write runs inside the try, so
            # the in-flight slot claimed above is released on every path. The
            # closure walk and the isolate detection both touch the filesystem
            # and the semantic model; a raise from either used to leave the key
            # claimed, and the next caller for this file would then wait out
            # the full 60-second dedup poll for a run that had already died.
            runs: list[tuple[str, float, dict]] = []
            try:
                # Sampled before the run for the same reason as the digest
                # above, and now also because fan-out needs the closure to find
                # the isolates. An include edited mid-run then shows up as a
                # mismatch and forces a re-verification instead of being
                # recorded as the state the verdict was proved against.
                closure = resolve_include_closure(abs_path, ctx.include_resolver)

                fan_out_isolates: list[str] = []
                fan_out_skipped_reason: str | None = None
                if fan_out:
                    if isolate is not None:
                        fan_out_skipped_reason = (
                            "isolate= names one isolate already; fan-out "
                            "divides a whole-file run"
                        )
                    else:
                        detected = await _detect_isolates(ctx, abs_path, closure)
                        if detected is None:
                            # Never say "this file declares none" on the
                            # strength of a model nobody read. That is a claim
                            # about the file, and no one checked it.
                            fan_out_skipped_reason = (
                                "the semantic model is not built, so this "
                                "file's isolates could not be read"
                            )
                        elif not detected:
                            fan_out_skipped_reason = (
                                "no isolate is declared by this file or its includes"
                            )
                        else:
                            fan_out_isolates = detected

                def _store(key_isolate: str | None, payload: dict) -> CacheEntry:
                    """Cache one result. Caller must hold ``_verify_cache_lock``.

                    Returns the entry it stored, so the caller can persist its
                    fingerprint without rebuilding one that might differ.
                    """
                    entry = CacheEntry(
                        result=dict(payload),
                        file_mtime=get_file_mtime(abs_path),
                        include_mtimes=dict(closure.mtimes),
                        content_sha=content_sha,
                        closure_complete=closure.complete,
                    )
                    _verify_cache[(abs_path, key_isolate)] = entry
                    evict_oldest(_verify_cache)
                    return entry

                # Phase 2: Run subprocess WITHOUT holding lock
                if fan_out_isolates:

                    async def _run_one(iso: str, budget: float) -> dict:
                        sub = await shared_ivy_check(
                            filepath=abs_path,
                            isolate=iso,
                            staging_dir=ctx.staging_dir,
                            resolver=ctx.include_resolver,
                            timeout=budget,
                        )
                        _enrich_counterexample(sub)
                        return sub

                    runs, skipped = await _run_isolates(
                        _run_one, fan_out_isolates, timeout
                    )
                    result = _merge_fan_out(runs, skipped)
                else:
                    result = await shared_ivy_check(
                        filepath=abs_path,
                        isolate=isolate,
                        staging_dir=ctx.staging_dir,
                        resolver=ctx.include_resolver,
                        timeout=timeout,
                    )
                    _enrich_counterexample(result)
                    if fan_out:
                        result["fan_out"] = False
                        result["fan_out_skipped_reason"] = fan_out_skipped_reason

                result["cached"] = False
                if not closure.complete:
                    # Say why this file will never report ``cached: true``.
                    # Without this the only trace was a debug log, so a file
                    # with a chronically unresolvable include -- or any verify
                    # during the window before the indexer's resolver exists --
                    # re-ran forever with no observable reason.
                    result["include_closure_complete"] = False
                    if closure.unresolved:
                        result["unresolved_includes"] = list(closure.unresolved)

                # Phase 3: Write to cache under lock
                async with _verify_cache_lock:
                    # A fan-out sub-run is a real (file, isolate) verification,
                    # so it is stored the way an explicit isolate= call stores
                    # one -- with its own check_results, which the synthesised
                    # entries below never carry.
                    for iso, _budget, sub in runs:
                        _store(iso, sub)
                    entry_stored = _store(entry_slot, result)

                    # Date the result the caller is about to receive. One
                    # record per call, for the entry slot only: a fan-out's
                    # sub-runs are cached individually, but the caller
                    # received one result and it is that result a reader asks
                    # about. Inside the lock, because the fingerprint must be
                    # the entry that was actually stored.
                    _record_fingerprint(
                        ctx,
                        relative_path,
                        (abs_path, entry_slot),
                        entry_stored,
                        tool="ivy_verify",
                        result=result,
                    )

                    if isolate is None:
                        # Also mine any `isolate X: PASS` status lines, which
                        # can name isolates no run was launched for. Entries
                        # already stored above are left alone.
                        cache_per_isolate_results(
                            _verify_cache,
                            abs_path,
                            result.get("raw_output", ""),
                            result,
                            include_mtimes=closure.mtimes,
                            content_sha=content_sha,
                            closure_complete=closure.complete,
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

            from ivy_lsp.mcp.tools import verify_journal

            # Each fan-out sub-run is journalled on its own, never the merged
            # dict. ``verify_result_events`` reads the merged shape as one run:
            # a single unfinished isolate makes it INCOMPLETE, and an
            # INCOMPLETE run with no isolate= requested yields one event under
            # ALL_ISOLATES -- so journalling the merge would replace every
            # verdict the other isolates did reach with one run-level word, on
            # the surface the hooks read.
            journal_warnings: list[str] = []
            if runs:
                for iso, _budget, sub in runs:
                    journal_warnings.extend(
                        verify_journal.journal_verify_result(
                            ctx, relative_path, iso, sub, protocol
                        )
                    )
                    # The writer records what it wrote on the sub-run dict it
                    # was handed; the merged result is what the caller (and the
                    # stamping hook) sees, so lift the ids onto it.
                    if sub.get("journal_event_ids"):
                        result.setdefault("journal_event_ids", []).extend(
                            sub["journal_event_ids"]
                        )
                        result["journal_protocol_dir"] = sub["journal_protocol_dir"]
                # One cause -- no active workflow, say -- yields the identical
                # warning once per isolate. Saying it N times tells the caller
                # nothing the first one did not.
                journal_warnings = list(dict.fromkeys(journal_warnings))
            else:
                journal_warnings = verify_journal.journal_verify_result(
                    ctx, relative_path, isolate, result, protocol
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
        # ivyc is ivy.ivy_to_cpp's entry. With an executor configured, this
        # skips the local-module probe only: the Docker path below also needs
        # ctx.base_path, and it may still fall back to the local subprocess
        # (on ImportError, ConnectionError, OSError or RuntimeError).
        if ctx.executor is None and not ivy_entry_importable("ivy_to_cpp"):
            return _typed(
                error_response(
                    "ivy.ivy_to_cpp is not importable by this server's "
                    f"interpreter ({sys.executable}), and no Docker image is "
                    "configured. Without Docker, ivy_compile runs Ivy in that "
                    "interpreter, so Ivy must be installed into it."
                ),
                "ivy_compile",
                _outcome.ERROR,
                "environment_missing",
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

            # Sampled before the run for the reason ivy_verify states at its
            # own sampling site: a compile can take minutes, and an include
            # edited while it runs must show up as a mismatch rather than be
            # recorded as the state the result was produced against.
            _compile_closure = resolve_include_closure(abs_path, ctx.include_resolver)
            _compile_sha = content_sha_for(abs_path)

            def _date_compile(payload: dict) -> None:
                """Fingerprint a finished compile, so a hook can tell if it is stale.

                The iron law is written about "a tool result", not about
                verification alone -- and ``ivy_compile`` is, in practice, the
                only tool of the two that completes on a real target, so
                without this the ledger would be empty wherever it matters.
                """
                _record_fingerprint(
                    ctx,
                    relative_path,
                    (abs_path, isolate),
                    CacheEntry(
                        result={},
                        file_mtime=get_file_mtime(abs_path),
                        include_mtimes=dict(_compile_closure.mtimes),
                        content_sha=_compile_sha,
                        closure_complete=_compile_closure.complete,
                    ),
                    tool="ivy_compile",
                    result=payload,
                )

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
                    _date_compile(compile_result_dict)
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

            _date_compile(result)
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
        if not ivy_entry_importable("ivy_show"):
            return _typed(
                error_response(
                    "ivy.ivy_show is not importable by this server's "
                    f"interpreter ({sys.executable}). ivy_model_info runs Ivy "
                    "in that interpreter, so Ivy must be installed into it."
                ),
                "ivy_model_info",
                _outcome.ERROR,
                "environment_missing",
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
            redirect_failure: str | None = None
            if not isolate:
                try:
                    graph = await ctx.get_req_graph()
                    if graph is None:
                        redirect_failure = "failed (requirement graph not built)"
                        logger.warning(
                            "[ivy_model_info] requirement graph not built; %s was "
                            "not redirected to a test entry point",
                            relative_path,
                        )
                    elif hasattr(graph, "get_tests_for_file"):
                        tests = sorted(graph.get_tests_for_file(abs_path))
                        if tests:
                            effective_path = tests[0]
                            logger.debug(
                                "[ivy_model_info] auto-redirected %s → %s",
                                os.path.basename(abs_path),
                                os.path.basename(effective_path),
                            )
                except Exception as exc:
                    redirect_failure = f"failed ({type(exc).__name__}: {exc})"
                    logger.warning(
                        "[ivy_model_info] requirement-graph lookup failed; %s was "
                        "not redirected to a test entry point",
                        relative_path,
                        exc_info=True,
                    )

            # When no isolate is specified, disable cone-of-influence
            # to match ivyc behavior.  ivy_show (unlike ivy_check) does
            # not iterate over isolates itself, so it fails with
            # "no isolate specified on command line" when the compiled
            # module contains isolates and coi is enabled.
            result = await shared_ivy_show(
                filepath=effective_path,
                isolate=isolate,
                staging_dir=ctx.staging_dir,
                resolver=ctx.include_resolver,
                coi=bool(isolate),
            )

            # If redirected, note the original file in the result
            if effective_path != abs_path:
                result["redirected_from"] = relative_path
                result["redirected_to"] = os.path.relpath(effective_path, ctx.root)
            if redirect_failure is not None:
                result["redirect"] = redirect_failure

            _tt[0] = result
            return _tt[0]

    from ivy_lsp.mcp.tools.diagnostics_tool import register_diagnostic_tools

    def _cache_summary() -> dict:
        return get_cache_summary(_verify_cache)

    ctx.get_verify_cache_summary = _cache_summary
    register_diagnostic_tools(mcp, ctx, _cache_summary)
