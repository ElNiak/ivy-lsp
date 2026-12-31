"""Verification tools: ivy_verify, ivy_compile, ivy_model_info."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, NamedTuple

from pydantic import Field

from ivy_lsp.core.ivy_run import IvyRunner, RunResult, RunWorkspace, ServerInterpreter
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_logger, trace_tool
from ivy_lsp.infra.progress import set_detail
from ivy_lsp.infra.utils.ivy_output import parse_ivy_output
from ivy_lsp.infra.utils.protocol_names import identifier_problem
from ivy_lsp.infra.utils.validation import validate_ivy_param as _validate_ivy_param
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import (
    error_response,
    file_not_found,
    invalid_argument,
    preserved,
    recovery,
    safe_tool,
)
from ivy_lsp.mcp.tools._helpers import (
    _typed,
    deep_index_ended_early,
    graph_still_building,
    read_req_graph,
    req_graph_state,
    resolve_effective_protocol,
    validated_path_or_error,
)
from ivy_lsp.mcp.tools.verification_cache import (
    ACTION_FAN_OUT_SLOT,
    FAN_OUT_CACHE_SLOT,
    INDEX_DIR_NAME,
    CacheEntry,
    IncludeClosure,
    ProbeLookup,
    VerifyKey,
    append_fingerprint,
    cache_is_fresh,
    cache_per_isolate_results,
    cached_probe,
    content_sha_for,
    create_cache,
    create_probe_cache,
    evict_oldest,
    get_cache_summary,
    get_file_mtime,
    probe_and_cache,
    resolve_include_closure,
    verify_cache_key,
)
from ivy_lsp.mcp.tools.workflow_state import _resolve_protocol_dir, home_refusal

logger = get_logger(__name__)

#: Fold order for a fan-out's outcomes, most severe first, in the isolate fold
#: and the action fold alike (Engine Landing 67 R8). A refutation outranks an
#: unfinished neighbour: FAIL is a fact about the model that no amount of
#: unfinished work elsewhere can undo, and collapsing it into the timeout would
#: send the caller to a retry for a defect a longer budget cannot
#: fix. The timed-out isolate is not lost either -- it is named in
#: ``evidence.unevaluated``, the field built for exactly this. ERROR comes
#: next, so a refutation is never hidden by a neighbour's error, and an error
#: is never hidden by a neighbour's timeout. Before R8 ERROR had no row: it
#: ranked like FAIL when it arrived and like PASS once held, so any later
#: neighbour overwrote it.
_STATUS_RANK = {
    _outcome.FAIL: 0,
    _outcome.ERROR: 1,
    _outcome.INCOMPLETE: 2,
    _outcome.VACUOUS: 3,
    _outcome.PASS: 4,
}


def _ivy_param_refusal(argument: str, value: str | None, tool: str) -> dict | None:
    """Refuse a value Ivy's command line cannot take as a name.

    Args:
        argument: The tool argument's name.
        value: The value to check; None or empty is an argument left out.
        tool: The calling tool's bare name, for the refusal's outcome.

    Returns:
        None for a value it takes, else an error reply typed ERROR
        ``invalid_argument``.
    """
    if not value:
        return None
    try:
        _validate_ivy_param(value)
    except ValueError as exc:
        return invalid_argument(
            tool,
            f"{exc}. '{argument}' takes a name of letters, digits, '_' and '.', "
            "which starts with a letter or '_'.",
        )
    return None


def _no_ivy_file(relative_path: str, abs_path: str, tool: str) -> dict | None:
    """Refuse a path that names no file, or a file that is no ``.ivy`` file.

    Args:
        relative_path: The path as the caller gave it, for the message.
        abs_path: The path resolved in the workspace.
        tool: The calling tool's bare name, for the refusal's outcome.

    Returns:
        None for an ``.ivy`` file, else an error reply typed ERROR
        ``file_not_found`` or ``invalid_argument``.
    """
    if not os.path.isfile(abs_path):
        return file_not_found(tool, f"File not found: {relative_path}")
    if not abs_path.endswith(".ivy"):
        return invalid_argument(
            tool,
            "Invalid 'relative_path': it takes a model, and "
            f"{relative_path} is not an .ivy file.",
        )
    return None


def _bad_target(target: str) -> str:
    """Name what ``ivy_compile``'s ``target`` takes, for a target ivyc refuses."""
    return (
        f"Invalid 'target' {target!r}: ivyc takes the target impl, gen, repl, test "
        "or class."
    )


def _ivy_missing(sentence: str, tool: str) -> dict:
    """Return ERROR ``environment_missing``: *tool* started no Ivy run.

    Args:
        sentence: The runner's sentence naming what does not import, the
            reply's message.
        tool: The tool that asks, for the outcome.

    Returns:
        A fresh error reply, of one shape whether the tool's own reading of
        readiness or a run found Ivy missing.
    """
    return _typed(error_response(sentence), tool, _outcome.ERROR, "environment_missing")


def _refusal_unless_ready(runner: IvyRunner, run: str, tool: str) -> dict | None:
    """Return *tool*'s refusal when *run* cannot start Ivy here.

    Importability, not PATH: every run starts in this server's interpreter, so
    a console script on PATH is never used. A broken ivy package reads as not
    importable (with a WARNING), so this stays an ``environment_missing`` ERROR
    rather than an ``internal_error``.

    Args:
        runner: The server's Ivy runner.
        run: ``"check"``, ``"compile"`` or ``"show"``.
        tool: The tool that asks, for the outcome.

    Returns:
        None when the run is ready; otherwise ERROR ``environment_missing``,
        whose message is the runner's readiness sentence.
    """
    readiness = runner.readiness()
    if readiness["ready"][run]:
        return None
    return _ivy_missing(str(readiness["refusal"]), tool)


#: What a reply keeps of an Ivy run, in the reply's order. A run's result always
#: carries every key; a reply carries only those that mean something for its tool.
_CHECK_KEYS = (
    "success",
    "diagnostics",
    "diagnostic_count",
    "error_summary",
    "check_results",
    "raw_output",
    "duration_seconds",
)
_COMPILE_KEYS = (
    "success",
    "diagnostics",
    "diagnostic_count",
    "error_summary",
    "raw_output",
    "target",
    "duration_seconds",
    "exit_message",
)
_SHOW_KEYS = (
    "success",
    "diagnostics",
    "diagnostic_count",
    "error_summary",
    "raw_output",
    "duration_seconds",
)


def _reply_of(
    run: RunResult, keys: tuple[str, ...], when_set: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Return what a tool's reply keeps of an Ivy run, as a dict of its own.

    Args:
        run: The run's result.
        keys: The keys the reply always carries, in order.
        when_set: The keys it carries only when the run set them, such as
            ``timed_out``.

    Returns:
        A new dict; the handler adds its own keys to it.
    """
    result: Any = run
    reply = {key: result[key] for key in keys}
    reply.update({key: result[key] for key in when_set if result[key]})
    return reply


def _holds_nothing_to_prove(out: dict) -> bool:
    """Whether a sub-run's outcome says Ivy found nothing to prove in its unit.

    Such a unit is named in the fold's ``witness``, never ranked (317's R2 and
    R4): it is no obstacle to a PASS over its neighbours, and a fold is VACUOUS
    for it only when every unit is empty. It is no error either, so a merge
    leaves it out of ``error_summary`` (339's P1).
    """
    return out.get("status") == _outcome.VACUOUS and out.get("reason") == (
        "no_obligations"
    )


#: The ``mode`` of the per-action fan-out's verdict (map #9's 33 ruling 5),
#: beside the isolate fan-out's ``"fan_out"`` and one action's ``"action"``.
#: Every envelope that fan-out returns carries it, with the isolate as
#: ``subject``, the outcomes it reaches with no run included (controller Ruling
#: 21). It lives here, not in ``outcome.py``: the action fold is this module's,
#: outside the contract's hash cycle (67's "What 22 inherits").
_ACTION_FAN_OUT_MODE = "action_fan_out"

#: Ivy's name for the top-level scope, the one a whole-file ``ivy_check``
#: attempts and a fan-out never does. The public-action probe lists it among a
#: file's isolates, and the isolate fan-out drops it by this name, so no fan-out
#: ever has it as a subject. A fan-out that reaches its isolates therefore always
#: names it in ``evidence.unevaluated`` -- the field the contract documents as
#: what makes "56 passed, 0 failed" self-refuting. Without it a fan-out PASS was
#: silent about a scope it had not attempted.
_TOP_LEVEL_SCOPE = "this"

#: The probe's skip codes for an isolate ``ivy_check``'s whole-file run never
#: checks, so the isolate fan-out never runs it either. Its other two codes,
#: ``method`` and ``isolate_proof``, say only that ``action=`` is ignored there:
#: the whole-file run checks those isolates, so the fan-out runs them.
_NEVER_CHECKED = frozenset({"extract", "trusted"})

#: The isolate fan-out's ``fan_out_skipped_reason`` when Ivy's load lists no
#: isolate to fan out over, and the whole file runs instead.
_NONE_TO_CHECK = (
    "ivy_check would check no isolate of this file or its includes but the "
    "top-level scope"
)

#: How a verdict the isolate fan-out reaches with no run names Ivy's load.
_IVYS_LOAD = "Ivy's load of this file and its includes"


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
    key: VerifyKey,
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
    minutes. That covers a key the ledger cannot encode (its ``ValueError``),
    not only a write that fails (its ``OSError``): both are logged at WARNING.

    Args:
        ctx: The tool context, for ``root``, ``validate_path`` and
            ``workspace_context``.
        relative_path: The path the caller asked about, used to place the
            protocol.
        key: The `VerifyKey` the result is keyed under,
            ``(abs_path, isolate, action, seed)`` (Engine Landing 67 R5).
        entry: The cache entry built for the result, whether or not the
            cache stored it, holding the closure fingerprint.
        tool: Name of the tool that produced *result*.
        result: The result being dated, read only for its status.
    """
    try:
        protocol = resolve_effective_protocol(ctx, None, relative_path)
    except OSError:
        logger.warning(
            "[fingerprint] not recorded for %s: its protocol's folder could not be "
            "looked up",
            relative_path,
            exc_info=True,
        )
        return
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
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("[fingerprint] could not record %s: %s", relative_path, exc)


def _with_verify_outcome(
    result: dict,
    isolate: str | None,
    *,
    action: str | None = None,
    known_actions: list[str] | None = None,
) -> dict:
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
    the default outcome instead reported a failing isolate as ERROR,
    a fault in the tool, when the model is what is wrong.

    A fan-out result is skipped for a third reason: its outcome is folded from
    the per-isolate outcomes by `_fold_fan_out_outcome` (or from the
    per-action ones by `_fold_action_fan_out_outcome`), and recomputing one
    from the merged ``check_results`` would read the merged dict as a single
    run. ``compute_verify_outcome`` tests ``timed_out`` before it reads a
    single check, so one stalled isolate would erase a refutation another
    isolate proved.

    An action-scoped call passes its action on **every** return path, the
    fresh run, the cache hit and the in-flight wait's cache hit alike. The
    cached dict carries no outcome of its own, so an omitted action here would
    serve a per-action run as the isolate's verdict. A fresh run is passed here
    before ``compact`` strips ``raw_output`` and before the raw-output cap
    (controller Ruling 19): its last line can be the only place Ivy's refusal
    of the action survives.

    Args:
        result: The dict the handler is about to return.
        isolate: The run's ``isolate=`` argument, if any.
        action: Keyword-only. The run's bare ``action=`` name, or None for a
            whole-isolate run; forwarded as ``requested_action``.
        known_actions: Keyword-only. The isolate's public actions from a stale
            cached probe, named in an ERROR ``unknown_action`` detail
            (Engine Landing 67 R2); None when no stale entry knows any.

    Returns:
        The same dict, for use in a return expression.
    """
    if result.get("fan_out"):
        return result
    if "check_results" in result:
        result["outcome"] = _outcome.compute_verify_outcome(
            result,
            isolate,
            requested_action=action,
            known_actions=known_actions,
        )
    return result


#: The prefix Ivy prints on an exported action and also accepts on the
#: command line (``ivy_check.py:174-183``). Stripped before the shape check, so
#: ``ext:X`` and ``X`` are one action: the bare name is forwarded (the checker
#: re-adds ``ext:``), keyed, journalled and used as ``subject`` (67 R4).
_EXT_PREFIX = "ext:"


def _bare_action(action: str | None, isolate: str | None, fan_out: bool) -> str | None:
    """Validate ``action=`` against the call's other arguments; return its bare name.

    Each refusal is an argument error naming the argument (map #9's 13 ruling
    4), checked in this order: an action without an isolate (22's P1), an
    action with ``fan_out=True`` (P2), then the action's shape once a leading
    ``ext:`` is stripped (67 R4). An empty string is a name, and an invalid one.

    Args:
        action: The ``action=`` argument as passed.
        isolate: The ``isolate=`` argument.
        fan_out: The ``fan_out=`` argument.

    Returns:
        The bare action name, or None when no action was asked for.

    Raises:
        ValueError: The refusal, its message naming the argument.
    """
    if action is None:
        return None
    if not isolate:
        raise ValueError(
            "action= needs isolate=: a per-action check is the verdict on "
            "'action X of isolate I', so name the isolate the action belongs to."
        )
    if fan_out:
        raise ValueError(
            "action= and fan_out=True cannot be combined: action= asks for one "
            "action's check and fan_out=True for separate runs. Pass one of them."
        )
    bare = action.removeprefix(_EXT_PREFIX)
    try:
        _validate_ivy_param(bare)
    except ValueError as exc:
        raise ValueError(f"action={action!r} is not an action name: {exc}") from None
    return bare


def _call_cache_key(
    abs_path: str,
    isolate: str | None,
    bare_action: str | None,
    seed_key: int,
    fan_out: bool,
) -> VerifyKey:
    """Return the `VerifyKey` one ``ivy_verify`` call is cached and claimed under.

    The slots ``ivy_verify``'s body explains: an isolate fan-out takes
    `FAN_OUT_CACHE_SLOT`, a per-action fan-out (``fan_out`` with ``isolate``)
    `ACTION_FAN_OUT_SLOT`. A repeat call is the same call by this key too.

    Args:
        abs_path: The verified file.
        isolate: The isolate, None for none.
        bare_action: The action, ``ext:`` stripped (`_bare_action`), or None.
        seed_key: The seed, 0 for none (`_seed_key`).
        fan_out: The call's ``fan_out``.

    Returns:
        The key.
    """
    entry_slot = FAN_OUT_CACHE_SLOT if fan_out and isolate is None else isolate
    action_slot = (
        ACTION_FAN_OUT_SLOT if fan_out and isolate is not None else bare_action
    )
    return verify_cache_key(abs_path, entry_slot, action_slot, seed_key)


def _closure_stamp(abs_path: str, entry: CacheEntry) -> tuple[str, dict]:
    """Return what a verify result is dated by for a repeat call: its entry's closure.

    The fields `cache_is_fresh` reads, from the entry the verify cache
    recorded; the result itself is left out.

    Args:
        abs_path: The verified file.
        entry: The cache entry the result was stored, or served, as.

    Returns:
        ``(abs_path, fields)``, read back by `_closure_is_fresh`.
    """
    return (
        abs_path,
        {
            "file_mtime": entry.file_mtime,
            "include_mtimes": dict(entry.include_mtimes),
            "content_sha": entry.content_sha,
            "closure_complete": entry.closure_complete,
        },
    )


def _closure_is_fresh(stamp: tuple[str, dict]) -> bool:
    """Whether a verify result noted with `_closure_stamp` still holds.

    Args:
        stamp: The noted stamp.

    Returns:
        `cache_is_fresh` on the noted closure.
    """
    abs_path, fields = stamp
    return cache_is_fresh(CacheEntry(result={}, **fields), abs_path)


def _seed_key(seed: object) -> int:
    """Validate ``seed=``; return the seed the run is keyed under.

    Args:
        seed: The ``seed=`` argument as passed.

    Returns:
        The seed, 0 for none: Ivy's default seed is 0, so ``seed=0`` and no seed
        are one run (map #9's 33 ruling 1). Forward ``seed_key or None``.

    Raises:
        ValueError: Naming ``seed=``, when it is not a non-negative int. A bool
            is not one: ``True`` is not a seed of 1.
    """
    if seed is None:
        return 0
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed= must be a non-negative integer, got {seed!r}")
    return seed


class _ProbeVerdict(NamedTuple):
    """What a cached public-action probe says about one ``action=`` call.

    At most one of ``refusal`` and ``isolate_error`` is set; with neither, the
    action passes on to the checker.

    Attributes:
        refusal: The argument error to return, naming the argument.
        isolate_error: The error of Ivy's own that the probe's ``create_isolate``
            raised for the requested isolate (22's P5: FAIL ``diagnostic_error``).
        known_actions: The isolate's actions from a **stale** entry, for the
            ERROR ``unknown_action`` detail (67 R2), or None.
    """

    refusal: str | None = None
    isolate_error: str | None = None
    known_actions: list[str] | None = None


def _judge_against_cached_probe(
    lookup: ProbeLookup, isolate: str, action: str
) -> _ProbeVerdict:
    """Check an action against the file's cached public-action probe (67 R2).

    Only a cached result is read; the probe is never run on this path. A
    fresh probe decides, in this order: an isolate it does not list is an
    argument error naming ``isolate=`` and listing the file's isolates
    (controller Ruling 17); an isolate ``ivy_check`` would skip is an argument
    error naming ``isolate=`` and quoting why (67 R3's rule, with Ruling 6's
    ``method``); an isolate whose ``create_isolate`` failed is P5's FAIL; an
    action the isolate does not export is an argument error naming ``action=``
    and listing the isolate's public actions (33 ruling 1). Another isolate's
    entry never blocks this one (Ruling 7). A stale entry decides nothing and
    only lends its action names. With no cached entry the action passes on,
    and the checker's own end-of-run refusal becomes ERROR ``unknown_action``.

    Args:
        lookup: `cached_probe`'s answer for the file.
        isolate: The requested isolate.
        action: The bare action name.

    Returns:
        The verdict.
    """
    if lookup.result is None:
        return _ProbeVerdict()
    isolates = lookup.result.get("isolates") or {}
    entry = isolates.get(isolate)
    if not lookup.fresh:
        known = list((entry or {}).get("actions") or [])
        return _ProbeVerdict(known_actions=known or None)
    if entry is None:
        # A fresh probe walked every isolate of the file, so one it does not
        # list is not an isolate of this file (controller Ruling 17, as Ruling
        # 14 rules for the per-action fan-out).
        listed = ", ".join(sorted(isolates)) if isolates else "none"
        return _ProbeVerdict(
            refusal=(
                f"isolate={isolate!r} is not an isolate of this file, so "
                f"action={action!r} cannot be checked in it; its isolates are: "
                f"{listed}."
            )
        )
    if entry.get("skipped"):
        return _ProbeVerdict(
            refusal=(
                f"isolate={isolate!r} has no action ivy_check would check, so "
                f"action={action!r} cannot be checked there: "
                f"{entry.get('skip_detail')}"
            )
        )
    if entry.get("error"):
        return _ProbeVerdict(isolate_error=str(entry["error"]))
    actions = list(entry.get("actions") or [])
    if action not in actions:
        listed = ", ".join(actions) if actions else "none"
        return _ProbeVerdict(
            refusal=(
                f"action={action!r} is not a public action of isolate "
                f"{isolate!r}; its public actions are: {listed}."
            )
        )
    return _ProbeVerdict()


def _probe_as_run(probe: dict) -> dict:
    """An `IvyRunner.probe` result that is not ``ok``, shaped as an Ivy run's."""
    return {
        "success": False,
        "diagnostics": probe.get("diagnostics") or [],
        "raw_output": probe.get("raw_output_tail") or "",
    }


def _unread_probe(probe: dict, message: str) -> tuple[str, str, str]:
    """Say why a probe that ended with no readable result gives a fan-out no list.

    Args:
        probe: An `IvyRunner.probe` result of status ``unparseable``, which
            `_probe_rejection` does not read as a rejection.
        message: The probe's message.

    Returns:
        ``(reason, message, why)``: the ERROR reason, the text the outcome's
        detail carries, and the words the warnings give. A probe Ivy died in is
        ``ivy_crashed``, with the exception's line; any other is the server's
        ``internal_error``, with *message*.
    """
    run = _probe_as_run(probe)
    if _outcome.ivy_crashed(run):
        why = "Ivy died in the public-action probe"
        return "ivy_crashed", _outcome.crash_detail(run), why
    why = "the public-action probe's result could not be read"
    return "internal_error", message, why


#: The frame a traceback has when the exception came while Ivy loaded the file.
_LOADING_FRAME = ", in ivy_load_file"


def _probe_rejection(
    relative_path: str,
    probe: dict,
    message: str,
    scope: str,
    *,
    isolate: str | None = None,
) -> tuple[dict, str] | None:
    """The result for a file that Ivy rejects in the public-action probe.

    The probe reports the rejection itself (``load_failed``), or it ends before
    it can print its result. The second is a rejection when it is no crash of
    Ivy's and the output holds an error diagnostic, as a plain check reads an
    error of the load.

    After the load the probe goes through every isolate, so an error that ended
    it there may be about another isolate than the one a per-action fan-out asks
    for. It says nothing of that one, and only an error of the load counts then.

    Args:
        relative_path: The file the caller asked about.
        probe: An `IvyRunner.probe` result that is not ``ok``.
        message: The probe's message.
        scope: The fold's scope, which opens the detail.
        isolate: Keyword-only. The one isolate the fan-out is about, if any.

    Returns:
        ``(result, why)``: `_isolate_failure_result`'s result, and the words the
        warnings give. None when the probe holds no error that rejects what was
        asked for.
    """
    why = "the public-action probe could not load the file"
    if probe.get("status") != "load_failed":
        run = _probe_as_run(probe)
        if _outcome.ivy_crashed(run) or not _outcome.load_failed(run):
            return None
        loading = _LOADING_FRAME in run["raw_output"]
        if isolate is not None and not loading:
            return None
        errors = _outcome.error_diagnostics(run)
        ivys = [
            error
            for error in errors
            if error.get("source") != "python_exception"
            or error["message"].startswith("ivy.")
        ]
        first = (ivys or errors)[0]
        at = f"{first['file']}:{first['line']}: " if first.get("file") else ""
        whose = "Ivy's" if ivys else "an"
        stopped = f"the public-action probe stopped on {whose} error"
        message = f"{stopped}: {at}{first['message']}"
        if not loading:
            why = stopped
    failed = _isolate_failure_result(
        relative_path,
        message,
        diagnostics=list(probe.get("diagnostics") or []),
        summary=f"{scope}: {message}",
    )
    return failed, why


def _isolate_failure_result(
    relative_path: str,
    message: str,
    *,
    diagnostics: list[dict] | None = None,
    summary: str | None = None,
) -> dict:
    """A check-shaped result for a file or isolate the probe failed on.

    22's P5: an isolate whose ``create_isolate`` failed, a file the probe could
    not load at all, or one on which the probe stopped on an error, reads as FAIL
    ``diagnostic_error``, the word ``ivy_verify`` gives when ``ivy_check`` fails
    to load, through
    ``compute_verify_outcome``'s own route. That route needs an error
    diagnostic, and a location-less ``IvyError`` parses to none (it would read
    INCOMPLETE ``aborted``), so one is supplied for it, naming the requested
    file; a located message keeps Ivy's own.

    Args:
        relative_path: The file the caller asked about.
        message: The probe's ``error`` for the requested isolate, or its
            ``message`` for a file that did not load or that stopped it.
        diagnostics: Keyword-only. The probe's own parsed diagnostics, read
            instead of parsing *message*: a ``load_failed`` probe's message
            wraps Ivy's error in a sentence, which the unanchored patterns of
            ``parse_ivy_output`` could misread. Their errors are kept; with
            none, one is supplied as above.
        summary: Keyword-only. The ``error_summary``, which becomes the FAIL's
            detail; by default it says the probe could not create the isolate.

    Returns:
        A result with no check evaluated and the error as its diagnostics.
    """
    message = message.strip()
    parsed = parse_ivy_output(message) if diagnostics is None else diagnostics
    diagnostics = [d for d in parsed if d.get("severity") == "error"]
    if not diagnostics:
        diagnostics = [
            {
                "file": relative_path,
                "line": 0,
                "severity": "error",
                "message": message,
                "source": "public_action_probe",
            }
        ]
    return {
        "success": False,
        "diagnostics": diagnostics,
        "diagnostic_count": len(diagnostics),
        "error_summary": summary
        or f"the public-action probe could not create the isolate: {message}",
        "check_results": {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "isolate_summary": [],
            "failed_checks": [],
        },
        "raw_output": "",
        "duration_seconds": 0.0,
    }


def _enrich_counterexample(result: dict) -> None:
    """Attach a parsed counterexample to a failing run, in place.

    Args:
        result: One check's result. Left untouched when the run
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


async def _run_isolates(
    run_one: Callable[[str, float], Awaitable[dict]],
    isolates: list[str],
    total_budget: float,
    *,
    unit: str = "isolate",
) -> tuple[list[tuple[str, float, dict]], list[str]]:
    """Run each isolate under its fair share of one total budget.

    The per-action fan-out runs one isolate's public actions through this same
    loop (``unit="action"``), so the two fan-outs split and enforce a budget
    one way (map #9's 33 ruling 5). Everything below holds for its actions.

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
        unit: Keyword-only. What one run checks, for the progress phase
            ("isolate 4 of 16", "action 2 of 4").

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
            set_detail(f"{unit} {index + 1} of {len(isolates)}")
            runs.append((isolate, budget, await run_one(isolate, budget)))
        return runs, []
    finally:
        set_detail(None)


def _unevaluated_entry(isolate: str) -> dict:
    """A check-results summary entry for an isolate that evaluated nothing.

    Shaped like ``parse_check_results`` output, including the ``by_type`` map
    ``extract_error_summary`` indexes into. Zero passed and zero failed is what
    ``check_evaluated`` tests, so the journal writes no verdict for it and
    ``unevaluated_isolates`` names it.

    In a run's own summary a zero-check entry means Ivy entered the isolate and
    found nothing to prove (317's R3). These entries never reach that reading:
    they live only in the merged dict, whose outcome is the fold's and is never
    re-derived from it (`_with_verify_outcome` returns a fan-out unchanged).

    Args:
        isolate: The isolate that produced no verdict.

    Returns:
        One summary entry.
    """
    return {"name": isolate, "passed": 0, "failed": 0, "by_type": {}}


def _refusal_among(runs: list[tuple[str, float, dict]]) -> str | None:
    """The refusal of the first of a fan-out's runs that found Ivy missing, or None."""
    return next(
        (sub["error_summary"] for _name, _budget, sub in runs if sub.get("cannot_run")),
        None,
    )


def _fold_fan_out_outcome(
    per_isolate: list[tuple[str, dict]],
    skipped: list[str],
    refusal: str | None = None,
) -> dict:
    """Fold N per-isolate outcomes into the one outcome ivy_verify returns.

    Severity follows `_STATUS_RANK`: FAIL, then ERROR, then INCOMPLETE, then
    VACUOUS, then PASS (67 R8). Every isolate that reached no verdict of its
    own -- timed out, aborted, or never started because the budget ran out
    -- is named in ``evidence.unevaluated``, so a PASS or a FAIL can never be
    read as a statement about isolates nobody checked.

    An isolate Ivy found nothing to prove in is not ranked (317's R2): it is
    named under ``witness[WITNESS_NO_OBLIGATIONS]`` and in the detail's closing
    clause (339's P2), so the fold is PASS over the isolates that discharged
    checks, and VACUOUS ``no_obligations`` only when every isolate that ran is
    empty. A skipped tail still makes it INCOMPLETE.

    Args:
        per_isolate: ``(isolate, outcome)`` for each isolate that ran.
        skipped: Isolates the budget never reached.
        refusal: Why an isolate's run could not start, when Ivy went missing
            during the fan-out: it closes the detail and ranks nothing.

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
    empty: list[str] = []
    empty_runs = 0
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
        if _holds_nothing_to_prove(out):
            empty_runs += 1
            witness = ev.get("witness") or {}
            for name in witness.get(_outcome.WITNESS_NO_OBLIGATIONS) or [_name]:
                if name not in empty:
                    empty.append(name)
            continue
        sub_status = out.get("status")
        # An unknown status ranks as the most severe, incoming or held, so it
        # is never overwritten and `validate` refuses the fold below. The held
        # one used to default to PASS's rank, which let any neighbour replace
        # a status the table did not list.
        if _STATUS_RANK.get(sub_status, 0) < _STATUS_RANK.get(status, 0):
            status, reason = sub_status, out.get("reason")
        if sub_status != _outcome.PASS:
            details.append(f"{_name}: {out.get('reason')}")

    # Second pass: an isolate whose own run named it nowhere evaluated nothing.
    # Done after the first so a later isolate's subjects still count. A name
    # under the witness was reached: Ivy found nothing to prove in it.
    for name, _out in per_isolate:
        if name not in subjects and name not in unevaluated and name not in empty:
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
        # true thing -- part of the scope was never reached -- and a retry with
        # a larger budget is exactly the right remedy here.
        status, reason = _outcome.INCOMPLETE, "timeout"
    elif status == _outcome.PASS and empty_runs == len(per_isolate):
        # Every isolate that ran held nothing to prove (317's R2): no verdict
        # on any of them, so the fold has none either. After the skipped tail,
        # which outranks it.
        status, reason = _outcome.VACUOUS, "no_obligations"
    if empty:
        details.append(_outcome.nothing_to_prove_clause(empty, "isolate"))
    if refusal:
        details.append(refusal)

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
            witness={_outcome.WITNESS_NO_OBLIGATIONS: empty} if empty else None,
        ),
        mode="fan_out",
    )
    out["partial"] = _outcome.is_partial(reason)
    _outcome.validate(out)
    return out


def _run_row(unit: str, name: str, out: dict) -> dict:
    """One fan-out run as its ``runs`` row: the isolate or action, outcome, detail."""
    return {unit: name, "status": out.get("status"), "detail": out.get("detail") or ""}


def _skipped_row(unit: str, name: str) -> dict:
    """A fan-out unit the budget never reached, as its ``runs`` row."""
    return {unit: name, "status": "not run", "detail": "budget exhausted"}


def _merge_fan_out(
    runs: list[tuple[str, float, dict]], skipped: list[str], probe_seconds: float
) -> dict:
    """Compose one ``ivy_verify`` result from N per-isolate runs.

    An interrupted run contributes a zero-count summary entry and none of its
    check totals. Its partial output is deliberately not mined: a PASS derived
    from half a run would close an open counterexample falsely, which is the
    same rule ``_partial_verify`` and ``verify_result_events`` already apply to
    a whole-file run that died.

    Args:
        runs: ``(isolate, budget, result)`` for each isolate that ran.
        skipped: Isolates the budget never reached.
        probe_seconds: What the public-action probe took out of the budget
            before the fair share was split; 0 for a fresh cached probe.

    Returns:
        A check-shaped dict with the fan-out's own fields added:
        ``fan_out``, ``isolates``, ``isolates_skipped``, ``isolate_budgets``,
        ``probe_seconds``, ``runs`` (each isolate's own outcome, and each
        skipped one) and the folded ``outcome``. Each diagnostic names the run
        that reported it in ``seen_in``.
    """
    per_isolate: list[tuple[str, dict]] = []
    diagnostics: list[dict] = []
    run_rows: list[dict] = []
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
        # Each diagnostic names its run, so one shared by several collapses
        # into one row naming them all.
        diagnostics.extend(
            {**diag, "seen_in": [isolate]} for diag in sub.get("diagnostics") or []
        )
        run_rows.append(_run_row("isolate", isolate, out))
        raw = sub.get("raw_output") or ""
        if raw:
            raw_parts.append(f"=== isolate {isolate} ===\n{raw}")
        if out["status"] != _outcome.PASS and not _holds_nothing_to_prove(out):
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
        run_rows.append(_skipped_row("isolate", isolate))

    outcome = _fold_fan_out_outcome(per_isolate, skipped, _refusal_among(runs))
    return {
        "success": outcome["status"] == _outcome.PASS,
        "diagnostics": diagnostics,
        "diagnostic_count": len(diagnostics),
        "runs": run_rows,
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
        "probe_seconds": round(probe_seconds, 2),
        "outcome": outcome,
    }


def _action_fold_scope(isolate: str) -> str:
    """What an action fold speaks for: the phrase its ``detail`` opens with."""
    return f"the public actions of isolate {isolate}"


def _fold_action_fan_out_outcome(
    isolate: str,
    per_action: list[tuple[str, dict]],
    skipped: list[str],
    refusal: str | None = None,
) -> dict:
    """Fold one isolate's per-action outcomes into the one outcome ivy_verify returns.

    The per-action twin of `_fold_fan_out_outcome`, built the same way:
    severity follows `_STATUS_RANK` (67 R8); every action that reached no
    verdict of its own -- timed out, refused, or never started because the
    budget ran out -- is named in ``evidence.unevaluated``; and a skipped tail
    denies the fold a PASS. Three things differ, all because the unit is one
    action of one isolate (controller Ruling 21):

    * The envelope carries ``mode: "action_fan_out"`` and the isolate as
      ``subject``.
    * Each action is read from its sub-outcome's top-level ``subject``, where
      ``label_action_scoped`` puts it, never from ``evidence.subjects``, which
      names the isolate (Slice C's hand-off #5). An action counts as evaluated
      exactly when its run's evidence names the isolate. So ``unevaluated``
      lists actions only: neither the isolate names a sub-run lists there nor
      the top-level scope the isolate fold appends, which the caveat covers.
    * The detail opens with `_action_fold_scope`. A PASS's detail is the
      caveat: per-action checks never make an isolate verdict, so even an
      all-PASS fold says initialization and properties were not checked (map
      #9's 33 ruling 5; the period is Ruling 11's).

    An action Ivy found nothing to prove for takes the isolate fold's rule
    (317's R4): named by its action under ``witness[WITNESS_NO_OBLIGATIONS]``
    (R10) and in a clause after the caveat or the reasons (339's P2), never
    ranked, and VACUOUS ``no_obligations`` only when every action that ran is.

    Args:
        isolate: The isolate whose actions were checked.
        per_action: ``(action, outcome)`` for each action that ran, each
            outcome action-scoped by ``compute_verify_outcome``.
        skipped: Actions the budget never reached.
        refusal: As in `_fold_fan_out_outcome`, for an action's run.

    Returns:
        A validated outcome envelope carrying ``mode: "action_fan_out"``.

    Raises:
        ContractViolation: If the fold produced an outcome that cannot be
            true, as in `_fold_fan_out_outcome`.
    """
    evaluated = discharged = refuted = checks_skipped = 0
    subjects: list[str] = []
    unevaluated: list[str] = []
    empty: list[str] = []
    details: list[str] = []
    status = _outcome.PASS
    reason: str | None = None

    for run_action, out in per_action:
        ev = out.get("evidence") or {}
        evaluated += ev.get("evaluated", 0)
        discharged += ev.get("discharged", 0)
        refuted += ev.get("refuted", 0)
        checks_skipped += ev.get("skipped", 0)
        action = out.get("subject") or run_action
        if _holds_nothing_to_prove(out):
            if action not in empty:
                empty.append(action)
            continue
        if isolate in (ev.get("subjects") or []):
            if action not in subjects:
                subjects.append(action)
        elif action not in unevaluated:
            unevaluated.append(action)
        # Ranked as in `_fold_fan_out_outcome`: an unknown status, here
        # "None" for a missing one, is never overwritten and `validate`
        # refuses it.
        sub_status = str(out.get("status"))
        if _STATUS_RANK.get(sub_status, 0) < _STATUS_RANK.get(status, 0):
            status, reason = sub_status, out.get("reason")
        if sub_status != _outcome.PASS:
            details.append(f"{action}: {out.get('reason')}")

    for action in skipped:
        if action not in unevaluated:
            unevaluated.append(action)
    if skipped:
        details.append(f"{len(skipped)} action(s) skipped: budget exhausted")

    if not per_action:
        # The budget was gone before the first action started.
        status, reason = _outcome.INCOMPLETE, "timeout"
    elif skipped and status == _outcome.PASS:
        # Actions nobody checked cannot ride the PASS of the ones that ran.
        status, reason = _outcome.INCOMPLETE, "timeout"
    elif status == _outcome.PASS and len(empty) == len(per_action):
        # Every action that ran held nothing to prove: the fold has no verdict.
        status, reason = _outcome.VACUOUS, "no_obligations"
    clause = _outcome.nothing_to_prove_clause(empty, "action") if empty else None

    scope = _action_fold_scope(isolate)
    if status == _outcome.PASS:
        detail = (
            f"{scope} preserve the invariants; "
            "initialization and properties were not checked."
        )
        if clause:
            detail += f" {clause}"
    else:
        reasons = details + [part for part in (clause, refusal) if part]
        detail = f"{scope}: " + ("; ".join(reasons) or str(reason))

    out = _outcome.make(
        "ivy_verify",
        status,
        reason=reason,
        detail=detail,
        evidence_=_outcome.evidence(
            "checks",
            evaluated=evaluated,
            discharged=discharged,
            refuted=refuted,
            skipped=checks_skipped,
            subjects=subjects,
            unevaluated=unevaluated,
            witness={_outcome.WITNESS_NO_OBLIGATIONS: empty} if empty else None,
        ),
        mode=_ACTION_FAN_OUT_MODE,
        subject=isolate,
    )
    out["partial"] = _outcome.is_partial(reason)
    _outcome.validate(out)
    return out


def _merge_action_fan_out(
    isolate: str,
    runs: list[tuple[str, float, dict]],
    skipped: list[str],
    probe_seconds: float,
) -> dict:
    """Compose one ``ivy_verify`` result from N per-action runs of one isolate.

    The per-action twin of `_merge_fan_out`. Each run's outcome is computed
    from that run's own result, unstripped (controller Ruling 19), with the
    action as ``requested_action``, so it is that action's verdict and not the
    isolate's. An interrupted run contributes none of its check totals, for
    `_merge_fan_out`'s reason. ``check_results.isolate_summary`` holds each
    completed run's own entries, which name the isolate. An action that
    reached no verdict adds no entry there, because an action name is not an
    isolate's; ``actions_skipped`` and the outcome's ``evidence.unevaluated``
    name it instead.

    Args:
        isolate: The isolate whose actions ran.
        runs: ``(action, budget, result)`` for each action that ran.
        skipped: Actions the budget never reached.
        probe_seconds: What the public-action probe took out of the budget
            before the fair share was split; 0 for a fresh cached probe.

    Returns:
        A check-shaped dict with the fan-out's own fields added:
        ``fan_out``, ``actions``, ``actions_skipped``, ``action_budgets``,
        ``probe_seconds``, ``runs`` (each action's own outcome, and each
        skipped one) and the folded ``outcome``. Each diagnostic names the run
        that reported it in ``seen_in``.
    """
    per_action: list[tuple[str, dict]] = []
    diagnostics: list[dict] = []
    run_rows: list[dict] = []
    summary: list[dict] = []
    failed_checks: list[dict] = []
    raw_parts: list[str] = []
    error_bits: list[str] = []
    budgets: dict[str, float] = {}
    total = passed = failed = 0
    duration = 0.0

    for action, budget, sub in runs:
        budgets[action] = round(budget, 2)
        out = _outcome.compute_verify_outcome(sub, isolate, requested_action=action)
        per_action.append((action, out))
        duration += sub.get("duration_seconds") or 0.0
        diagnostics.extend(
            {**diag, "seen_in": [action]} for diag in sub.get("diagnostics") or []
        )
        run_rows.append(_run_row("action", action, out))
        raw = sub.get("raw_output") or ""
        if raw:
            raw_parts.append(f"=== action {action} ===\n{raw}")
        if out["status"] != _outcome.PASS and not _holds_nothing_to_prove(out):
            # The per-action detail already names the action and the isolate.
            error_bits.append(out.get("detail") or f"action {action}: {out['status']}")
        if out["status"] == _outcome.INCOMPLETE:
            continue
        checks = sub.get("check_results") or {}
        total += checks.get("total", 0)
        passed += checks.get("passed", 0)
        failed += checks.get("failed", 0)
        summary.extend(checks.get("isolate_summary") or [])
        failed_checks.extend(checks.get("failed_checks") or [])

    run_rows.extend(_skipped_row("action", action) for action in skipped)
    outcome = _fold_action_fan_out_outcome(
        isolate, per_action, skipped, _refusal_among(runs)
    )
    return {
        "success": outcome["status"] == _outcome.PASS,
        "diagnostics": diagnostics,
        "diagnostic_count": len(diagnostics),
        "runs": run_rows,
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
        "actions": [action for action, _b, _r in runs] + list(skipped),
        "actions_skipped": list(skipped),
        "action_budgets": budgets,
        "probe_seconds": round(probe_seconds, 2),
        "outcome": outcome,
    }


def _no_check_ran_warning(why: str) -> str:
    """Ruling 10's warning on a fan-out outcome reached with no run."""
    from ivy_lsp.mcp.tools import verify_journal

    return f"{verify_journal._NOT_JOURNALLED}no check ran: {why}"


def _result_without_runs(
    outcome: dict,
    why: str,
    *,
    unit: str,
    probe_seconds: float,
    base: dict | None = None,
    unevaluated: list[str] | None = None,
) -> dict:
    """The result of a fan-out that ran no ``ivy_check``.

    Every probe-level outcome of either fan-out ends here: the probe timed out,
    failed, or left nothing to run. No check ran, so the caller caches, dates
    and journals nothing for it, and the warnings say so (Ruling 10). It
    carries a truthy ``fan_out`` and its fan-out's per-unit fields with no run
    in them, so `_with_verify_outcome` keeps its outcome as given.

    Args:
        outcome: The fold-level envelope.
        why: What stopped the fan-out, for the warning.
        unit: Keyword-only. What one run of the fan-out checks, ``"isolate"``
            or ``"action"``; it names the per-unit fields, as `_merge_fan_out`
            and `_merge_action_fan_out` name them.
        probe_seconds: Keyword-only. What the probe took; 0 for a fresh
            cached probe.
        base: Keyword-only. A check-shaped result to build on
            (P5's `_isolate_failure_result`), or None for an empty one.
        unevaluated: Keyword-only. The units never run, when they are known.

    Returns:
        The result to return to the caller.
    """
    result = (
        dict(base)
        if base is not None
        else {
            "diagnostics": [],
            "diagnostic_count": 0,
            "check_results": {
                "total": 0,
                "passed": 0,
                "failed": 0,
                "isolate_summary": [],
                "failed_checks": [],
            },
            "raw_output": "",
            "duration_seconds": 0.0,
        }
    )
    names = list(unevaluated or [])
    result.update(
        {
            "success": False,
            "error_summary": outcome["detail"],
            "fan_out": True,
            f"{unit}s": names,
            f"{unit}s_skipped": list(names),
            f"{unit}_budgets": {},
            "probe_seconds": round(probe_seconds, 2),
            "outcome": outcome,
            "cached": False,
            "warnings": [_no_check_ran_warning(why)],
        }
    )
    return result


def _action_fan_out_without_runs(
    isolate: str,
    outcome: dict,
    why: str,
    *,
    probe_seconds: float,
    base: dict | None = None,
    unevaluated: list[str] | None = None,
) -> dict:
    """The result of a per-action fan-out that ran no ``ivy_check``.

    Every probe-level outcome of the per-action fan-out ends here (67 R3, 22's
    P5, controller Rulings 13 and 21), built by `_result_without_runs` with the
    per-action fields of `_merge_action_fan_out`.

    Args:
        isolate: The requested isolate.
        outcome: The fold-level envelope, with ``mode: "action_fan_out"``.
        why: What stopped the fan-out, for the warning.
        probe_seconds: What the probe took; 0 for a fresh cached probe.
        base: A check-shaped result to build on (P5's
            `_isolate_failure_result`), or None for an empty one.
        unevaluated: The actions never run, when they are known.

    Returns:
        The result to return to the caller.
    """
    result = _result_without_runs(
        outcome,
        why,
        unit="action",
        probe_seconds=probe_seconds,
        base=base,
        unevaluated=unevaluated,
    )
    logger.info(
        "[ivy_verify] per-action fan-out of isolate %s ran no check: %s",
        isolate,
        why,
    )
    return result


def _action_fold_envelope(
    isolate: str,
    status: str,
    reason: str,
    detail: str,
    *,
    unevaluated: list[str] | None = None,
) -> dict:
    """A fold-level envelope for a per-action fan-out that ran no check.

    Args:
        isolate: The requested isolate, the envelope's ``subject``.
        status: An INCOMPLETE or ERROR status.
        reason: A reason of that status.
        detail: What happened, opening with `_action_fold_scope`.
        unevaluated: The actions never run, when they are known.

    Returns:
        A validated envelope with ``mode: "action_fan_out"``.
    """
    out = _outcome.make(
        "ivy_verify",
        status,
        reason=reason,
        detail=detail,
        evidence_=_outcome.evidence("checks", unevaluated=unevaluated),
        mode=_ACTION_FAN_OUT_MODE,
        subject=isolate,
        partial=_outcome.is_partial(reason),
    )
    _outcome.validate(out)
    return out


def _action_fold_failure(isolate: str, failed: dict) -> dict:
    """P5's FAIL ``diagnostic_error`` as a fold-level verdict on *isolate*.

    The verdict is ``compute_verify_outcome``'s own for a model that fails to
    load; it is then moded as the per-action fan-out's (controller Ruling 21).
    ``label_action_scoped`` is not the route: a fold speaks for several
    actions, never for one.

    Args:
        isolate: The requested isolate.
        failed: `_isolate_failure_result`'s result for it.

    Returns:
        A validated envelope with ``mode: "action_fan_out"``.
    """
    out = dict(_outcome.compute_verify_outcome(failed, isolate))
    out.update(mode=_ACTION_FAN_OUT_MODE, subject=isolate)
    _outcome.validate(out)
    return out


class _ActionFanOutPlan(NamedTuple):
    """What the public-action probe says about ``fan_out=True, isolate=I``.

    Exactly one field is set: the actions to run, an argument error, or a
    verdict reached with no run.

    Attributes:
        actions: The public actions to run, in the probe's (sorted) order.
        refusal: An argument error's message. The handler returns it as its
            bare ``invalid_argument`` reply, like every other argument
            error (controller Ruling 23).
        finished: A verdict reached with no run, returned as it is.
    """

    actions: tuple[str, ...] = ()
    refusal: str | None = None
    finished: dict | None = None


def _plan_action_fan_out(
    relative_path: str,
    isolate: str,
    probe: dict,
    *,
    budget: float,
    probe_seconds: float,
) -> _ActionFanOutPlan:
    """Read the public-action probe for ``fan_out=True, isolate=I``.

    The outcomes reached here run no ``ivy_check``, so none is cached or
    journalled. Each verdict among them (1-3 and 6-9) says ``no check ran`` in
    its warnings (controller Ruling 10). The two argument errors (4 and 5)
    are only a message, which the handler returns as its bare
    ``invalid_argument`` reply, with no such warning, like every other
    argument error (controller Ruling 23). They are checked in this order:

    1. The probe timed out: INCOMPLETE ``timeout``, with every action
       unevaluated (67 R3). The probe never listed the actions, so
       ``evidence.unevaluated`` names none and the detail says why.
    2. The probe could not load the file, or an exception ended it during the
       load and its output holds an error diagnostic: FAIL
       ``diagnostic_error`` (22's P5).
    3. Any other failed probe, an unparseable one: ERROR ``internal_error``,
       carrying the probe's message (controller Ruling 13); ERROR
       ``ivy_crashed``, carrying the exception, when Ivy died in it.
    4. The probe does not list the isolate: an argument error naming
       ``isolate=`` and listing the file's isolates (controller Ruling 14).
    5. ``ivy_check`` skips the isolate: an argument error naming ``isolate=``
       and quoting why (67 R3, with Ruling 6's ``method``).
    6. The probe could not create the isolate: FAIL ``diagnostic_error`` (P5).
       Another isolate's error or crash never blocks this one (Ruling 7).
    7. Ivy died, or exited with no error printed, while the probe built the
       isolate: ERROR ``ivy_crashed``, carrying what the entry says of it.
    8. The isolate has no public action: ERROR ``model_unavailable`` (map
       #9's 33 ruling 5, 67 R3).
    9. The probe used the whole budget: INCOMPLETE ``timeout``, with every
       action unevaluated (67 R3).

    Args:
        relative_path: The file the caller asked about.
        isolate: The requested isolate.
        probe: An `IvyRunner.probe` result, fresh from the cache or run.
        budget: The caller's ``timeout``, which the probe's time came out of.
        probe_seconds: What the probe took; 0 for a fresh cached probe.

    Returns:
        The plan: its ``actions`` when there are public actions to run and
        budget left to run them, else its ``refusal`` (4 and 5) or its
        ``finished`` result (every other case).
    """
    scope = _action_fold_scope(isolate)
    status = probe.get("status")
    message = str(probe.get("message") or f"the public-action probe ended {status}")

    def _without_runs(outcome: dict, why: str, **kwargs: Any) -> _ActionFanOutPlan:
        return _ActionFanOutPlan(
            finished=_action_fan_out_without_runs(
                isolate, outcome, why, probe_seconds=probe_seconds, **kwargs
            )
        )

    if status == "timeout":
        outcome = _action_fold_envelope(
            isolate,
            _outcome.INCOMPLETE,
            "timeout",
            f"{scope}: the public-action probe used the budget before any "
            f"action could run, and the actions are unknown ({message})",
        )
        return _without_runs(outcome, "the public-action probe timed out")
    rejection = None
    if status != "ok":
        rejection = _probe_rejection(
            relative_path, probe, message, scope, isolate=isolate
        )
    if rejection is not None:
        failed, why = rejection
        return _without_runs(_action_fold_failure(isolate, failed), why, base=failed)
    if status != "ok":
        reason, message, why = _unread_probe(probe, message)
        outcome = _action_fold_envelope(
            isolate, _outcome.ERROR, reason, f"{scope}: {message}"
        )
        return _without_runs(outcome, why)

    isolates = probe.get("isolates") or {}
    entry = isolates.get(isolate)
    if entry is None:
        listed = ", ".join(sorted(isolates)) if isolates else "none"
        return _ActionFanOutPlan(
            refusal=(
                f"isolate={isolate!r} is not an isolate of this file, so "
                "fan_out=True has no public actions of it to run; its isolates "
                f"are: {listed}."
            )
        )
    if entry.get("skipped"):
        return _ActionFanOutPlan(
            refusal=(
                f"isolate={isolate!r} has no action ivy_check would check, so "
                f"fan_out=True cannot run its actions: {entry.get('skip_detail')}"
            )
        )
    if entry.get("error"):
        error = str(entry["error"]).strip()
        failed = _isolate_failure_result(
            relative_path,
            error,
            summary=(
                f"{scope}: the public-action probe could not create the "
                f"isolate: {error}"
            ),
        )
        return _without_runs(
            _action_fold_failure(isolate, failed),
            f"the public-action probe could not create isolate {isolate}",
            base=failed,
        )
    if entry.get("crashed"):
        outcome = _action_fold_envelope(
            isolate,
            _outcome.ERROR,
            "ivy_crashed",
            f"{scope}: {entry['crashed']}",
        )
        return _without_runs(
            outcome,
            f"Ivy died while the public-action probe built isolate {isolate}",
        )
    actions = list(entry.get("actions") or [])
    if not actions:
        outcome = _action_fold_envelope(
            isolate,
            _outcome.ERROR,
            "model_unavailable",
            f"{scope}: the public-action probe lists none, so there is "
            "nothing to check",
        )
        return _without_runs(outcome, f"isolate {isolate} has no public action")
    if budget - probe_seconds <= 0:
        outcome = _action_fold_envelope(
            isolate,
            _outcome.INCOMPLETE,
            "timeout",
            f"{scope}: the public-action probe used the budget "
            f"({probe_seconds:.2f} of {budget:.2f} s) before any action could run",
            unevaluated=actions,
        )
        return _without_runs(
            outcome, "the public-action probe used the budget", unevaluated=actions
        )
    return _ActionFanOutPlan(actions=tuple(actions))


async def _probe_for_fan_out(
    cache: dict[str, CacheEntry],
    abs_path: str,
    *,
    runner: IvyRunner,
    closure: IncludeClosure,
    content_sha: str,
    timeout: float,
) -> tuple[dict, float]:
    """The public-action probe of *abs_path*, and what it took from the budget.

    Both fan-outs read their list from it (67 R1): the isolate fan-out the
    isolates Ivy's whole-file check would check, the per-action fan-out one
    isolate's public actions. A fresh cached probe is its answer, so no
    subprocess runs and it costs nothing (controller Ruling 20), whatever
    ``use_cache`` says: that governs the verify cache. Otherwise the probe is
    the budget's first consumer, and what it takes comes out of the caller's
    ``timeout`` before the fair share is split (R3). `probe_and_cache` caches
    only an ``ok`` probe, so either fan-out's probe serves the other.

    Args:
        cache: The handler's probe cache, from `create_probe_cache`.
        abs_path: Absolute path of the entry file.
        runner: Keyword-only. The runner the checks go through.
        closure: Keyword-only. Its include closure, sampled before the probe.
        content_sha: Keyword-only. Its digest, sampled before the probe.
        timeout: Keyword-only. Seconds the probe may take: the caller's own.

    Returns:
        ``(probe, probe_seconds)``: an `IvyRunner.probe` result, fresh
        from the cache or run, and the seconds it took; 0 for a cached one.
    """
    lookup = cached_probe(cache, abs_path)
    if lookup.fresh and lookup.result is not None:
        return lookup.result, 0.0
    started = time.monotonic()
    probe = await probe_and_cache(
        cache,
        abs_path,
        runner=runner,
        closure=closure,
        content_sha=content_sha,
        timeout=timeout,
    )
    return probe, max(0.0, time.monotonic() - started)


def _fan_out_envelope(
    status: str,
    reason: str,
    detail: str,
    *,
    unevaluated: list[str] | None = None,
) -> dict:
    """A fold-level envelope for an isolate fan-out that ran no check.

    Args:
        status: An INCOMPLETE or ERROR status.
        reason: A reason of that status.
        detail: What happened, opening with ``fan-out:``.
        unevaluated: Keyword-only. The isolates never run, when they are
            known.

    Returns:
        A validated envelope with ``mode: "fan_out"``.
    """
    out = _outcome.make(
        "ivy_verify",
        status,
        reason=reason,
        detail=detail,
        evidence_=_outcome.evidence("checks", unevaluated=unevaluated),
        mode="fan_out",
        partial=_outcome.is_partial(reason),
    )
    _outcome.validate(out)
    return out


def _fan_out_failure(failed: dict) -> dict:
    """P5's FAIL ``diagnostic_error`` as the isolate fan-out's verdict on the file.

    The verdict is ``compute_verify_outcome``'s own for a model that fails to
    load, moded as the isolate fan-out's.

    Args:
        failed: `_isolate_failure_result`'s result for the file.

    Returns:
        A validated envelope with ``mode: "fan_out"``.
    """
    out = dict(_outcome.compute_verify_outcome(failed, None))
    out["mode"] = "fan_out"
    _outcome.validate(out)
    return out


class _IsolateFanOutPlan(NamedTuple):
    """What the public-action probe says about ``fan_out=True`` with no isolate.

    At most one field is set: the isolates to run, or a verdict reached with
    no run. With neither, the probe lists no isolate to fan out over, and the
    whole file runs.

    Attributes:
        isolates: The isolates to run, under Ivy's names, in the probe's
            (sorted) order.
        finished: A verdict reached with no run, returned as it is.
    """

    isolates: tuple[str, ...] = ()
    finished: dict | None = None


def _plan_isolate_fan_out(
    relative_path: str,
    probe: dict,
    *,
    budget: float,
    probe_seconds: float,
) -> _IsolateFanOutPlan:
    """Read the public-action probe for ``fan_out=True`` with no ``isolate=``.

    The fan-out runs each isolate Ivy's whole-file check of the entry point
    would check, under the full name Ivy gives it, in the probe's sorted
    order: every isolate the probe lists but ``this`` (`_TOP_LEVEL_SCOPE`),
    an ``extract`` and a ``trusted`` isolate (`_NEVER_CHECKED`). An isolate
    whose ``create_isolate`` failed or died in the probe runs like any other, so
    Ivy's own run reports its error. The semantic model's isolate rows are
    never read: every stored row is named ``iso``, which no ``isolate=``
    spelling reaches, and a Language Server's analysis writes none.

    The outcomes reached with no run mirror `_plan_action_fan_out`'s (1-3 and
    9), and none is cached or journalled. They are checked in this order:

    1. The probe timed out: INCOMPLETE ``timeout``; the isolates are unknown.
    2. The probe could not load the file, or it ended with no result and its
       output holds an error diagnostic: FAIL ``diagnostic_error``, carrying
       that error (22's P5).
    3. Any other failed probe, an unparseable one: ERROR ``internal_error``,
       carrying the probe's message; ERROR ``ivy_crashed``, carrying the
       exception, when Ivy died in it.
    4. The probe used the whole budget: INCOMPLETE ``timeout``, with every
       isolate it lists unevaluated.

    Args:
        relative_path: The file the caller asked about.
        probe: An `IvyRunner.probe` result, fresh from the cache or run.
        budget: Keyword-only. The caller's ``timeout``, which the probe's time
            came out of.
        probe_seconds: Keyword-only. What the probe took; 0 for a fresh
            cached probe.

    Returns:
        The plan: its ``isolates`` when there are isolates to run and budget
        left to run them, its ``finished`` result when no check runs, or
        neither when the whole file runs.
    """
    status = probe.get("status")
    message = str(probe.get("message") or f"the public-action probe ended {status}")

    def _without_runs(outcome: dict, why: str, **kwargs: Any) -> _IsolateFanOutPlan:
        return _IsolateFanOutPlan(
            finished=_result_without_runs(
                outcome, why, unit="isolate", probe_seconds=probe_seconds, **kwargs
            )
        )

    if status == "timeout":
        outcome = _fan_out_envelope(
            _outcome.INCOMPLETE,
            "timeout",
            f"fan-out: {_IVYS_LOAD} used the budget before any isolate could "
            f"run, and the isolates are unknown ({message})",
        )
        return _without_runs(outcome, "the public-action probe timed out")
    rejection = None
    if status != "ok":
        rejection = _probe_rejection(relative_path, probe, message, "fan-out")
    if rejection is not None:
        failed, why = rejection
        return _without_runs(_fan_out_failure(failed), why, base=failed)
    if status != "ok":
        reason, message, why = _unread_probe(probe, message)
        outcome = _fan_out_envelope(_outcome.ERROR, reason, f"fan-out: {message}")
        return _without_runs(outcome, why)

    isolates = [
        name
        for name, entry in sorted((probe.get("isolates") or {}).items())
        if name != _TOP_LEVEL_SCOPE and entry.get("skipped") not in _NEVER_CHECKED
    ]
    if budget - probe_seconds <= 0:
        outcome = _fan_out_envelope(
            _outcome.INCOMPLETE,
            "timeout",
            f"fan-out: {_IVYS_LOAD} used the budget ({probe_seconds:.2f} of "
            f"{budget:.2f} s) before any isolate could run",
            unevaluated=[*isolates, _TOP_LEVEL_SCOPE],
        )
        return _without_runs(
            outcome, "the public-action probe used the budget", unevaluated=isolates
        )
    return _IsolateFanOutPlan(isolates=tuple(isolates))


#: A host C++ build's report that an included file was not found, as clang
#: (``'linux/if_packet.h' file not found``) and gcc (``linux/if_packet.h: No
#: such file or directory``) word a ``cpp_compiler`` diagnostic's message. Each
#: captures the header. The tail is left open: clang can add text after it.
_MISSING_HEADER = (
    re.compile(r"^'(?P<header>.+?)' file not found"),
    re.compile(r"^(?P<header>.+?): No such file or directory"),
)


def _missing_host_headers(errors: list[dict]) -> list[str]:
    """The headers a compile's C++ build could not find, if they are its only errors.

    Args:
        errors: The compile's error-severity diagnostics.

    Returns:
        Each header named, in order and once; empty unless every error is a
        ``cpp_compiler`` diagnostic saying an included file was not found.
    """
    headers: list[str] = []
    for diag in errors:
        if diag.get("source") != "cpp_compiler":
            return []
        message = str(diag.get("message") or "").strip()
        match = next(
            (m for m in (p.match(message) for p in _MISSING_HEADER) if m), None
        )
        if match is None:
            return []
        if match["header"] not in headers:
            headers.append(match["header"])
    return headers


def _compile_stop_detail(result: dict, what: str) -> str:
    """Say why a compile stopped short, quoting the process's exit message."""
    exit_message = result.get("exit_message")
    detail = f"{what} ({exit_message})" if exit_message else what
    summary = result.get("error_summary")
    return f"{detail}: {summary}" if summary else detail


def _compile_outcome(
    result: dict, *, target: str | None = None, isolate: str | None = None
) -> dict:
    """Derive ``ivy_compile``'s outcome from one compile's result.

    First, a result carrying ``staging_failed`` reads ERROR ``staging_failed``:
    the compile folder could not be prepared, so the compiler never ran and
    nothing in the model was read. Then, in ``ivy_verify``'s
    order: a run that hit its timeout reads INCOMPLETE
    ``timeout``, whatever its partial output holds. Else a Python traceback
    with no word of Ivy's on the model reads ERROR ``ivy_crashed``, and a
    target or isolate Ivy refuses reads ERROR ``invalid_argument``. Else an
    error diagnostic reads FAIL ``diagnostic_error``, the error diagnostics as
    the evidence -- unless every error is the host's C++ build missing an
    included file, which reads ERROR ``environment_missing``: Ivy's front end
    and C++ generation passed, and this host cannot build the test binary. Else
    a failed run with no error diagnostic reads INCOMPLETE ``aborted``; nothing
    in it points at the model. Else PASS, one thing evaluated: the compile
    itself.

    Args:
        result: What the reply keeps of the compile. ``timed_out`` and
            ``exit_message`` are read with ``get``: a result without them
            reads as a run that did not time out and left no exit message.
        target: Keyword-only. The call's ``target``, to know Ivy's refusal of it.
        isolate: Keyword-only. The call's ``isolate``, likewise.

    Returns:
        A validated outcome envelope.
    """
    errors = _outcome.error_diagnostics(result)
    reason: str | None = None
    evidence: dict | None = None
    if result.get("staging_failed"):
        status, reason = _outcome.ERROR, "staging_failed"
        detail = f"nothing was compiled: {result['staging_failed']}"
    elif result.get("timed_out"):
        status, reason = _outcome.INCOMPLETE, "timeout"
        detail = _compile_stop_detail(result, "the compile did not finish")
    elif _outcome.ivy_crashed(result):
        status, reason = _outcome.ERROR, "ivy_crashed"
        detail = _outcome.crash_detail(result)
    elif _outcome.isolate_unknown(result, isolate):
        status, reason = _outcome.ERROR, "invalid_argument"
        detail = _outcome.unknown_isolate_detail(isolate)
    elif target and _outcome.ivy_reported(
        result, f"bad parameter value: target={target}"
    ):
        status, reason = _outcome.ERROR, "invalid_argument"
        detail = _bad_target(target)
    elif errors and (headers := _missing_host_headers(errors)):
        status, reason = _outcome.ERROR, "environment_missing"
        detail = (
            f"missing host header(s): {', '.join(headers)}. Ivy's front-end "
            "check and C++ generation passed; this host cannot build the test "
            "binary."
        )
    elif errors:
        status, reason = _outcome.FAIL, "diagnostic_error"
        subjects: list[str] = []
        for diag in errors:
            named = diag.get("file")
            if named and named not in subjects:
                subjects.append(named)
        detail = str(
            result.get("error_summary")
            or f"the compile reported {len(errors)} error diagnostic(s)"
        )
        evidence = _outcome.evidence(
            "diagnostics",
            evaluated=len(errors),
            refuted=len(errors),
            subjects=subjects,
        )
    elif result.get("success") is False:
        status, reason = _outcome.INCOMPLETE, "aborted"
        detail = _compile_stop_detail(
            result, "the compile failed with no error diagnostic"
        )
    else:
        status, detail = _outcome.PASS, ""
        evidence = _outcome.evidence("none", evaluated=1, discharged=1)
    out = _outcome.make(
        "ivy_compile",
        status,
        reason=reason,
        detail=detail,
        evidence_=evidence,
        partial=_outcome.is_partial(reason),
    )
    _outcome.validate(out)
    return out


def _model_info_outcome(
    result: dict, shown: str, *, isolate: str | None, exit_message: str
) -> dict:
    """Derive ``ivy_model_info``'s outcome from one ``ivy_show`` run's result.

    A run that hit its time limit reads INCOMPLETE ``timeout``. Else a Python
    traceback with no word of Ivy's on the model reads ERROR ``ivy_crashed``,
    and an isolate Ivy does not find ERROR ``invalid_argument``. Else any error
    diagnostic is the model Ivy rejects: FAIL ``diagnostic_error``, the errors
    as its evidence, naming the file each is in, or the file shown for an error
    that names none. Else a failed run reads INCOMPLETE ``aborted``. Else PASS,
    one thing evaluated: the show itself.

    Args:
        result: What the reply keeps of the run.
        shown: The file ``ivy_show`` was given, relative to the workspace root.
        isolate: Keyword-only. The call's ``isolate``, if any.
        exit_message: Keyword-only. How the process ended.

    Returns:
        A validated outcome envelope.
    """
    ended = {**result, "exit_message": exit_message}
    reason: str | None = None
    evidence: dict | None = None
    if result.get("timed_out"):
        status, reason = _outcome.INCOMPLETE, "timeout"
        detail = _compile_stop_detail(ended, "the show did not finish")
    elif _outcome.ivy_crashed(result):
        status, reason = _outcome.ERROR, "ivy_crashed"
        detail = _outcome.crash_detail(result)
    elif _outcome.isolate_unknown(result, isolate):
        status, reason = _outcome.ERROR, "invalid_argument"
        detail = _outcome.unknown_isolate_detail(isolate)
    elif errors := _outcome.error_diagnostics(result):
        status, reason = _outcome.FAIL, "diagnostic_error"
        subjects = list(dict.fromkeys(diag.get("file") or shown for diag in errors))
        # The summary words the first error, with its file when it has one.
        first = errors[0]
        detail = (
            str(result.get("error_summary") or first.get("message"))
            if first.get("file")
            else f"{shown}: {first.get('message')}"
        )
        evidence = _outcome.evidence(
            "diagnostics",
            evaluated=len(errors),
            refuted=len(errors),
            subjects=subjects,
        )
    elif result.get("success") is False:
        status, reason = _outcome.INCOMPLETE, "aborted"
        detail = _compile_stop_detail(
            ended, f"the show of {shown} failed with no error diagnostic"
        )
    else:
        status, detail = _outcome.PASS, ""
        evidence = _outcome.evidence("none", evaluated=1, discharged=1)
    out = _outcome.make(
        "ivy_model_info",
        status,
        reason=reason,
        detail=detail,
        evidence_=evidence,
        partial=_outcome.is_partial(reason),
    )
    _outcome.validate(out)
    return out


def register_verification_tools(mcp: Any, ctx: Any) -> None:
    """Register verification-related MCP tools.

    Their runs all go through one Ivy runner, made here. It reads the
    context's include resolver and staging root when each run starts, so a
    resolver built after registration is the one the next run stages through.
    """
    runner = IvyRunner(
        ServerInterpreter(),
        lambda: RunWorkspace(
            resolver=ctx.include_resolver, staging_dir=ctx.staging_dir
        ),
    )

    async def _check(
        path: str,
        isolate: str | None,
        budget: float,
        *,
        action: str | None,
        seed: int | None,
    ) -> dict[str, Any]:
        """Run Ivy's checker once, for a call or for one unit of a fan-out.

        A run that found Ivy missing carries ``cannot_run``. When every run of
        the call did, the call answers `_ivy_missing`; else such a unit of a
        fan-out reads INCOMPLETE ``aborted``, its detail the refusal, beside the
        units that ran.
        """
        run = await runner.check(
            path=path, isolate=isolate, action=action, seed=seed, timeout=budget
        )
        checked = _reply_of(run, _CHECK_KEYS, when_set=("timed_out", "cannot_run"))
        _enrich_counterexample(checked)
        return checked

    _verify_cache, _verify_cache_lock, _verify_in_flight = create_cache()
    # The public-action probe's cache (controller Ruling 1): read with
    # `cached_probe`, filled with `probe_and_cache`; bounded like _verify_cache.
    _probe_cache = create_probe_cache()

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
                "available; a repeat of the same check within "
                "progress_retention is answered from the earlier run "
                "(Recovered from), whatever use_cache says."
            ),
        ] = False,
        compact: Annotated[
            bool,
            Field(
                description="When True (default), leave raw_output out; "
                "full_output then names the file that keeps it. The "
                "structured counterexample and its counterexample_trace "
                "summary are kept."
            ),
        ] = True,
        timeout: Annotated[
            float,
            Field(
                description="Maximum seconds to wait for ivy_check (default "
                "120); models with many isolates may need longer. Under "
                "fan_out it is the budget for the whole fan-out, shared "
                "between its runs; either fan-out first spends what "
                "its public-action probe takes. A value above the tool's effective "
                "budget (900 s by default; tool_timeouts.ivy_verify in "
                ".ivy-lsp.yaml raises it) is refused."
            ),
        ] = 120.0,
        fan_out: Annotated[
            bool,
            Field(
                description="When True, verify in separate runs sharing "
                "timeout fairly: each isolate ivy_check checks (no isolate=), "
                "or each public action of isolate=. Names runs with no verdict "
                "and units with nothing to prove."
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
        action: Annotated[
            str | None,
            Field(
                description="Optional exported action of isolate= to check "
                "alone (ext: prefix accepted). Needs isolate=; refused with "
                "fan_out=True. Only that action's preservation of the "
                "invariants is checked."
            ),
        ] = None,
        seed: Annotated[
            int | None,
            Field(
                # Strict (controller Ruling 18a): pydantic's lax mode ran
                # seed=true as seed 1 and seed="5" as 5 before the handler's
                # own check could refuse them. It leaves the JSON schema as is.
                strict=True,
                description="Optional solver seed (Ivy's seed=, Z3's random "
                "seed): a non-negative integer. 0 is Ivy's default, the same "
                "run as none; any other seed is its own run, cached apart and "
                "journalled with it.",
            ),
        ] = None,
    ) -> dict:
        """Runs ivy_check on an Ivy file to verify formal properties.

        Returns: {success, diagnostics: [{file, line, severity, message}], \
check_results, cached, duration_seconds, warnings?, journal_event_ids?, \
journal_protocol_dir?, full_output?, preserved_output?, recovered_from?, completed_at?}

        When raw_output is left out (compact) or cut, full_output is the path of a \
file in the session's folder holding the checker's whole output (its list of checks, \
not a trace), or says why none was kept.

        preserved_output names the run's whole output kept, never rotated, in the \
protocol's preserved-output store ({digest, size, sub_kind, protocol}), or says why \
none was kept.

        Run ivy_compile first to catch compilation errors. For fast structural lint, \
use ivy_diagnostics mode=structural.

        A per-action check (action=) is not an isolate verdict: only that action's \
preservation of the invariants is checked; initialization and properties are not.

        IMPORTANT: verification takes 30s-10min depending on model complexity. Use \
compact=True (default) to reduce output size.
        """
        # An empty isolate is no isolate, as the engine already reads it
        # (controller Ruling 24). Normalised first, before validation and
        # keying: `isolate is not None` would otherwise make fan_out=True with
        # isolate="" run the public-action probe, up to the whole timeout,
        # only to refuse an isolate named "".
        isolate = isolate or None

        refusal = _refusal_unless_ready(runner, "check", "ivy_verify")
        if refusal is not None:
            return refusal
        logger.debug(
            "[ivy_verify] workspace=%s, args=%r",
            ctx.root,
            {
                "relative_path": relative_path,
                "isolate": isolate,
                "use_cache": use_cache,
                "action": action,
                "seed": seed,
            },
        )

        with trace_tool(
            "ivy_verify",
            {
                "relative_path": relative_path,
                "isolate": isolate,
                "use_cache": use_cache,
                "fan_out": fan_out,
                "action": action,
                "seed": seed,
            },
        ) as _tt:
            abs_path, err = validated_path_or_error(ctx, relative_path, "ivy_verify")
            if err:
                _tt[0] = err
                return err
            assert abs_path is not None
            refusal = _no_ivy_file(relative_path, abs_path, "ivy_verify")
            if refusal is not None:
                _tt[0] = refusal
                return refusal

            refusal = _ivy_param_refusal("isolate", isolate, "ivy_verify")
            if refusal is None and protocol:
                refusal = home_refusal(ctx, protocol, "ivy_verify")
            if refusal is not None:
                _tt[0] = refusal
                return refusal

            # action= and seed= (map #9's 33 ruling 1): argument errors that
            # name the argument, in 22's order -- P1, P2, the ext: strip and
            # shape (67 R4), then seed. None of them is journalled (Ruling 10):
            # no check ran. `bare_action` is what is forwarded, keyed,
            # journalled and labelled from here on; `seed_key` is 0 for none.
            try:
                bare_action = _bare_action(action, isolate, fan_out)
                seed_key = _seed_key(seed)
            except ValueError as exc:
                _tt[0] = invalid_argument("ivy_verify", str(exc))
                return _tt[0]
            seed_arg = seed_key or None

            # A per-action call reads the cached public-action probe, and only
            # a cached one: it never runs the probe (67 R2).
            known_actions: list[str] | None = None
            if bare_action is not None:
                assert isolate is not None  # _bare_action refused it otherwise
                verdict = _judge_against_cached_probe(
                    cached_probe(_probe_cache, abs_path), isolate, bare_action
                )
                if verdict.refusal is not None:
                    _tt[0] = invalid_argument("ivy_verify", verdict.refusal)
                    return _tt[0]
                if verdict.isolate_error is not None:
                    # P5: the word ivy_verify gives a model that fails to load.
                    # No check ran, so nothing is cached, claimed, dated or
                    # journalled (Ruling 10), and the warnings say so.
                    from ivy_lsp.mcp.tools import verify_journal

                    failed = _isolate_failure_result(
                        relative_path, verdict.isolate_error
                    )
                    failed["cached"] = False
                    failed["warnings"] = [
                        f"{verify_journal._NOT_JOURNALLED}no check ran: the cached "
                        f"public-action probe could not create isolate {isolate}"
                    ]
                    _tt[0] = _with_verify_outcome(failed, isolate, action=bare_action)
                    return _tt[0]
                known_actions = verdict.known_actions

            # A fan-out and a whole-file run over the same file are different
            # verifications over different scopes, so they get different keys.
            # Sharing ``(abs_path, None)`` let a plain request be answered from
            # cache with a fan-out's PASS -- for the top-level scope, which a
            # fan-out never attempts. The slot is chosen so no real isolate name
            # can produce it; see `FAN_OUT_CACHE_SLOT`.
            #
            # Keyed on what the caller *asked for*, not on what fan-out turned
            # out to do: the probe runs after the run is claimed. A fan-out
            # whose probe lists no isolate to fan out over runs the whole file
            # and stores that result in the fan-out slot, where a later fan-out
            # request finds a verdict over a wider scope than it asked for --
            # never a narrower one. The answer is fixed by the closure the
            # entry is dated by, so the stored run is never served once untrue.
            #
            # The action and the seed are key parts too (map #9's 33 ruling 3,
            # 67 R5): a per-action run never answers a whole-isolate call or the
            # reverse, and a different seed is a different run. One key serves
            # the cache, the in-flight set and the fingerprint ledger.
            #
            # ``fan_out=True`` with ``isolate=I`` is the per-action fan-out (map
            # #9's 33 ruling 5). Its fold speaks for I's public actions, never
            # for I as a whole, so it takes the reserved action slot: a
            # whole-isolate call is never served the fold, nor the reverse.
            # Its sub-runs are ordinary per-action entries; see Phase 3.
            action_fan_out = fan_out and isolate is not None
            cache_key = _call_cache_key(
                abs_path, isolate, bare_action, seed_key, fan_out
            )

            # Phase 1: Acquire lock, check cache / in-flight
            async with _verify_cache_lock:
                if use_cache and cache_key in _verify_cache:
                    entry = _verify_cache[cache_key]
                    if cache_is_fresh(entry, abs_path):
                        recovery.note_stamp(_closure_stamp(abs_path, entry))
                        cached_result = dict(entry.result)
                        cached_result["cached"] = True
                        _tt[0] = _with_verify_outcome(
                            cached_result,
                            isolate,
                            action=bare_action,
                            known_actions=known_actions,
                        )
                        return _tt[0]
                    else:
                        # Stale — remove from cache
                        del _verify_cache[cache_key]

                # In-flight dedup: ALWAYS check, regardless of use_cache.
                # Prevents spawning duplicate ivy_check for the same
                # (file, isolate, action, seed) key.  use_cache=False callers
                # that reach here still get a fresh run — just sequentially,
                # not concurrently; a repeat of the same check within
                # progress_retention never reaches here, being answered from
                # the earlier run before this body runs. Two identical calls join
                # on the first call's record before reaching here, keyed by this
                # same key, so the wait below is reached only when the call
                # holding the key has no unfinished record: recovery is off
                # (progress_retention=0), a second cancel ended the wait for a
                # run that is still being stopped, or a record left the progress
                # table. It never covered a fan-out's sub-runs: they call the
                # checker directly and claim no key.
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
                                    recovery.note_stamp(_closure_stamp(abs_path, entry))
                                    cached_result = dict(entry.result)
                                    cached_result["cached"] = True
                                    _tt[0] = _with_verify_outcome(
                                        cached_result,
                                        isolate,
                                        action=bare_action,
                                        known_actions=known_actions,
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
            skipped: list[str] = []
            try:
                # Sampled before the run for the same reason as the digest
                # above, and now also because fan-out needs the closure to find
                # the isolates. An include edited mid-run then shows up as a
                # mismatch and forces a re-verification instead of being
                # recorded as the state the verdict was proved against.
                closure = resolve_include_closure(abs_path, ctx.include_resolver)

                fan_out_isolates: list[str] = []
                fan_out_actions: list[str] = []
                probe: dict = {}
                probe_seconds = 0.0
                fan_out_skipped_reason: str | None = None
                if fan_out:
                    # The probe asks for no module, and Ivy may have gone missing
                    # since the call began, so ask here what a check would be
                    # refused with. No check ran: only the slot is released. Ivy
                    # leaving between here and the probe's own import of it reads
                    # as a probe that cannot be read.
                    missing = runner.refusal("check")
                    if missing is not None:
                        async with _verify_cache_lock:
                            _verify_in_flight.discard(cache_key)
                        _tt[0] = _ivy_missing(missing, "ivy_verify")
                        return _tt[0]
                    # Both fan-outs read their list from the public-action
                    # probe (67 R1): the isolates, or isolate='s actions.
                    probe, probe_seconds = await _probe_for_fan_out(
                        _probe_cache,
                        abs_path,
                        runner=runner,
                        closure=closure,
                        content_sha=content_sha,
                        timeout=timeout,
                    )
                if action_fan_out:
                    assert isolate is not None  # action_fan_out says so
                    plan = _plan_action_fan_out(
                        relative_path,
                        isolate,
                        probe,
                        budget=timeout,
                        probe_seconds=probe_seconds,
                    )
                    finished = plan.finished
                    if plan.refusal is not None or finished is not None:
                        # No check ran (controller Ruling 10): nothing is
                        # cached, dated or journalled. The slot this call
                        # claimed is released here, since this return bypasses
                        # Phase 3; a leaked one would hold the next caller in
                        # the 60-second dedup poll.
                        async with _verify_cache_lock:
                            _verify_in_flight.discard(cache_key)
                        if finished is None:
                            # The bare argument error every other one is
                            # (controller Ruling 23).
                            _tt[0] = invalid_argument("ivy_verify", str(plan.refusal))
                            return _tt[0]
                        _tt[0] = finished
                        return _tt[0]
                    fan_out_actions = list(plan.actions)
                elif fan_out:
                    isolate_plan = _plan_isolate_fan_out(
                        relative_path,
                        probe,
                        budget=timeout,
                        probe_seconds=probe_seconds,
                    )
                    if isolate_plan.finished is not None:
                        # No check ran (Ruling 10), so the slot is released
                        # here, as the per-action fan-out's is above.
                        async with _verify_cache_lock:
                            _verify_in_flight.discard(cache_key)
                        _tt[0] = isolate_plan.finished
                        return _tt[0]
                    fan_out_isolates = list(isolate_plan.isolates)
                    if not fan_out_isolates:
                        fan_out_skipped_reason = _NONE_TO_CHECK

                def _entry(payload: dict) -> CacheEntry:
                    """Build the cache entry for one result, stored or not.

                    The ledger dates every result from the entry built here,
                    so a result the cache refuses is dated from the same
                    fields an entry it keeps would carry.

                    Args:
                        payload: The result (copied).

                    Returns:
                        The entry, carrying the result and its fingerprint.
                    """
                    return CacheEntry(
                        result=dict(payload),
                        file_mtime=get_file_mtime(abs_path),
                        include_mtimes=dict(closure.mtimes),
                        content_sha=content_sha,
                        closure_complete=closure.complete,
                    )

                def _store(key: VerifyKey, entry: CacheEntry) -> None:
                    """Cache one entry. Caller must hold ``_verify_cache_lock``.

                    Args:
                        key: The result's `VerifyKey`, from `verify_cache_key`.
                        entry: The entry `_entry` built for the result.
                    """
                    _verify_cache[key] = entry
                    evict_oldest(_verify_cache)

                # Phase 2: Run subprocess WITHOUT holding lock. Every run of
                # the call gets its seed (controller Ruling 16).
                if fan_out_actions:
                    assert isolate is not None  # only action_fan_out sets them

                    async def _run_action(act: str, budget: float) -> dict:
                        # One action of isolate=, through the runner the
                        # single-action path uses (map #9's 33 ruling 5).
                        return await _check(
                            abs_path, isolate, budget, action=act, seed=seed_arg
                        )

                    # The isolate fan-out's own schedule, over what the probe
                    # left of the budget (67 R3): no second scheme.
                    runs, skipped = await _run_isolates(
                        _run_action,
                        fan_out_actions,
                        timeout - probe_seconds,
                        unit="action",
                    )
                    result = _merge_action_fan_out(
                        isolate, runs, skipped, probe_seconds
                    )
                elif fan_out_isolates:

                    async def _run_one(iso: str, budget: float) -> dict:
                        return await _check(
                            abs_path, iso, budget, action=None, seed=seed_arg
                        )

                    runs, skipped = await _run_isolates(
                        _run_one, fan_out_isolates, timeout - probe_seconds
                    )
                    result = _merge_fan_out(runs, skipped, probe_seconds)
                else:
                    # A fan-out whose probe listed no isolate to fan out over
                    # runs the whole file under what the probe left; any
                    # other call spent no probe time.
                    result = await _check(
                        abs_path,
                        isolate,
                        timeout - probe_seconds,
                        action=bare_action,
                        seed=seed_arg,
                    )
                    if fan_out:
                        result["fan_out"] = False
                        result["probe_seconds"] = round(probe_seconds, 2)
                        result["fan_out_skipped_reason"] = fan_out_skipped_reason

                units = [sub for _name, _budget, sub in runs] or [result]
                if all(unit.get("cannot_run") for unit in units):
                    # No check ran, so nothing is cached, dated or journalled,
                    # and the slot is released here, as for a fan-out whose
                    # probe left nothing to run.
                    async with _verify_cache_lock:
                        _verify_in_flight.discard(cache_key)
                    _tt[0] = _ivy_missing(units[0]["error_summary"], "ivy_verify")
                    return _tt[0]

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
                    # entries below never carry -- under the call's seed. A
                    # per-action sub-run is stored the way an explicit action=
                    # call stores one, so a later action= call is served it.
                    # Each is stored only when its own outcome is cacheable,
                    # computed with the arguments its merge computed it with.
                    every_run_cacheable = True
                    for name, _budget, sub in runs:
                        if action_fan_out:
                            sub_key = verify_cache_key(
                                abs_path, isolate, name, seed_key
                            )
                            sub_outcome = _outcome.compute_verify_outcome(
                                sub, isolate, requested_action=name
                            )
                        else:
                            sub_key = verify_cache_key(abs_path, name, None, seed_key)
                            sub_outcome = _outcome.compute_verify_outcome(sub, name)
                        if _outcome.is_cacheable(sub_outcome):
                            _store(sub_key, _entry(sub))
                        else:
                            every_run_cacheable = False

                    if fan_out_actions or fan_out_isolates:
                        # The merged entry is stored only when every unit
                        # reached a cacheable verdict. Its folded outcome cannot
                        # decide this alone: a refutation in one unit outranks a
                        # timeout in another, and a skipped unit has no outcome.
                        cacheable = every_run_cacheable and not skipped
                    else:
                        cacheable = _outcome.is_cacheable(
                            _outcome.compute_verify_outcome(
                                result,
                                isolate,
                                requested_action=bare_action,
                                known_actions=known_actions,
                            )
                        )
                    entry = _entry(result)
                    if cacheable:
                        _store(cache_key, entry)
                        # What a repeat call of this call is dated by: the
                        # closure this entry was sampled with, before the run.
                        recovery.note_stamp(_closure_stamp(abs_path, entry))

                    # Date the result the caller is about to receive, whether
                    # or not it was stored. One record per call, for the entry
                    # slot only: a fan-out's sub-runs are cached individually,
                    # but the caller received one result and it is that result
                    # a reader asks about. Inside the lock, so the fingerprint
                    # is the entry built from that result, under the same lock
                    # that stores it.
                    _record_fingerprint(
                        ctx,
                        relative_path,
                        cache_key,
                        entry,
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
                            seed=seed_key,
                        )

                    _verify_in_flight.discard(cache_key)
            except BaseException:
                # A cancel too: a key left behind would hold the next call for
                # this file in the wait above.
                async with _verify_cache_lock:
                    _verify_in_flight.discard(cache_key)
                raise

            # The verdict and the journal rows are read from the run as it
            # ended, BEFORE the compact strip and the raw-output cap, which the
            # tool wrapper applies once this returns (controller Ruling 19). Ivy's
            # refusal of an unknown action can survive only as raw_output's last
            # non-empty line (Ruling 12), so either cut turned ERROR unknown_action
            # into INCOMPLETE aborted, on the fresh result and in its journal row,
            # while the cache hit, which reads the stored unstripped copy, said
            # unknown_action. The two steps sit together so they always read the
            # same dict.
            _with_verify_outcome(
                result, isolate, action=bare_action, known_actions=known_actions
            )

            from ivy_lsp.mcp.tools import verify_journal

            # Each fan-out sub-run is journalled on its own, never the merged
            # dict. ``verify_result_events`` reads the merged shape as one run:
            # a single unfinished isolate makes it INCOMPLETE, and an
            # INCOMPLETE run with no isolate= requested yields one event under
            # ALL_ISOLATES -- so journalling the merge would replace every
            # verdict the other isolates did reach with one run-level word, on
            # the surface the hooks read.
            #
            # A per-action fan-out's sub-run is journalled under its isolate
            # with its action, from its own unstripped result (controller
            # Ruling 19), and its merged fold never: with no sub-run at all,
            # there is no row to write (Ruling 10), never one whole-isolate
            # row for the fold.
            #
            # A sub-run Ivy found nothing to prove in writes no row either: its
            # warning names its isolate or action (317's R7), and the names
            # differ, so the dedupe below keeps one per empty sub-run.
            journal_warnings: list[str] = []
            if runs or action_fan_out:
                for name, _budget, sub in runs:
                    if action_fan_out:
                        sub_warnings = verify_journal.journal_verify_result(
                            ctx,
                            relative_path,
                            isolate,
                            sub,
                            protocol,
                            action=name,
                            seed=seed_arg,
                            fan_out_sub_run=True,
                        )
                    else:
                        sub_warnings = verify_journal.journal_verify_result(
                            ctx,
                            relative_path,
                            name,
                            sub,
                            protocol,
                            seed=seed_arg,
                            fan_out_sub_run=True,
                        )
                    journal_warnings.extend(sub_warnings)
                    # The writer records what it wrote on the sub-run dict it
                    # was handed; the merged result is what the caller (and the
                    # stamping hook) sees, so lift the ids onto it.
                    if sub.get("journal_event_ids"):
                        result.setdefault("journal_event_ids", []).extend(
                            sub["journal_event_ids"]
                        )
                        result["journal_protocol_dir"] = sub["journal_protocol_dir"]
                if not runs:
                    journal_warnings.append(
                        _no_check_ran_warning(
                            "the budget was spent before the first action started"
                        )
                    )
                # One cause -- no active workflow, say -- yields the identical
                # warning once per isolate. Saying it N times tells the caller
                # nothing the first one did not.
                journal_warnings = list(dict.fromkeys(journal_warnings))
            else:
                # With the call's protocol, action and seed (drift item (c)):
                # every row of an action-scoped run carries its action, and a
                # non-zero seed is carried too.
                journal_warnings = verify_journal.journal_verify_result(
                    ctx,
                    relative_path,
                    isolate,
                    result,
                    protocol,
                    action=bare_action,
                    seed=seed_arg,
                )
            if journal_warnings:
                result.setdefault("warnings", []).extend(journal_warnings)

            # The result leaves here with the checker's whole raw_output. The
            # compact strip and the cut are the tool wrapper's, applied to
            # this result and to a cache hit alike, on the side of the server
            # the session's client called (mcp/tools/full_output.py). The
            # structured counterexample stays either way: it is the
            # machine-addressable form callers need to locate a failure, and
            # it is bounded in size unlike raw_output.
            _tt[0] = result
            return _tt[0]

    def _recovery_fingerprint(call: dict) -> str | None:
        """Return a verify call's fingerprint: its cache key.

        So ``use_cache``, ``compact``, ``timeout`` and the output caps never
        split one check. A call the body would refuse has none.

        Args:
            call: The call's arguments with the tool's defaults filled in.

        Returns:
            The key as JSON, or None.
        """
        isolate = call.get("isolate") or None
        fan_out = bool(call.get("fan_out"))
        abs_path, err = validated_path_or_error(
            ctx, call.get("relative_path"), "ivy_verify"
        )
        if err or abs_path is None:
            return None
        try:
            if isolate:
                _validate_ivy_param(isolate)
            bare_action = _bare_action(call.get("action"), isolate, fan_out)
            seed_key = _seed_key(call.get("seed"))
        except ValueError:
            return None
        key = _call_cache_key(abs_path, isolate, bare_action, seed_key, fan_out)
        return json.dumps(list(key))

    # A repeat verify is the same call by its cache key, and fresh by its
    # closure check, never by the workspace's files. Its journal rows are its
    # caller's: a recovery by another session or protocol names none of them.
    from ivy_lsp.mcp.tools import verify_journal

    recovery.register(
        getattr(ivy_verify, "__wrapped__", ivy_verify),
        fingerprint=_recovery_fingerprint,
        is_fresh=_closure_is_fresh,
        per_run=verify_journal.drop_run_journal,
    )

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_compile(
        relative_path: Annotated[
            str,
            Field(
                description="The .ivy file to compile, relative to the workspace "
                "root or to its protocol-testing/."
            ),
        ],
        target: Annotated[
            str,
            Field(
                description='What ivyc generates: "test" (default, a randomized '
                'tester), "impl", "gen", "repl" or "class". Another '
                "value is refused."
            ),
        ] = "test",
        isolate: Annotated[
            str | None,
            Field(
                description="Optional name of the one isolate to compile (letters, "
                "digits, '_' and '.'). A name Ivy does not find is "
                "refused."
            ),
        ] = None,
        protocol: Annotated[
            str | None,
            Field(
                description="Where to keep this run's whole output for good: with "
                "the workflow records of this protocol, or of "
                '"plugin" (work on the plugin itself). Never derived '
                "from relative_path; omitted, only a reply that was cut "
                "is kept, in the session's folder."
            ),
        ] = None,
    ) -> dict:
        """Checks that an Ivy file compiles with ivyc.

        It runs in this server's own interpreter, in a private folder removed after; \
it keeps no binary.

        Use it to check a test after an edit to it or to a file it includes, and \
before ivy_verify.

        Returns: {success: bool, diagnostics: [{file, line, severity, message, \
source}], error_summary, raw_output, duration_seconds, exit_message, timed_out?, \
staging_failed?, preserved_output}. exit_message is how the process ended (OK, Exit \
code N, Timed out after Ns). preserved_output names the run's whole output kept in the \
protocol's preserved-output store ({digest, size, sub_kind, protocol}), or says why \
none was kept. A diagnostic's source is ivy_check (Ivy's front-end check), ivy_error \
(an Ivy error traceback), cpp_compiler (the host's C++ build of the generated code) or \
python_exception.

        A result whose only error comes from cpp_compiler means the front-end check \
and C++ generation passed and the host's C++ build failed.

        Outcomes: PASS. FAIL diagnostic_error: an error diagnostic, the errors as its \
evidence. ERROR environment_missing: every error is a cpp_compiler report of a header \
this host lacks, or Ivy is not installed in this interpreter. ERROR ivy_crashed: Ivy \
itself failed. ERROR staging_failed (the cause): nothing was compiled, as for a \
layered file with no layer folder here yet, or a file name with a character that a \
shell may read. INCOMPLETE timeout: the run was cut. INCOMPLETE \
aborted: any other failed run.

        A run is cut at compile_timeout, 300 s by default.

        For property checking without compilation, use ivy_verify instead. Use \
ivy_diagnostics mode=structural for fast lint.
        """
        refusal = _refusal_unless_ready(runner, "compile", "ivy_compile")
        if refusal is not None:
            return refusal
        logger.debug(
            "[ivy_compile] workspace=%s, args=%r",
            ctx.root,
            {
                "relative_path": relative_path,
                "target": target,
                "isolate": isolate,
            },
        )

        with trace_tool(
            "ivy_compile",
            {"relative_path": relative_path, "target": target, "isolate": isolate},
        ) as _tt:
            abs_path, err = validated_path_or_error(ctx, relative_path, "ivy_compile")
            if err:
                _tt[0] = err
                return err
            assert abs_path is not None
            refusal = _no_ivy_file(relative_path, abs_path, "ivy_compile")
            if refusal is not None:
                _tt[0] = refusal
                return refusal

            refusal = (
                _ivy_param_refusal("target", target, "ivy_compile")
                if target
                else invalid_argument("ivy_compile", _bad_target(target))
            ) or _ivy_param_refusal("isolate", isolate, "ivy_compile")
            if refusal is None and protocol:
                refusal = home_refusal(ctx, protocol, "ivy_compile")
            if refusal is not None:
                _tt[0] = refusal
                return refusal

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
                # The ledger's one key shape (67 R5): no action, seed 0.
                _record_fingerprint(
                    ctx,
                    relative_path,
                    verify_cache_key(abs_path, isolate),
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

            # Cut at compile_timeout, the key that raises the budget a timeout
            # hits; the tool's own row derives from it (infra/config.py).
            run = await runner.compile(
                path=abs_path,
                target=target,
                isolate=isolate,
                timeout=get_config().compile_timeout,
            )
            if run["cannot_run"]:
                _tt[0] = _ivy_missing(run["error_summary"], "ivy_compile")
                return _tt[0]
            result = _reply_of(
                run, _COMPILE_KEYS, when_set=("timed_out", "staging_failed")
            )

            raw = result.get("raw_output")
            if isinstance(raw, str) and (raw or result["success"]):
                preserved.keep_tool_output(result, ctx, protocol, raw.encode("utf-8"))
            elif result["duration_seconds"]:
                result[preserved.FIELD] = preserved.REASON_NO_OUTPUT

            _date_compile(result)
            # Attached after the dating: the ledger prefers an outcome's
            # status, and a compile is dated as a tool call, never as PASS.
            result["outcome"] = _compile_outcome(result, target=target, isolate=isolate)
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

        A model Ivy rejects reads FAIL diagnostic_error, the file named; a run that hit
        its time limit, INCOMPLETE timeout; an Ivy that died on a Python exception,
        ERROR ivy_crashed; any other failed run, INCOMPLETE aborted.

        Args:
            relative_path: Relative path to the .ivy file to inspect.
            isolate: Optional isolate name for a specific isolate.
        """
        refusal = _refusal_unless_ready(runner, "show", "ivy_model_info")
        if refusal is not None:
            return refusal
        logger.debug(
            "[ivy_model_info] workspace=%s, args=%r",
            ctx.root,
            {"relative_path": relative_path, "isolate": isolate},
        )
        with trace_tool(
            "ivy_model_info", {"relative_path": relative_path, "isolate": isolate}
        ) as _tt:
            abs_path, err = validated_path_or_error(
                ctx, relative_path, "ivy_model_info"
            )
            if err:
                _tt[0] = err
                return err
            assert abs_path is not None
            refusal = _no_ivy_file(relative_path, abs_path, "ivy_model_info")
            if refusal is not None:
                _tt[0] = refusal
                return refusal

            refusal = _ivy_param_refusal("isolate", isolate, "ivy_model_info")
            if refusal is not None:
                _tt[0] = refusal
                return refusal

            # Auto-redirect: with no isolate, show the file's check target so
            # ivy_show has context: the file itself when it has a test scope,
            # else an enclosing test entry point, else an enclosing harness.
            effective_path = abs_path
            redirect_failure: str | None = None
            redirect_read = False
            if not isolate:
                try:
                    # The redirect reads the test scopes, so it waits for the
                    # deep index: while it runs the file is shown as itself. An
                    # early end is read on both sides of the graph: a Re-index can
                    # start in between, or while ivy_show runs.
                    ended_early = deep_index_ended_early(ctx)
                    graph, graph_status = await read_req_graph(
                        ctx, wait_for_deep_index=True
                    )
                    redirect_read = graph is not None
                    if graph is None:
                        state = req_graph_state(graph_status)
                        if graph_still_building(graph_status):
                            redirect_failure = f"pending (requirement graph {state})"
                            log = logger.info
                        else:
                            redirect_failure = f"failed (requirement graph {state})"
                            log = logger.warning
                        log(
                            "[ivy_model_info] requirement graph %s; %s was not "
                            "redirected to a test entry point",
                            state,
                            relative_path,
                        )
                    elif hasattr(graph, "check_target"):
                        target = graph.check_target(abs_path)
                        if target is not None and target != abs_path:
                            effective_path = target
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
            run = await runner.show(
                path=effective_path, isolate=isolate, coi=bool(isolate)
            )
            if run["cannot_run"]:
                _tt[0] = _ivy_missing(run["error_summary"], "ivy_model_info")
                return _tt[0]
            result = _reply_of(run, _SHOW_KEYS, when_set=("timed_out",))
            result["outcome"] = _model_info_outcome(
                result,
                os.path.relpath(effective_path, ctx.root),
                isolate=isolate,
                exit_message=run["exit_message"],
            )

            # If redirected, note the original file in the result
            if effective_path != abs_path:
                result["redirected_from"] = relative_path
                result["redirected_to"] = os.path.relpath(effective_path, ctx.root)
            if redirect_failure is not None:
                result["redirect"] = redirect_failure
            if redirect_read:
                ended_early = ended_early or deep_index_ended_early(ctx)
                if ended_early is not None:
                    result["deep_index_ended_early"] = ended_early

            _tt[0] = result
            return _tt[0]

    from ivy_lsp.mcp.tools.diagnostics_tool import register_diagnostic_tools

    def _cache_summary() -> dict:
        return get_cache_summary(_verify_cache)

    ctx.get_verify_cache_summary = _cache_summary
    register_diagnostic_tools(mcp, ctx, _cache_summary)
