"""Deterministic ``verify_result`` journal producer for ``ivy_verify``.

Derives one event per isolate from a completed ``ivy_check`` run and
appends them to the protocol's workflow journal under one lock. The
payload is ``status`` and ``isolate``, plus an optional ``reason``, an
optional ``action`` on every event of an action-scoped run, and an optional
``seed`` when the run's solver seed was non-zero (map #9's 33 ruling 3;
``workflow_state._EVENT_PAYLOAD_SCHEMA`` is the engine's copy of the
plugin's journaling contract §3). This module is the event's only code
producer. Every word it writes is the one
:func:`ivy_lsp.mcp.outcome.compute_verify_outcome` derived for the same run,
so the journal and the tool result cannot describe one run differently. An
isolate is PASS only when at least one of its checks was evaluated. A run
that reached no per-isolate verdict is journalled once, under the requested
isolate or under :data:`ALL_ISOLATES` when none was requested.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from ivy_lsp.mcp.outcome import ERROR, FAIL, INCOMPLETE, PASS, VACUOUS
from ivy_lsp.mcp.outcome import check_evaluated as _evaluated
from ivy_lsp.mcp.outcome import compute_verify_outcome as _verify_outcome
from ivy_lsp.mcp.outcome import isolate_summary as _isolate_summary
from ivy_lsp.mcp.tools._helpers import identifier_problem
from ivy_lsp.mcp.tools.workflow_state import (
    _append_journal_entries,
    _read_active_state,
    _resolve_protocol_dir,
    _state_dir,
)

logger = logging.getLogger(__name__)

EVENT_TYPE = "verify_result"

_NOT_JOURNALLED = "verify_result not journalled: "

#: The ``isolate`` a run-level word is journalled under when no isolate was
#: requested. ``ivy_check`` without ``isolate=`` checks every isolate in the
#: file, so a run that reached no per-isolate verdict -- a timeout, an abort,
#: a model that failed to load -- has no single isolate to name and used to be
#: journalled as nothing at all. Measured 2026-09-10 (hook-tool-contract map,
#: ticket 07): 27 completed un-narrowed ``ivy_verify`` runs, zero
#: ``verify_result`` events, so every drift card and PROJECT.md ``last_verify``
#: read NOT_RUN for a protocol that had been verified for hours. The sentinel
#: keeps ``isolate`` a required field, is never a real isolate name, opens no
#: counterexample (``render-project-md.py`` opens one only on a FAIL whose
#: reason is ``check_failed``), and reads as "all isolates" in the journal.
ALL_ISOLATES = "*"


def _has_no_isolate_verdicts(status: str | None, reason: str | None) -> bool:
    """Whether the run's word describes the whole run rather than one isolate.

    ``compute_verify_outcome`` reaches INCOMPLETE, ERROR and the
    ``diagnostic_error`` FAIL before it reads a single ``isolate_summary``
    entry, so there is nothing to spread across isolates. ``check_failed`` is
    the other FAIL -- the one that did read them -- and it is derived per
    isolate instead.

    ERROR is no longer only defensive (Engine Landing 22, controller Ruling 9).
    ``compute_verify_outcome`` derives exactly one ERROR, ``unknown_action``:
    an action-scoped run whose output carries Ivy's own "X is not an exported
    action of any isolate". So the journal writes that run's one word as the
    tool reports it. ``model_unavailable`` is built by the tool and never
    derived from a result. The ``unknown_action`` row is always written under
    the requested isolate, never :data:`ALL_ISOLATES`, because
    ``compute_verify_outcome`` refuses an action without an isolate. So no
    ``*`` event ever carries ERROR. The PROJECT.md renderer's ``verify_result``
    enum lists no ERROR, and ``render-project-md.py`` reads such a row as
    NOT_RUN with a warning.

    Args:
        status: The outcome's status.
        reason: The outcome's reason, from the closed taxonomy.

    Returns:
        True when the requested isolate should carry the run's own word.
    """
    return status in (INCOMPLETE, ERROR) or reason == "diagnostic_error"


def _payload(
    status: str,
    isolate: str,
    reason: str | None,
    action: str | None = None,
    seed: int | None = None,
) -> dict:
    """One ``verify_result`` payload.

    ``reason`` is omitted when there is none, ``action`` when the run was not
    action-scoped, and ``seed`` when it is None or 0 -- Ivy's default seed is
    0, so ``seed=0`` and no seed are the same run (map #9's 33 ruling 1).
    """
    payload: dict[str, Any] = {"status": status, "isolate": isolate}
    if reason:
        payload["reason"] = reason
    if action:
        payload["action"] = action
    if seed:
        payload["seed"] = seed
    return payload


def verify_result_events(
    result: dict,
    requested_isolate: str | None,
    *,
    action: str | None = None,
    seed: int | None = None,
) -> list[dict]:
    """Derive ``verify_result`` payloads from an ``ivy_verify`` result dict.

    Args:
        result: The dict ``ivy_verify`` returns before formatting
            (``ivy_lsp/core/verification.py::run_ivy_check`` shape).
        requested_isolate: The run's ``isolate=`` argument, if any.
        action: Keyword-only. The run's bare ``action=`` name, or None for a
            whole-isolate run. Every event of an action-scoped run carries
            it. Each event's status is still computed against the isolate.
            The action moves a status in one case only: a run Ivy refused
            the action of is ERROR ``unknown_action`` (see
            ``compute_verify_outcome``).
        seed: Keyword-only. The run's solver seed. Carried on every event
            when non-zero, whether or not the run was action-scoped (33
            ruling 3 gates it on non-zero alone).

    Returns:
        One payload per isolate whose checks were evaluated, in
        ``isolate_summary`` order; a single event carrying the whole run's
        status when the run reached no per-isolate verdict -- under
        ``requested_isolate`` when one was named, under :data:`ALL_ISOLATES`
        when the run was un-narrowed; a trailing ``VACUOUS`` when the
        requested isolate was never evaluated (``empty_scope``) or held
        nothing to prove (``no_obligations``, 317's R7); an empty list when
        the run completed but evaluated nothing. A run that reached no verdict never
        has its partial summary mined: a PASS derived from partial output
        would close an open counterexample falsely. An isolate whose checks
        never ran (``passed`` and ``failed`` both zero) yields no event for
        the same reason -- see ``unevaluated_isolates``.

    Raises:
        ContractViolation: When ``action`` is given without a
            ``requested_isolate`` -- an action-scoped verdict reads "action X
            of isolate I" (see ``compute_verify_outcome``). Through
            :func:`journal_verify_result` it becomes a warning instead.
    """
    outcome = _verify_outcome(result, requested_isolate, requested_action=action)
    status, reason = outcome.get("status"), outcome.get("reason")
    if _has_no_isolate_verdicts(status, reason):
        return [
            _payload(status, requested_isolate or ALL_ISOLATES, reason, action, seed)
        ]
    events: list[dict] = []
    for entry in _isolate_summary(result):
        name = entry.get("name")
        if not name:
            continue
        if not _evaluated(entry):
            continue
        if entry.get("failed", 0) > 0:
            events.append(_payload(FAIL, name, "check_failed", action, seed))
        else:
            events.append(_payload(PASS, name, None, action, seed))
    # The requested isolate was never reached, or Ivy entered it and found
    # nothing to prove (317's R7). Recording either is the point: staying
    # silent about it is how a run over the wrong scope reads as "no news". A
    # fan-out's sub-run is the exception, and `_journal` keeps it out.
    if (
        status == VACUOUS
        and reason in ("empty_scope", "no_obligations")
        and requested_isolate
    ):
        events.append(_payload(VACUOUS, requested_isolate, reason, action, seed))
    return events


def unevaluated_isolates(
    result: dict, requested_isolate: str | None = None
) -> list[str]:
    """Name the isolates a completed run listed but never evaluated.

    ``parse_check_results`` creates a summary entry on the isolate's header
    line, so an isolate whose checks never ran is reported as ``passed`` 0 /
    ``failed`` 0 and is indistinguishable from a clean pass by status alone.

    Args:
        result: The dict ``ivy_verify`` returns before formatting.
        requested_isolate: The run's ``isolate=`` argument, if any. Excluded
            from the result, because ``verify_result_events`` journals it as
            VACUOUS -- naming it here too would warn that an event was not
            written while writing it.

    Returns:
        The named entries with no evaluated check, in ``isolate_summary``
        order; empty when the run reached no per-isolate verdict, whose
        summary is not trusted at all.
    """
    outcome = _verify_outcome(result, requested_isolate)
    if _has_no_isolate_verdicts(outcome.get("status"), outcome.get("reason")):
        return []
    return [
        entry["name"]
        for entry in _isolate_summary(result)
        if entry.get("name")
        and not _evaluated(entry)
        and entry["name"] != requested_isolate
    ]


def journal_verify_result(
    ctx: Any,
    relative_path: str,
    requested_isolate: str | None,
    result: dict,
    protocol: str | None = None,
    *,
    action: str | None = None,
    seed: int | None = None,
    fan_out_sub_run: bool = False,
) -> list[str]:
    """Append the run's ``verify_result`` events when a workflow is active.

    Args:
        ctx: The MCP ToolContext (``root``, ``active_workspace``,
            ``workspace_context``).
        relative_path: The verified file, workspace-relative.
        requested_isolate: The run's ``isolate=`` argument, if any.
        result: The dict ``ivy_verify`` is about to return.
        protocol: The home to file the rows in -- the protocol of the
            workflow this run belongs to, or ``plugin``. Never derived from
            ``relative_path`` (journal map ticket 06, ruling 6): a workflow
            in minip that verifies a bgp file files the result in minip,
            beside the G4 ``gate_dispatched`` the hook writes there. Without
            it nothing is journalled and the warning says so.
        action: Keyword-only, after ``protocol`` so every positional call
            keeps its meaning. The run's bare ``action=`` name; every event
            it writes carries it. See :func:`verify_result_events`.
        seed: Keyword-only. The run's solver seed; carried when non-zero.
        fan_out_sub_run: Keyword-only. The run is one sub-run of a fan-out,
            isolate or per-action. Such a sub-run on a unit Ivy found nothing
            to prove in writes no row, and the warnings name its isolate or
            action (317's R7); a single run on such an isolate writes its
            VACUOUS ``no_obligations`` row as usual.

    Returns:
        Warnings explaining why nothing (or less) was journalled; empty when
        every event was written. Never raises: a journaling failure must not
        turn a completed verification into a tool error.
    """
    warnings: list[str] = []
    try:
        _journal(
            ctx,
            relative_path,
            requested_isolate,
            result,
            warnings,
            protocol,
            action=action,
            seed=seed,
            fan_out_sub_run=fan_out_sub_run,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "%s%s: %s", _NOT_JOURNALLED, type(exc).__name__, exc, exc_info=True
        )
        warnings.append(f"{_NOT_JOURNALLED}{type(exc).__name__}: {exc}")
    return warnings


def _journal(
    ctx: Any,
    relative_path: str,
    requested_isolate: str | None,
    result: dict,
    warnings: list[str],
    protocol: str | None = None,
    *,
    action: str | None = None,
    seed: int | None = None,
    fan_out_sub_run: bool = False,
) -> None:
    if fan_out_sub_run:
        outcome = _verify_outcome(result, requested_isolate, requested_action=action)
        if outcome.get("status") == VACUOUS and outcome.get("reason") == (
            "no_obligations"
        ):
            unit = (
                f"action {action} of isolate {requested_isolate}"
                if action
                else f"isolate {requested_isolate!r}"
            )
            warnings.append(f"{_NOT_JOURNALLED}{unit} holds nothing to prove")
            return
    events = verify_result_events(result, requested_isolate, action=action, seed=seed)
    unevaluated = unevaluated_isolates(result, requested_isolate)
    if unevaluated:
        warnings.append(
            f"{_NOT_JOURNALLED}no evaluated checks for isolates "
            + ", ".join(unevaluated)
        )
    if not events:
        # Only a completed run gets here: a run-level word is always
        # journalled, under the requested isolate or ALL_ISOLATES.
        if not _isolate_summary(result):
            warnings.append(f"{_NOT_JOURNALLED}isolate_summary is empty")
        return

    # The destination is the caller's workflow, named by `protocol` -- never
    # the verified file's own protocol (journal map ticket 06, ruling 6). Until
    # 2026-09-22 this resolved from the path, so a minip workflow verifying a
    # bgp file wrote its verify_result into bgp while the paired G4
    # gate_dispatched, written by a hook that knows only the session, landed
    # in minip: one gate's pair split across two journals. A call that names
    # no home is not journalled, and says so.
    if not protocol:
        warnings.append(
            f"{_NOT_JOURNALLED}no protocol named -- pass protocol=<the "
            "workflow's protocol> to file the verify_result in its home"
        )
        return
    problem = identifier_problem("protocol", protocol)
    if problem is not None:
        warnings.append(f"{_NOT_JOURNALLED}{problem}")
        return
    protocol_dir = _resolve_protocol_dir(ctx, protocol, for_write=True)
    if protocol_dir is None:
        warnings.append(
            f"{_NOT_JOURNALLED}protocol '{protocol}' names no directory "
            "under protocol-testing/"
        )
        return

    # _state_dir, not _ensure_state_dir: an ad-hoc verify outside a workflow
    # must not leave a .panther-ivy/ behind. The directory exists whenever an
    # active-workflow file does.
    state_path = _state_dir(protocol_dir)
    active = _read_active_state(state_path)
    if active is None:
        name = protocol or os.path.basename(protocol_dir)
        warnings.append(f"{_NOT_JOURNALLED}no active workflow for protocol {name}")
        return

    ts = datetime.now(timezone.utc).isoformat()
    entries = [
        {
            "ts": ts,
            "type": EVENT_TYPE,
            "workflow": active.get("workflow"),
            "phase": active.get("phase"),
            "payload": payload,
            "event_id": uuid4().hex[:12],
            # Written null; the plugin's PostToolUse hook stamps these rows by
            # the ids handed back on the result below (journal map ticket 02).
            "session_id": None,
        }
        for payload in events
    ]
    _append_journal_entries(state_path, entries, warnings)
    # Tell the caller -- and through it the stamping hook -- exactly which rows
    # were written and where. Absent (not empty) on every path above that
    # wrote nothing, so a reader can tell "nothing to stamp" from "stamped
    # zero of a list".
    result.setdefault("journal_event_ids", []).extend(e["event_id"] for e in entries)
    result["journal_protocol_dir"] = protocol_dir
    logger.info(
        "verify_result: %d event(s) appended for %s", len(entries), protocol_dir
    )
