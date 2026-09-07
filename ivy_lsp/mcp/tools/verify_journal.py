"""Deterministic ``verify_result`` journal producer for ``ivy_verify``.

Derives one event per isolate from a completed ``ivy_check`` run and
appends them to the protocol's workflow journal under one lock. The
plugin's journaling contract (§3) fixes the payload to ``status`` and
``isolate``; this module is the event's only code producer. An isolate is
PASS only when at least one of its checks was evaluated; a run that timed
out or aborted yields NOT_RUN for the requested isolate and nothing else.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from ivy_lsp.mcp.tools._helpers import resolve_effective_protocol
from ivy_lsp.mcp.tools.workflow_state import (
    _append_journal_entries,
    _read_active_state,
    _resolve_protocol_dir,
    _state_dir,
)

logger = logging.getLogger(__name__)

EVENT_TYPE = "verify_result"

_NOT_JOURNALLED = "verify_result not journalled: "


def _isolate_summary(result: dict) -> list[dict]:
    return (result.get("check_results") or {}).get("isolate_summary") or []


def _evaluated(entry: dict) -> bool:
    """Whether any of the isolate's checks actually ran."""
    return entry.get("passed", 0) > 0 or entry.get("failed", 0) > 0


def _aborted(result: dict) -> bool:
    """Whether the run died without timing out instead of finishing its checks.

    A completed run with failing checks also reports ``success: False``;
    a ``failed`` count is what tells the two apart. A result without a
    ``success`` key (an older or partial shape) counts as completed.
    """
    if result.get("timed_out") or result.get("success") is not False:
        return False
    return not any(e.get("failed", 0) > 0 for e in _isolate_summary(result))


def verify_result_events(result: dict, requested_isolate: str | None) -> list[dict]:
    """Derive ``verify_result`` payloads from an ``ivy_verify`` result dict.

    Args:
        result: The dict ``ivy_verify`` returns before formatting
            (``ivy_lsp/core/verification.py::run_ivy_check`` shape).
        requested_isolate: The run's ``isolate=`` argument, if any.

    Returns:
        One ``{"status", "isolate"}`` payload per isolate whose checks were
        evaluated, in ``isolate_summary`` order; a single ``NOT_RUN`` for
        ``requested_isolate`` when the run timed out or aborted; an empty
        list when nothing was verified. Neither a timed-out nor an aborted
        run's partial summary is ever used: a PASS derived from partial
        output would close an open counterexample falsely. An isolate whose
        checks never ran (``passed`` and ``failed`` both zero) yields no
        event for the same reason -- see ``unevaluated_isolates``.
    """
    if result.get("timed_out") or _aborted(result):
        if requested_isolate:
            return [{"status": "NOT_RUN", "isolate": requested_isolate}]
        return []
    events: list[dict] = []
    for entry in _isolate_summary(result):
        name = entry.get("name")
        if not name:
            continue
        if not _evaluated(entry):
            continue
        failed = entry.get("failed", 0)
        events.append({"status": "FAIL" if failed > 0 else "PASS", "isolate": name})
    return events


def unevaluated_isolates(result: dict) -> list[str]:
    """Name the isolates a completed run listed but never evaluated.

    ``parse_check_results`` creates a summary entry on the isolate's header
    line, so an isolate whose checks never ran is reported as ``passed`` 0 /
    ``failed`` 0 and is indistinguishable from a clean pass by status alone.

    Args:
        result: The dict ``ivy_verify`` returns before formatting.

    Returns:
        The named entries with no evaluated check, in ``isolate_summary``
        order; empty when the run timed out or aborted, whose summary is not
        trusted at all.
    """
    if result.get("timed_out") or _aborted(result):
        return []
    return [
        entry["name"]
        for entry in _isolate_summary(result)
        if entry.get("name") and not _evaluated(entry)
    ]


def journal_verify_result(
    ctx: Any, relative_path: str, requested_isolate: str | None, result: dict
) -> list[str]:
    """Append the run's ``verify_result`` events when a workflow is active.

    Args:
        ctx: The MCP ToolContext (``root``, ``active_workspace``,
            ``workspace_context``).
        relative_path: The verified file, workspace-relative.
        requested_isolate: The run's ``isolate=`` argument, if any.
        result: The dict ``ivy_verify`` is about to return.

    Returns:
        Warnings explaining why nothing (or less) was journalled; empty when
        every event was written. Never raises: a journaling failure must not
        turn a completed verification into a tool error.
    """
    warnings: list[str] = []
    try:
        _journal(ctx, relative_path, requested_isolate, result, warnings)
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
) -> None:
    events = verify_result_events(result, requested_isolate)
    unevaluated = unevaluated_isolates(result)
    if unevaluated:
        warnings.append(
            f"{_NOT_JOURNALLED}no evaluated checks for isolates "
            + ", ".join(unevaluated)
        )
    if not events:
        if result.get("timed_out"):
            warnings.append(
                f"{_NOT_JOURNALLED}nothing verified "
                "(timed out, no isolate requested)"
            )
        elif _aborted(result):
            warnings.append(
                f"{_NOT_JOURNALLED}nothing verified "
                "(run did not complete, no isolate requested)"
            )
        elif not _isolate_summary(result):
            warnings.append(f"{_NOT_JOURNALLED}isolate_summary is empty")
        return

    # resolve_effective_protocol's third argument is the WorkspaceContext
    # (it reads .protocol_indexes), not ActiveWorkspace -- see traceability.py:85.
    protocol = resolve_effective_protocol(
        None, relative_path, getattr(ctx, "workspace_context", None)
    )
    protocol_dir = _resolve_protocol_dir(ctx, protocol)
    if protocol_dir is None:
        warnings.append(f"{_NOT_JOURNALLED}no protocol resolved for {relative_path}")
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
        }
        for payload in events
    ]
    _append_journal_entries(state_path, entries, warnings)
    logger.info(
        "verify_result: %d event(s) appended for %s", len(entries), protocol_dir
    )
