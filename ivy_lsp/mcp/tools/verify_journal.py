"""Deterministic ``verify_result`` journal producer for ``ivy_verify``.

Derives one event per isolate from a completed ``ivy_check`` run and
appends them to the protocol's workflow journal under one lock. The
plugin's journaling contract (§3) fixes the payload to ``status`` and
``isolate``; this module is the event's only code producer.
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


def verify_result_events(result: dict, requested_isolate: str | None) -> list[dict]:
    """Derive ``verify_result`` payloads from an ``ivy_verify`` result dict.

    Args:
        result: The dict ``ivy_verify`` returns before formatting
            (``ivy_lsp/core/verification.py::run_ivy_check`` shape).
        requested_isolate: The run's ``isolate=`` argument, if any.

    Returns:
        One ``{"status", "isolate"}`` payload per isolate the run checked,
        in ``isolate_summary`` order; a single ``NOT_RUN`` for
        ``requested_isolate`` when the run timed out; an empty list when
        nothing was verified. A timed-out run's partial summary is never
        used: a PASS derived from partial output would close an open
        counterexample falsely.
    """
    if result.get("timed_out"):
        if requested_isolate:
            return [{"status": "NOT_RUN", "isolate": requested_isolate}]
        return []
    summary = (result.get("check_results") or {}).get("isolate_summary") or []
    events: list[dict] = []
    for entry in summary:
        name = entry.get("name")
        if not name:
            continue
        status = "FAIL" if entry.get("failed", 0) > 0 else "PASS"
        events.append({"status": status, "isolate": name})
    return events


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
    if not events:
        if result.get("timed_out"):
            warnings.append(
                f"{_NOT_JOURNALLED}nothing verified "
                "(timed out, no isolate requested)"
            )
        else:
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
