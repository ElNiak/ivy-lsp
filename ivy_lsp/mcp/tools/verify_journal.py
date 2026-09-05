"""Deterministic ``verify_result`` journal producer for ``ivy_verify``.

Derives one event per isolate from a completed ``ivy_check`` run and, in
Task 3, appends them to the protocol's workflow journal under one lock. The
plugin's journaling contract (§3) fixes the payload to ``status`` and
``isolate``; this module is the event's only code producer.
"""

from __future__ import annotations

EVENT_TYPE = "verify_result"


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
