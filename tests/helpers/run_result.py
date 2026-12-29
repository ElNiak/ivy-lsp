"""One Ivy run's result, whole, for a test that answers a run itself."""

from __future__ import annotations

from typing import Any


def run_result(**fields: Any) -> dict[str, Any]:
    """Return a clean run's result with *fields* in place of its own.

    A run always returns every key of :class:`ivy_lsp.core.ivy_run.RunResult`,
    and a tool relies on the ones its reply always carries: a stub that left
    one of those out would answer with an internal error.

    Args:
        **fields: The keys the test sets, such as ``success`` or
            ``diagnostics``.

    Returns:
        A new dict with every key a run returns.
    """
    return {
        "success": True,
        "diagnostics": [],
        "diagnostic_count": len(fields.get("diagnostics", ())),
        "error_summary": "",
        "raw_output": "",
        "duration_seconds": 0.1,
        "timed_out": False,
        "exit_message": "OK",
        "cannot_run": False,
        "check_results": None,
        "target": None,
        "staging_failed": None,
        **fields,
    }
