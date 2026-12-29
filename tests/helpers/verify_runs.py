"""What an Ivy run answers ``ivy_verify``: the results of checks and of probes.

Each result is the dict ``IvyRunner.check`` or ``IvyRunner.probe`` returns, and each
stub stands in for ``IvyRunner.check``.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

IMPORTABLE_PATCH = "ivy_lsp.core.ivy_run.ServerInterpreter.importable"
PROBE_PATCH = "ivy_lsp.core.ivy_run.IvyRunner.probe"
CHECK_PATCH = "ivy_lsp.core.ivy_run.IvyRunner.check"


def check_run(isolate="c", passed=1, failed=0):
    """A completed check's result for one isolate.

    Args:
        isolate: The isolate's name.
        passed: How many checks passed.
        failed: How many failed.

    Returns:
        The result.
    """
    summary = [{"name": isolate, "passed": passed, "failed": failed, "by_type": {}}]
    return {
        "success": failed == 0,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": "" if not failed else f"{failed} checks failed",
        "check_results": {
            "total": passed + failed,
            "passed": passed,
            "failed": failed,
            "isolate_summary": summary,
            "failed_checks": [],
        },
        "raw_output": f"Isolate {isolate}:\n",
        "duration_seconds": 0.01,
        "timed_out": False,
        "cannot_run": False,
    }


def timeout_run(isolate="c"):
    """A check's result for a run that never finished.

    Args:
        isolate: The isolate the run was for.

    Returns:
        The result.
    """
    return {
        "success": False,
        "timed_out": True,
        "cannot_run": False,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": f"Timed out. isolate {isolate}",
        "check_results": {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "isolate_summary": [],
            "failed_checks": [],
        },
        "raw_output": "",
        "duration_seconds": 0.02,
    }


def refusal_run(action):
    """Ivy's end-of-run refusal of an action no isolate exports (ivy_check:949).

    Args:
        action: The action's name.

    Returns:
        The check's result.
    """
    line = f"error: {action} is not an exported action of any isolate"
    return {
        "success": False,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": line,
        "check_results": {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "isolate_summary": [],
            "failed_checks": [],
        },
        "raw_output": line,
        "duration_seconds": 0.01,
        "timed_out": False,
        "cannot_run": False,
    }


def checks_by_action(results, clock=None, spend=0.0):
    """An ``IvyRunner.check`` stub dispatching on the ``action`` kwarg.

    Args:
        results: Each action's result, by its name.
        clock: The clock each run moves; None moves none.
        spend: The seconds a run moves it by.

    Returns:
        The stub.
    """

    async def _run(**kwargs):
        if clock is not None:
            clock.t += spend
        return results[kwargs["action"]]

    return AsyncMock(side_effect=_run)


def checks_by_isolate(results_by_isolate, clock=None, spend=0.0):
    """An ``IvyRunner.check`` stub dispatching on the ``isolate`` kwarg.

    Args:
        results_by_isolate: Each isolate's result, by its name.
        clock: The clock each run moves; None moves none.
        spend: The seconds a run moves it by.

    Returns:
        The stub.
    """

    async def _run(**kwargs):
        if clock is not None:
            clock.t += spend
        return results_by_isolate[kwargs.get("isolate")]

    return AsyncMock(side_effect=_run)


def ok_probe(isolates):
    """An ``ok`` result of ``IvyRunner.probe``.

    Args:
        isolates: What the probe lists: each isolate's entry, by its name.

    Returns:
        The result.
    """
    return {
        "status": "ok",
        "isolates": isolates,
        "message": None,
        "diagnostics": [],
        "duration_seconds": 0.1,
        "raw_output_tail": "",
    }


def probe_status(status, message, diagnostics=()):
    """A non-``ok`` result of ``IvyRunner.probe``.

    Args:
        status: Its status.
        message: Its message.
        diagnostics: Its diagnostics.

    Returns:
        The result.
    """
    return {
        "status": status,
        "isolates": {},
        "message": message,
        "diagnostics": list(diagnostics),
        "duration_seconds": 0.1,
        "raw_output_tail": "",
    }


def probe_listing(isolates):
    """An ``ok`` public-action probe listing *isolates* and ``this``.

    Each listed isolate is one ``ivy_check`` would check, with one public
    action; ``this`` is listed as Ivy lists it under ``#lang ivy1.7``.

    Args:
        isolates: The isolates' names.

    Returns:
        The probe's result.
    """
    entries = {
        name: {
            "actions": [f"{name}.go"],
            "skipped": None,
            "skip_detail": None,
            "error": None,
            "crashed": None,
        }
        for name in [*isolates, "this"]
    }
    return {
        "status": "ok",
        "isolates": entries,
        "message": None,
        "diagnostics": [],
        "duration_seconds": 0.01,
        "raw_output_tail": "",
    }


def checkable_isolate(*actions):
    """A probe's entry for an isolate that ``ivy_check`` would check.

    Args:
        *actions: Its public actions.

    Returns:
        The entry.
    """
    return {
        "actions": sorted(actions),
        "skipped": None,
        "skip_detail": None,
        "error": None,
        "crashed": None,
    }


def skipped_isolate(code, detail):
    """A probe's entry for an isolate that ``ivy_check`` never checks.

    Args:
        code: Why it is skipped, as a code.
        detail: The same, as a sentence.

    Returns:
        The entry.
    """
    return {**checkable_isolate(), "skipped": code, "skip_detail": detail}


def failed_isolate(message):
    """A probe's entry for an isolate the probe could not read.

    Args:
        message: The error.

    Returns:
        The entry.
    """
    return {**checkable_isolate(), "error": message}


def crashed_isolate(exception):
    """A probe entry for an isolate Ivy died on while it was built.

    Args:
        exception: The line that would end the traceback.

    Returns:
        The entry.
    """
    return {**checkable_isolate(), "crashed": exception}
