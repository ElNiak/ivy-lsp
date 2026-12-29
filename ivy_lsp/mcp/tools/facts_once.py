"""Each fact once: how a result is shaped before it is rendered, kept or handed over.

A reply states each fact once, and so does the result it is rendered from: the
delegated hop and the kept whole result state each fact once as the reply does.
The step runs after the outcome is derived from the whole result: ``safe_tool``'s
rendering calls it on every success result, and the two handlers that keep their
result in the protocol's preserved store before returning (coverage, an
``ivy_rfc`` section) call it before that keep.

Every rule is lossless, and :func:`shape` is idempotent: a result shaped twice --
by the server that ran a delegated call and again by its delegator -- is unchanged.

- **A summary another field states leaves**: ``ivy_verify``'s and
  ``ivy_compile``'s ``error_summary`` when the outcome's detail contains it, when
  it is a diagnostic's own text, or when a fan-out's ``runs`` table lists it.
  A summary nothing else states stays.
- **A fan-out run's detail a diagnostic states is emptied**: a run that failed
  to load details its load diagnostic, which the diagnostics list states once,
  naming every run that reported it.
- **Identical diagnostics collapse into one entry**: equal on file,
  line, severity and message, with ``count``, the occurrences, and ``seen_in``,
  the runs or layers that reported it. The outcome's evidence keeps counting
  occurrences; it was derived before.
- **A field the outcome's detail states leaves**: a top-level ``error``, and an
  entry of ``warnings``, equal to that detail. The reply header states it.
- **``ivy_assumptions``' ``errors`` leaves**: every one is an axiom of
  ``axioms``, which carries its severity.

An error envelope -- a falsy ``success`` with a ``message`` or an ``error`` -- is
left as it is: ``format_error`` renders it from those fields.
"""

from __future__ import annotations

from typing import Any

#: The tools whose ``error_summary`` repeats another field.
_SUMMARY_TOOLS = frozenset({"ivy_verify", "ivy_compile"})


def shape(tool: str, result: Any, outcome: dict | None = None) -> Any:
    """Remove from *result* what another of its fields already states.

    Args:
        tool: The tool that produced the result.
        result: The result, changed in place; anything but a dict is returned
            as it is.
        outcome: The outcome the reply will state, when *result* does not carry
            it yet (``safe_tool``'s floor, attached after the body); *result*'s
            own ``outcome`` otherwise.

    Returns:
        *result*.
    """
    if not isinstance(result, dict) or _is_error_envelope(result):
        return result
    detail = _detail(outcome if outcome is not None else result.get("outcome"))
    _drop_repeated_summary(tool, result, detail)
    _drop_run_details_a_diagnostic_states(result)
    _collapse_diagnostics(result)
    _drop_what_the_detail_states(result, detail)
    if tool == "ivy_assumptions" and isinstance(result.get("axioms"), list):
        result.pop("errors", None)
    return result


def _is_error_envelope(result: dict) -> bool:
    """Whether *result* is an error ``format_error`` renders from its own fields."""
    return result.get("success", True) is False and bool(
        result.get("message") or result.get("error")
    )


def _detail(outcome: Any) -> str:
    """The outcome's detail, or the empty string when there is none."""
    detail = outcome.get("detail") if isinstance(outcome, dict) else None
    return detail if isinstance(detail, str) else ""


def _diagnostic_texts(result: dict) -> set[str]:
    """Each diagnostic's message, and the same with its place before it.

    The place is ``file:line``, or ``file`` for a diagnostic with no line.
    """
    texts: set[str] = set()
    for diag in result.get("diagnostics") or []:
        if not isinstance(diag, dict):
            continue
        message = diag.get("message")
        if not message:
            continue
        texts.add(str(message))
        if diag.get("file"):
            line = f":{diag['line']}" if diag.get("line") else ""
            texts.add(f"{diag['file']}{line}: {message}")
    return texts


def _drop_repeated_summary(tool: str, result: dict, detail: str) -> None:
    """Drop ``error_summary`` when another field of *result* states it."""
    summary = result.get("error_summary")
    if tool not in _SUMMARY_TOOLS or not isinstance(summary, str) or not summary:
        return
    if (
        result.get("runs")
        or (detail and summary in detail)
        or summary in _diagnostic_texts(result)
    ):
        del result["error_summary"]


def _drop_run_details_a_diagnostic_states(result: dict) -> None:
    """Empty a fan-out run's detail when it is a diagnostic's own text.

    A run that failed to load details the load diagnostic, which the
    diagnostics list states once, naming the runs that reported it.
    """
    runs = result.get("runs")
    if not isinstance(runs, list):
        return
    texts = _diagnostic_texts(result)
    for run in runs:
        if isinstance(run, dict) and run.get("detail") in texts:
            run["detail"] = ""


def _labels(diag: dict) -> list[str]:
    """The runs or layers a diagnostic was reported in, as far as it says."""
    seen_in = diag.get("seen_in")
    if isinstance(seen_in, list):
        return [str(label) for label in seen_in]
    source = diag.get("source")
    return [str(source)] if source else []


def _collapse_diagnostics(result: dict) -> None:
    """Collapse identical diagnostics into one entry with ``count`` and ``seen_in``."""
    diags = result.get("diagnostics")
    if not isinstance(diags, list) or len(diags) < 2:
        return
    if not all(isinstance(diag, dict) for diag in diags):
        return
    merged: dict[tuple, dict] = {}
    for diag in diags:
        key = (
            diag.get("file"),
            diag.get("line"),
            diag.get("severity"),
            diag.get("message"),
        )
        held = merged.get(key)
        if held is None:
            merged[key] = dict(diag)
            continue
        if "count" not in held:
            held["seen_in"] = _labels(held)
            held.pop("source", None)
            held["count"] = 1
        held.setdefault("seen_in", [])
        held["count"] += int(diag.get("count", 1))
        for label in _labels(diag):
            if label not in held["seen_in"]:
                held["seen_in"].append(label)
    if len(merged) < len(diags):
        result["diagnostics"] = list(merged.values())


def _drop_what_the_detail_states(result: dict, detail: str) -> None:
    """Drop a top-level ``error`` and each ``warnings`` entry equal to *detail*."""
    if not detail:
        return
    if result.get("error") == detail:
        del result["error"]
    warnings = result.get("warnings")
    if isinstance(warnings, list) and detail in warnings:
        kept = [warning for warning in warnings if warning != detail]
        if kept:
            result["warnings"] = kept
        else:
            del result["warnings"]
