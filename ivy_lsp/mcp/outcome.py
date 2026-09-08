"""The Ivy outcome contract: one result vocabulary for every ivy-tools surface.

Three orthogonal facts were previously forced through one word, which is why
a timed-out run rendered as ``FAIL``:

* ``status``   -- did the run reach a conclusion?
* ``reason``   -- why, or why not?
* ``evidence`` -- what did it actually evaluate?

Separated, the old ``timed_out``-vs-``aborted`` asymmetry in the verify
formatter stops being a special case and becomes a derivation. That comment
explained the asymmetry as: an aborted run "can carry a counterexample or
diagnostics, which is evidence that checking happened." Exactly so --

* timeout, nothing evaluated -> INCOMPLETE / timeout / evaluated 0
* aborted **with** a counterexample -> FAIL / aborted / refuted >= 1

so the distinction is preserved by construction rather than by two
divergent predicates that can drift apart. They already did drift: the
markdown formatter learned ``NOT_RUN`` while the plugin's structuredContent
parser -- the path Claude Code actually reads -- did not.

Stdlib only, by design: this file is byte-vendored into panther-ivy-plugin,
whose hooks must work on a machine where ivy_lsp is not importable. The
vendored copy differs only in filename. ``OUTCOME_CONTRACT_SHA256`` plus the
parity test in each repo is what stops the two from drifting the way
``journal_locking.py`` and ``locking.py`` can.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

CONTRACT_VERSION = "1.0.0"

# sha256 of this file with this constant's own statement elided.
# Regenerate with scripts/update_outcome_hash.py after any edit.
# The parenthesised form is black's: the single-line assignment is 92 columns,
# over the 88 limit, so black wraps it and will never unwrap it again.
OUTCOME_CONTRACT_SHA256 = (
    "8c113e86d5adc640e179fb266b5df789096c23b34eec0fc53ce74faa3e6bcee2"
)

PASS = "PASS"
FAIL = "FAIL"
VACUOUS = "VACUOUS"
INCOMPLETE = "INCOMPLETE"
ERROR = "ERROR"

STATUSES = frozenset({PASS, FAIL, VACUOUS, INCOMPLETE, ERROR})

#: Closed taxonomy. A reason is legal only for the status it is listed under,
#: so "timeout" can never be attached to ERROR (which means "never started").
REASONS_BY_STATUS: dict[str, frozenset[str]] = {
    PASS: frozenset(),
    FAIL: frozenset(
        {"counterexample", "check_failed", "diagnostic_error", "gate_failed"}
    ),
    VACUOUS: frozenset(
        {"empty_scope", "no_obligations", "trivial_obligations", "no_evidence"}
    ),
    INCOMPLETE: frozenset(
        {
            "timeout",
            "cancelled",
            "queue_timeout",
            "aborted",
            "memory_exhausted",
            "still_computing",
            "index_stale",
        }
    ),
    ERROR: frozenset(
        {
            "model_not_ready",
            "file_not_found",
            "compile_error",
            "environment_missing",
            "permission_denied",
            "schema_downgrade",
            "lock_contended",
            "internal_error",
        }
    ),
}

#: Derived, never carried on the wire: one status, one action, single-sourced.
_NEXT_ACTION = {
    PASS: "proceed",
    FAIL: "fix_model",
    VACUOUS: "fix_scope",
    INCOMPLETE: "retry_with_budget",
    ERROR: "fix_environment",
}

#: Reasons where the run started and was then interrupted, so partial output may
#: exist and re-polling can help. ``partial`` is a property of the reason, not
#: the status: ``safe_tool`` acquires its concurrency semaphore before it ever
#: calls the handler, so a queue_timeout produced nothing, while a run timeout
#: was killed mid-flight. Both producers -- default_outcome and
#: tools._error_result -- derive it from here; they disagreed about ``cancelled``
#: when each decided for itself.
_PARTIAL_REASONS = frozenset(
    {"timeout", "cancelled", "aborted", "memory_exhausted", "still_computing"}
)


class ContractViolation(ValueError):
    """An outcome that cannot be true. Raised at construction, not read."""


def next_action(status: str) -> str:
    """The one action this status implies.

    Args:
        status: A member of :data:`STATUSES`.

    Returns:
        A stable action token consumers branch on.

    Raises:
        ContractViolation: If the status is not a contract member.
    """
    try:
        return _NEXT_ACTION[status]
    except KeyError:
        raise ContractViolation(f"unknown status {status!r}") from None


def is_partial(reason: str | None) -> bool:
    """Whether work began and was interrupted, so some output may already exist.

    Args:
        reason: A member of a ``REASONS_BY_STATUS`` set, or None for PASS.

    Returns:
        True when the run started and was interrupted; False when it never
        started, and False for a run that reached a verdict of its own.
    """
    return reason in _PARTIAL_REASONS


def evidence(
    kind: str = "none",
    evaluated: int = 0,
    discharged: int = 0,
    refuted: int = 0,
    skipped: int = 0,
    subjects: list[str] | None = None,
    unevaluated: list[str] | None = None,
    witness: dict | None = None,
) -> dict:
    """Build the evidence block.

    Args:
        kind: One of "checks", "requirements", "files", "artifacts", "none".
        evaluated: How many obligations actually ran. Zero forbids PASS.
        discharged: How many were proved.
        refuted: How many were disproved.
        skipped: How many were listed but deliberately not attempted.
        subjects: Names actually evaluated.
        unevaluated: Names listed but never evaluated. This is the field
            that makes "56 passed, 0 failed" self-refuting when the isolate
            the caller asked about is in here.
        witness: Per-family detail; see the spec's section 6.

    Returns:
        The evidence dict.
    """
    return {
        "kind": kind,
        "evaluated": evaluated,
        "discharged": discharged,
        "refuted": refuted,
        "skipped": skipped,
        "subjects": list(subjects or []),
        "unevaluated": list(unevaluated or []),
        "witness": dict(witness or {}),
    }


def make(
    tool: str,
    status: str,
    reason: str | None = None,
    detail: str = "",
    evidence_: dict | None = None,
    **extra: Any,
) -> dict:
    """Build an outcome envelope.

    Args:
        tool: Bare tool name, e.g. "ivy_verify".
        status: A member of :data:`STATUSES`.
        reason: A member of ``REASONS_BY_STATUS[status]``; None for PASS.
        detail: Free text. The enum never grows to explain one incident.
        evidence_: From :func:`evidence`; defaults to an empty block.
        **extra: Optional fields -- ``mode``, ``subject``, ``partial``,
            ``freshness``, ``cost``, ``confidence``.

    Returns:
        The outcome dict. Not validated here; call :func:`validate`.
    """
    out = {
        "contract_version": CONTRACT_VERSION,
        "tool": tool,
        "status": status,
        "reason": reason,
        "detail": detail,
        "evidence": evidence_ if evidence_ is not None else evidence(),
        "partial": False,
    }
    out.update(extra)
    return out


def validate(outcome: dict) -> None:
    """Raise if the outcome asserts something that cannot be true.

    Args:
        outcome: An envelope from :func:`make`.

    Raises:
        ContractViolation: On an unknown status, a reason that does not
            belong to its status, a PASS carrying a reason, a non-PASS
            missing one, or a PASS with nothing evaluated.
    """
    status = outcome.get("status")
    if status not in STATUSES:
        raise ContractViolation(f"unknown status {status!r}")

    reason = outcome.get("reason")
    if status == PASS:
        if reason is not None:
            raise ContractViolation(f"PASS must not carry a reason, got {reason!r}")
    else:
        if reason is None:
            raise ContractViolation(f"{status} requires a reason")
        if reason not in REASONS_BY_STATUS[status]:
            raise ContractViolation(f"{reason!r} is not a valid reason for {status}")

    ev = outcome.get("evidence") or {}
    if status == PASS and ev.get("evaluated", 0) <= 0:
        raise ContractViolation(
            "PASS with evidence.evaluated=0 -- a PASS must name something it "
            "evaluated. This is the vacuous-PASS guard."
        )


#: Matches the whole recorded-hash statement, wrapped or not. Eliding the
#: statement rather than one line is what makes a fixed point exist at all:
#: black wraps the 92-column assignment across three lines, so blanking only
#: the line that starts with the name would leave the digest inside its own
#: input and no value could ever hash to itself.
_HASH_STATEMENT = re.compile(
    r'^OUTCOME_CONTRACT_SHA256\s*=\s*\(?\s*"[0-9a-f]*"\s*\)?', re.MULTILINE
)


def self_hash() -> str:
    """sha256 of this file with the recorded-hash statement elided.

    Returns:
        The hex digest, comparable against :data:`OUTCOME_CONTRACT_SHA256`.
    """
    return _hash_source(Path(__file__).read_text(encoding="utf-8"))


def _hash_source(source: str) -> str:
    elided = _HASH_STATEMENT.sub("OUTCOME_CONTRACT_SHA256", source, count=1)
    return hashlib.sha256(elided.encode("utf-8")).hexdigest()


def default_outcome(tool: str, result: dict) -> dict:
    """Derive an outcome from a bare result dict, with no tool-specific knowledge.

    This is the floor every tool gets from ``safe_tool``. Per-tool handlers
    replace it with a richer one. The important asymmetry: a falsy ``success``
    is ERROR, not FAIL. FAIL is a claim about the model, and a tool that
    merely broke has not refuted anything.

    Args:
        tool: Bare tool name.
        result: The raw result dict, before formatting.

    Returns:
        A validated outcome envelope.
    """
    if result.get("timed_out"):
        out = make(
            tool,
            INCOMPLETE,
            reason="timeout",
            detail=str(result.get("error_summary") or "run timed out"),
        )
    elif result.get("cancelled"):
        out = make(tool, INCOMPLETE, reason="cancelled", detail="cancelled by user")
    elif result.get("success"):
        # An opaque success still asserts one thing: the call did its job.
        out = make(tool, PASS, evidence_=evidence("none", evaluated=1, discharged=1))
    else:
        detail = str(
            result.get("message")
            or result.get("error")
            or result.get("error_summary")
            or "unknown error"
        )
        out = make(tool, ERROR, reason="internal_error", detail=detail)
    # Derived once, after the branch, so no branch can forget it. Setting it
    # per-branch is what let the cancelled branch ship partial=False while
    # _error_result called the same reason partial.
    out["partial"] = is_partial(out["reason"])
    validate(out)
    return out
