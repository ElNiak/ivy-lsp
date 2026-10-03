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
    "62710291ff616333e2cc662f92b98bd2cbd24a0fbb1a95d2021eda88775857f8"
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
            # Distinct from index_stale on purpose: "unknown" means
            # _index_freshness read no status at all (no protocol, no directory,
            # or a read that failed), not a measured staleness. Calling that
            # stale would assert the very thing we do not know.
            "index_unknown",
            # No IncludeResolver in this process (its startup init failed, or the
            # sidecar's LSP indexer is not ready yet): the include check was
            # skipped, not passed (Engine Landing 24).
            "resolver_unavailable",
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
            # This process imported an Ivy outside the canonical root, and
            # ivy_install.refuse_on_mismatch is on (Engine Landing 19).
            "ivy_install_mismatch",
            # A protocol filter matched zero discovered files; checking zero
            # files would pass every check vacuously (Engine Landing 20).
            "no_files_matched",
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
        kind: One of "checks", "requirements", "files", "artifacts",
            "diagnostics", "none". "diagnostics" is what a run that never
            reached its checks evaluated: the load itself, one obligation per
            error the loader raised.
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
    replace it with a richer one. Two asymmetries matter. An *explicitly*
    falsy ``success`` is ERROR, not FAIL: FAIL is a claim about the model, and
    a tool that merely broke has not refuted anything. And the absence of a
    field asserts nothing while a populated one asserts failure -- which is
    why ``success`` and ``error`` are read for presence, not truthiness alone.
    See the branch comments below.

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
    elif not result.get("success", True):
        detail = str(
            result.get("message")
            or result.get("error")
            or result.get("error_summary")
            or "unknown error"
        )
        out = make(tool, ERROR, reason="internal_error", detail=detail)
    elif result.get("error"):
        # The other half of the same asymmetry, and the more dangerous half.
        # The absence of a field asserts nothing -- that is the branch below.
        # A *populated* field asserts something, and three producers assert
        # failure this way with no ``success`` key at all: propagation's
        # "type 'X' not found" on both the variants and impact paths, and
        # iut_testing's error/timeout verdicts. Reading only ``success``
        # called all three PASS, which is a false PASS on a genuine failure.
        # Emptiness, not presence, is the test: iut_testing sets
        # ``error: None`` on a *passing* run, so a presence-only check would
        # fail every green protocol test.
        out = make(tool, ERROR, reason="internal_error", detail=str(result["error"]))
    else:
        # Absence means the handler returned normally: ``safe_tool``'s success
        # branch is reached only then, because every exception routes to
        # _error_result instead. Defaulting to False instead read a missing
        # field as a negative assertion, so ivy_index -- which returns
        # {protocol, status, changed_files, total_files} and no success key at
        # all -- reported ERROR/"unknown error" for a call that worked.
        # An opaque success still asserts one thing: the call did its job.
        out = make(tool, PASS, evidence_=evidence("none", evaluated=1, discharged=1))
    # Derived once, after the branch, so no branch can forget it. Setting it
    # per-branch is what let the cancelled branch ship partial=False while
    # _error_result called the same reason partial.
    out["partial"] = is_partial(out["reason"])
    validate(out)
    return out


def isolate_summary(result: dict) -> list[dict]:
    """The run's per-isolate summary, or an empty list.

    Args:
        result: The dict ``run_ivy_check`` returns before formatting.

    Returns:
        The ``isolate_summary`` entries, in parse order.
    """
    return (result.get("check_results") or {}).get("isolate_summary") or []


def check_evaluated(entry: dict) -> bool:
    """Whether any of this isolate's checks actually ran.

    ``parse_check_results`` creates a summary entry on the isolate's header
    line, before it has seen a single check, so an isolate whose checks never
    ran reports passed 0 / failed 0 and is indistinguishable from a clean pass
    by status alone.

    Args:
        entry: One ``isolate_summary`` entry.

    Returns:
        True when at least one of the isolate's checks was evaluated.
    """
    return entry.get("passed", 0) > 0 or entry.get("failed", 0) > 0


def error_diagnostics(result: dict) -> list[dict]:
    """The run's error-severity diagnostics, in parse order.

    ``parse_ivy_output`` deduplicates on (file, line, message), so each entry
    is a distinct complaint rather than a repeated line.

    Args:
        result: The dict ``run_ivy_check`` returns before formatting.

    Returns:
        Every diagnostic whose severity is ``error``.
    """
    return [
        d for d in (result.get("diagnostics") or []) if d.get("severity") == "error"
    ]


def load_failed(result: dict) -> bool:
    """Whether the run refuted the model before evaluating a single check.

    This is the discriminator against :func:`run_aborted`: did the run say
    anything about the model? A module-not-found run reports ``success:
    False``, an *empty* ``isolate_summary`` and an error diagnostic, so
    ``run_aborted``'s "no isolate failed" test answers True and calls it
    aborted -- INCOMPLETE, whose action is retry_with_budget. Retrying a
    missing module helps nobody; a bad ``include`` is a defect in the model.

    Deliberately not gated on ``success is False`` the way ``run_aborted`` is:
    ``run_ivy_check`` clears ``success`` whenever an error diagnostic exists,
    so the two can never disagree, and requiring it would silently drop a
    shape that carries diagnostics without the key.

    Args:
        result: The dict ``run_ivy_check`` returns before formatting.

    Returns:
        True when nothing was checked and at least one error says why.
    """
    if any(check_evaluated(e) for e in isolate_summary(result)):
        return False
    return bool(error_diagnostics(result))


def run_aborted(result: dict) -> bool:
    """Whether the run died without timing out instead of finishing its checks.

    A completed run with failing checks also reports ``success: False``; a
    non-zero ``failed`` count is what tells the two apart. A result with no
    ``success`` key (an older or partial shape) counts as completed.

    Only reached once :func:`load_failed` has answered False, so what remains
    is a run that died carrying no explanation at all. That is the case this
    predicate was written for, and INCOMPLETE is right for it: nothing in the
    payload says why, so nothing points at the model.

    Args:
        result: The dict ``run_ivy_check`` returns before formatting.

    Returns:
        True when the run ended without reaching a verdict.
    """
    if result.get("timed_out") or result.get("success") is not False:
        return False
    return not any(e.get("failed", 0) > 0 for e in isolate_summary(result))


def compute_verify_outcome(result: dict, requested_isolate: str | None) -> dict:
    """Derive ivy_verify's outcome, refusing to claim more than was checked.

    Args:
        result: The dict ``run_ivy_check`` returns before formatting.
        requested_isolate: The run's ``isolate=`` argument, if any.

    Returns:
        A validated outcome envelope.
    """
    if result.get("timed_out"):
        return _partial_verify(result, "timeout", requested_isolate)
    if load_failed(result):
        return _diagnostic_failure(result, requested_isolate)
    if run_aborted(result):
        return _partial_verify(result, "aborted", requested_isolate)

    entries = isolate_summary(result)
    subjects = [e["name"] for e in entries if e.get("name") and check_evaluated(e)]
    unevaluated = [
        e["name"] for e in entries if e.get("name") and not check_evaluated(e)
    ]
    evaluated = sum(
        e.get("passed", 0) + e.get("failed", 0) for e in entries if check_evaluated(e)
    )
    refuted = sum(e.get("failed", 0) for e in entries)
    ev = evidence(
        "checks",
        evaluated=evaluated,
        discharged=evaluated - refuted,
        refuted=refuted,
        subjects=subjects,
        unevaluated=unevaluated,
    )

    # `subject` is carried only where `evidence` cannot answer "what did the
    # caller ask about". Past this branch the requested isolate is provably in
    # `subjects`, so repeating it on a PASS or FAIL would put one fact in two
    # places -- the drift this contract exists to prevent.
    if requested_isolate and requested_isolate not in subjects:
        return _validated(
            make(
                "ivy_verify",
                VACUOUS,
                reason="empty_scope",
                detail=(
                    f"isolate {requested_isolate!r} was never evaluated; "
                    f"{evaluated} check(s) ran on other isolates"
                ),
                evidence_=ev,
                subject=requested_isolate,
            )
        )
    if evaluated == 0:
        return _validated(
            make(
                "ivy_verify",
                VACUOUS,
                reason="no_obligations",
                detail="the run completed but evaluated no checks",
                evidence_=ev,
            )
        )
    if refuted > 0:
        return _validated(
            make(
                "ivy_verify",
                FAIL,
                reason="check_failed",
                detail=f"{refuted} of {evaluated} check(s) refuted",
                evidence_=ev,
            )
        )
    return _validated(make("ivy_verify", PASS, evidence_=ev))


def _diagnostic_failure(result: dict, requested_isolate: str | None) -> dict:
    """An outcome for a run the model refuted before a check could run.

    The diagnostics *are* the obligations here. The run did evaluate
    something -- the load -- and the load was refuted, so FAIL's definition
    ("at least one obligation evaluated, at least one refuted") stays
    literally true. Recording ``evaluated: 0`` instead would have been a FAIL
    the contract's own definition denies, and invisible to ``validate()``,
    which constrains only PASS -- so ``evaluated`` would have quietly meant
    two different things and the vacuity rule rests on that one field.
    """
    diags = error_diagnostics(result)
    subjects: list[str] = []
    for diag in diags:
        named = diag.get("file")
        if named and named not in subjects:
            subjects.append(named)
    return _validated(
        make(
            "ivy_verify",
            FAIL,
            reason="diagnostic_error",
            detail=str(result.get("error_summary") or "the model failed to load"),
            evidence_=evidence(
                "diagnostics",
                evaluated=len(diags),
                refuted=len(diags),
                subjects=subjects,
            ),
            subject=requested_isolate,
        )
    )


def _partial_verify(result: dict, reason: str, requested_isolate: str | None) -> dict:
    """An outcome for a run that never reached a verdict.

    The partial summary is deliberately not mined for subjects: a PASS derived
    from partial output would close an open counterexample falsely.
    """
    return _validated(
        make(
            "ivy_verify",
            INCOMPLETE,
            reason=reason,
            detail=str(result.get("error_summary") or f"run {reason}"),
            evidence_=evidence("checks", evaluated=0),
            partial=is_partial(reason),
            subject=requested_isolate,
        )
    )


#: Detection is LEXICAL, deliberately. ``require true`` is caught; ``require x
#: = x`` and ``require p -> p`` are not. Say so in ``detail``; do not imply
#: semantic triviality detection. Making this semantic would need an
#: ``assertion_expr`` field on RfcAnnotation, which bumps INDEX_FORMAT_VERSION
#: and invalidates the index -- reproducing the very stub-over-index failure
#: this contract exists to prevent.
#:
#: The optional trailing semicolon is load-bearing, not cosmetic: every real
#: site in the BGP corpus is written ``require true; # [rfc4271:X]``, so a
#: pattern anchored straight after ``true`` matches the plan's test strings
#: and nothing on disk.
_TRIVIAL_ASSERTION_RE = re.compile(r"^\s*(require|assert|ensure)\s+true\s*;?\s*$")


def is_trivial_assertion(line: str) -> bool:
    """Whether a tagged source line asserts nothing.

    Args:
        line: The annotated line with comments already masked out. Callers
            holding raw source must blank the comment first, since the tag
            that selected the line lives in that comment.

    Returns:
        True for the syntactic forms ``require true``, ``assert true``,
        ``ensure true``, with or without a terminating semicolon. Nothing
        else -- see the note above on the lexical scope limit.
    """
    return bool(_TRIVIAL_ASSERTION_RE.match(line))


def compute_coverage_outcome(result: dict) -> dict:
    """Derive ivy_coverage's outcome, splitting the ambiguous zero four ways.

    A coverage number of zero used to mean three unrelated things at once: a
    wedged server, an index too stale to trust, and an honest absence of
    annotations. The first was repeatedly misdiagnosed as the second and
    chased with reindexes that could not have helped.

    A fourth case was hiding inside the third. VACUOUS is a positive claim
    about model *content* -- the requirements were looked at and none carries
    a non-trivial assertion -- so it may be made only when both preconditions
    are positively known good, and this function used to assert both without
    checking either. ``index_freshness`` arrives as ``"unknown"`` for a
    protocol missing from ``protocol_indexes``, and the detail turned that
    "I do not know" into "the index fresh"; ``stale_minor`` lied the same way.
    Readiness was worse -- never passed in at all, and inferred from the
    *absence* of a ``model_not_ready`` flag, which is the inference
    :func:`default_outcome` above explicitly forbids. An unestablished
    precondition is now INCOMPLETE, whose next_action is ``retry_with_budget``
    rather than the reindex that could not have helped.

    Args:
        result: The dict the coverage handler returns before formatting.
            ``covered`` is expected to be the *honest* count, with
            requirements whose only exact assertions are trivial already
            removed. ``model_state`` is the builder state read at the moment
            the model was obtained; when it is absent no claim about
            readiness is made, since absence asserts nothing.

    Returns:
        A validated outcome envelope.
    """
    if result.get("model_not_ready") or result.get("success") is False:
        return _validated(
            make(
                "ivy_coverage",
                ERROR,
                reason="model_not_ready",
                detail=str(
                    result.get("error")
                    or "the semantic model is not ready; restart the MCP server "
                    "rather than reindexing"
                ),
                evidence_=evidence("requirements"),
            )
        )

    freshness = result.get("index_freshness", "unknown")
    model_state = result.get("model_state")
    # Both preconditions ride the envelope as data, not only as prose: a
    # reader who distrusts the detail can check it against the same payload.
    # A null ``model`` is an honest "not reported", never an implied ready.
    known = {"index": freshness, "model": model_state}

    # The envelope's own defence. ``get_model_or_error`` already refuses a
    # non-ready model upstream, but nothing asserted on the envelope, so a
    # handler reaching this function by another path could still publish a
    # content claim about a model that never loaded. Only a *populated* state
    # can refute; absence still asserts nothing.
    if model_state is not None and model_state != "ready":
        return _validated(
            make(
                "ivy_coverage",
                ERROR,
                reason="model_not_ready",
                detail=f"the semantic model state is {model_state}, not ready; "
                "restart the MCP server rather than reindexing",
                evidence_=evidence("requirements"),
                freshness=known,
            )
        )

    if freshness in {"absent", "stale_major"}:
        return _validated(
            make(
                "ivy_coverage",
                INCOMPLETE,
                reason="index_stale",
                detail=f"index is {freshness}; coverage would understate reality",
                evidence_=evidence("requirements"),
                freshness=known,
            )
        )

    covered = result.get("covered", 0)
    total = result.get("total", 0)
    witness = {
        "granularity": "requirements",
        "covered_raw": result.get("covered_raw", covered),
        "trivial_assertions": result.get("trivial_assertions", []),
        "vacuous_requirements": result.get("vacuous_requirements", []),
    }
    ev = evidence(
        "requirements",
        evaluated=covered,
        discharged=covered,
        skipped=max(total - covered, 0),
        witness=witness,
    )
    if result.get("empty_scope"):
        # Freshness is beside the point here: an empty scope has nothing for
        # a stale index to have missed, so this stays a fact about the scope.
        return _validated(
            make(
                "ivy_coverage",
                VACUOUS,
                reason="empty_scope",
                detail="the requested scope holds no RFC annotations, so this "
                "is a fact about the scope, not about coverage",
                evidence_=ev,
                freshness=known,
            )
        )
    if covered == 0:
        # A zero is the one count that cannot distinguish "looked, found
        # nothing" from "never looked". Only a confirmed-current index earns
        # the former reading.
        if freshness != "fresh":
            return _validated(
                make(
                    "ivy_coverage",
                    INCOMPLETE,
                    reason="index_unknown",
                    detail=f"the index is {freshness}, not confirmed current; "
                    "a zero here cannot be told apart from a model that never "
                    "loaded -- check ivy_status before reindexing",
                    evidence_=ev,
                    freshness=known,
                )
            )
        # Name only the preconditions actually established. Readiness is
        # claimed when the state was reported and says so, never inferred.
        preconditions = "the index is fresh"
        if model_state == "ready":
            preconditions = "the model is ready and the index fresh"
        return _validated(
            make(
                "ivy_coverage",
                VACUOUS,
                reason="no_evidence",
                detail=f"{preconditions}, but no requirement has a "
                "non-trivial assertion",
                evidence_=ev,
                freshness=known,
            )
        )
    qualifiers = ["lexical_triviality_only"]
    if result.get("coarse_matches"):
        qualifiers.append("coarse_tag_match")
    return _validated(
        make(
            "ivy_coverage",
            PASS,
            detail="a requirement counts as covered only when a non-trivial "
            "assertion witnesses it; triviality is detected lexically, so "
            "`require true` is caught and `require x = x` is not",
            evidence_=ev,
            freshness=known,
            confidence={
                "level": "genuine",
                "qualifiers": qualifiers,
                "sources": [],
            },
        )
    )


#: Mirrors ``ivy_lsp.lsp.index_builder``'s labels. Duplicated deliberately:
#: this module is vendored into the plugin, where ``ivy_lsp`` is not importable.
_TIER_AST = "ast"
_TIER_LEXER = "lexer"

#: Worst-first, so a roll-up over several protocols reports the mode a caller
#: needs to know about. One refused process pool is the fact; averaging it
#: away across six healthy protocols is how the fallback stayed invisible.
_EXECUTION_MODE_RANK = {"parallel": 0, "sequential": 1, "sequential_fallback": 2}


def compute_index_outcome(result: dict) -> dict:
    """Derive ivy_index's build outcome, carrying the witnesses that explain it.

    Two of the four incidents this addresses are invisible to any status enum.
    A degraded parse tier and a refused process pool both produce a plausible,
    complete-looking index; only a witness field can say otherwise.

    The parse-tier witness is deliberately not a ratio. ``default_parse_tier``
    records build *policy*, not capability, so a ``fast`` build writes ``lexer``
    for every file even where the parser was importable -- 325 of apt's files,
    zero parse errors, nothing wrong. Degradation is ``lexer`` output the policy
    did not ask for, or ``lexer`` output alongside a Tier-1 parse error.
    Qualifying on the ratio alone would cry wolf on every correct fast build.

    Args:
        result: The ``ivy_index`` *build* payload, ``{"summaries": [...]}``, as
            ``IndexBuilder.build_protocol`` and ``build_all`` produce it. The
            ``status=True`` payloads are a different family -- they report
            staleness, not a build -- and keep :func:`default_outcome`.

    Returns:
        A validated outcome envelope.
    """
    summaries = result.get("summaries") or []

    # build_protocol returns the refusal rather than raising, so it arrives
    # here unchanged. One refused protocol is enough: build_mcp_model needs
    # every protocol's cached graph, so the workspace model is affected too.
    refused = [s for s in summaries if s.get("status") == "refused_tier_downgrade"]
    if refused:
        errors = refused[0].get("errors") or []
        return _validated(
            make(
                "ivy_index",
                ERROR,
                reason="schema_downgrade",
                detail=(
                    str(errors[0])
                    if errors
                    else "refused: this build would downgrade an existing index"
                ),
                evidence_=evidence(
                    "files",
                    witness={
                        "granularity": "files",
                        "refused_protocols": [s.get("protocol") for s in refused],
                    },
                ),
            )
        )

    indexed = sum(int(s.get("files") or 0) for s in summaries)
    # A protocol skipped as fresh reports no files_available of its own; its
    # index already covers every file it names.
    available = sum(
        int(s.get("files_available", s.get("files")) or 0) for s in summaries
    )

    tiers: dict[str, int] = {}
    for summary in summaries:
        for tier, count in (summary.get("parse_tiers") or {}).items():
            tiers[tier] = tiers.get(tier, 0) + int(count or 0)

    parse_errors = sum(int(s.get("parse_errors") or 0) for s in summaries)
    policies = sorted({s.get("default_parse_tier") for s in summaries} - {None})
    default_tier = policies[0] if len(policies) == 1 else None

    staging_flags = [
        s["staging_dir_present"]
        for s in summaries
        if s.get("staging_dir_present") is not None
    ]
    tier1_flags = [
        s["tier1_available"] for s in summaries if s.get("tier1_available") is not None
    ]
    modes = [s.get("execution_mode") for s in summaries if s.get("execution_mode")]

    witness = {
        # Files, not protocols: `evaluated` counts .ivy files the index holds
        # entries for, and files_from_fresh_index says how many of those were
        # carried over rather than read on this run.
        "granularity": "files",
        "parse_tiers": tiers,
        "default_parse_tier": default_tier,
        "tier1_available": all(tier1_flags) if tier1_flags else None,
        "parse_errors": parse_errors,
        "staging_dir_present": all(staging_flags) if staging_flags else None,
        "execution_mode": (
            max(modes, key=lambda m: _EXECUTION_MODE_RANK.get(m, 0)) if modes else None
        ),
        "fallback_reason": next(
            (s.get("fallback_reason") for s in summaries if s.get("fallback_reason")),
            None,
        ),
        "files_from_fresh_index": sum(
            int(s.get("files") or 0)
            for s in summaries
            if s.get("status") == "skipped_fresh"
        ),
        "protocols": [
            {
                "protocol": s.get("protocol"),
                "status": s.get("status"),
                "files": s.get("files"),
            }
            for s in summaries
        ],
    }
    ev = evidence(
        "files",
        evaluated=indexed,
        discharged=indexed,
        skipped=max(available - indexed, 0),
        witness=witness,
    )

    if indexed == 0:
        if available > 0:
            return _validated(
                make(
                    "ivy_index",
                    VACUOUS,
                    reason="empty_scope",
                    detail=f"indexed 0 of {available} available .ivy files",
                    evidence_=ev,
                )
            )
        return _validated(
            make(
                "ivy_index",
                VACUOUS,
                reason="no_evidence",
                detail="no .ivy files found to index",
                evidence_=ev,
            )
        )

    qualifiers = []
    if tiers.get(_TIER_LEXER, 0) and (default_tier == _TIER_AST or parse_errors > 0):
        qualifiers.append("lexer_tier_parse")
    if witness["execution_mode"] == "sequential_fallback":
        qualifiers.append("sandbox_degraded")

    return _validated(
        make(
            "ivy_index",
            PASS,
            detail="lexer-tier output counts as degradation only when the build "
            "policy asked for ast, or when a Tier-1 parse error accompanies it; "
            "a deliberate fast build is not flagged",
            evidence_=ev,
            confidence={
                "level": "potentially_spurious" if qualifiers else "genuine",
                "qualifiers": qualifiers,
                "sources": [],
            },
        )
    )


def _validated(out: dict) -> dict:
    validate(out)
    return out
