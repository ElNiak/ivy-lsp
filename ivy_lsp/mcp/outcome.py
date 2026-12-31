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
from collections.abc import Sequence
from pathlib import Path
from typing import Any

CONTRACT_VERSION = "1.0.0"

# sha256 of this file with this constant's own statement elided.
# Regenerate with scripts/update_outcome_hash.py after any edit.
# The parenthesised form is black's: the single-line assignment is 92 columns,
# over the 88 limit, so black wraps it and will never unwrap it again.
OUTCOME_CONTRACT_SHA256 = (
    "641e6a5f60d1944427a221e10ea25628c476454c5041795c8145c5eae428615c"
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
            # The call names a parameter or a value the tool does not take, or
            # leaves out one it needs. Nothing ran; ``detail`` names the argument
            # and what it accepts, and the caller is the one who can put it right.
            "invalid_argument",
            # A path the call names does not exist.
            "file_not_found",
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
            # A path placed and named as a test holds no test scope, so a
            # coverage call would read it as one file; it is refused instead.
            "no_test_scope",
            # A coverage diff found no requirements manifest listing a
            # requirement, so it has nothing to compare; it names where it looked.
            "no_requirements",
            # A coverage diff found no baseline in this process: only a stats run
            # this same server process answered leaves one.
            "no_coverage_baseline",
            # No read-back index could be consulted: the tool context holds no
            # stored-index context, or none for the protocol; it names the cause.
            "no_stored_index",
            # ``action=X`` named no public action: the run ended with Ivy's own
            # "X is not an exported action of any isolate" (ivy_check.py:949-950).
            # compute_verify_outcome derives this reason from that message, so
            # the tool and the journal give one word. A name a cached
            # public-action probe refuses is ``invalid_argument`` at validation
            # instead and never reaches the checker (Engine Landing 22).
            "unknown_action",
            # The per-action fan-out found no public actions to run for the
            # isolate, so there is nothing to check (Engine Landing 22).
            "model_unavailable",
            # The compile folder could not be prepared: the workspace puts the
            # file in a layer the server has no folder linking it for yet, or
            # linking failed. The compiler never ran.
            "staging_failed",
            # Ivy's own process died of a Python traceback before it evaluated a
            # check, and printed no diagnostic about the model, or it exited with
            # no error printed while the public-action probe built the isolate:
            # the run says nothing about the model (see :func:`ivy_crashed`).
            "ivy_crashed",
            # The server's own fault, and the floor for a failure no producer
            # typed. Never a caller's bad value: that is ``invalid_argument``.
            "internal_error",
        }
    ),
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

#: Reasons a stored result may be served for. Each states a fact about the
#: model's bytes -- the file and its includes -- which a cache's freshness check
#: guards: while those bytes are unchanged, the fact still holds. Every other
#: reason states a fact about the machine, the moment, the budget or the
#: server's state (a timeout, an abort, a stale index, a missing environment),
#: which can change while the bytes do not, so a result carrying one is never
#: stored, and never handed back as a run that already happened. PASS carries no
#: reason and is cacheable. Like ``partial``, this is a property of the reason,
#: not the status: ``check_failed`` and ``gate_failed`` are both FAIL.
_CACHEABLE_REASONS = frozenset(
    {
        "counterexample",
        "check_failed",
        "diagnostic_error",
        "empty_scope",
        "no_obligations",
        "trivial_obligations",
        "unknown_action",
        "model_unavailable",
    }
)


class ContractViolation(ValueError):
    """An outcome that cannot be true. Raised at construction, not read."""


def is_partial(reason: str | None) -> bool:
    """Whether work began and was interrupted, so some output may already exist.

    Args:
        reason: A member of a ``REASONS_BY_STATUS`` set, or None for PASS.

    Returns:
        True when the run started and was interrupted; False when it never
        started, and False for a run that reached a verdict of its own.
    """
    return reason in _PARTIAL_REASONS


def is_cacheable(outcome: dict) -> bool:
    """Whether a result with this outcome may be stored and served again.

    The one answer for every reader: a result cache deciding what to store,
    and a caller deciding whether a finished run may stand in for a new one.

    Args:
        outcome: An outcome envelope, as :func:`make` builds it.

    Returns:
        True for PASS and for a reason in ``_CACHEABLE_REASONS``; False for
        every other reason, and for a missing one on any status but PASS.
    """
    if outcome.get("status") == PASS:
        return True
    return outcome.get("reason") in _CACHEABLE_REASONS


#: The ``evidence.witness`` key naming what a verification found nothing to prove
#: in: isolates Ivy entered and saw no property, invariant or assertion in, or, in
#: the per-action fold, actions (317's R3 and R10). A completed run's entry with
#: no check goes here, never in ``unevaluated``, which keeps its one meaning.
WITNESS_NO_OBLIGATIONS = "no_obligations"

#: 317's R11, the detail of a run on an isolate Ivy found nothing to prove in.
_NOTHING_TO_PROVE_ISOLATE = (
    "isolate {isolate!r} holds nothing to prove: Ivy checked it and found no "
    "property, invariant or assertion"
)

#: 317's R11, a per-action run's base detail; :func:`label_action_scoped` puts
#: ``action A of isolate I: `` before it.
_NOTHING_TO_PROVE_ACTION = "Ivy found nothing to prove for this action"


def nothing_to_prove_clause(
    names: Sequence[str], unit: str, limit: int | None = None
) -> str:
    """The one sentence naming the units a verification found nothing to prove in.

    Both fan-out folds end their ``detail`` with it, every name (339's P2). The
    plugin's verdict line builds it from the same witness, cut at three (317's
    R12), through its byte-vendored copy of this module, so the engine and the
    hook can never word it apart.

    Args:
        names: The units in run order: isolates, or actions in the per-action
            fold.
        unit: ``"isolate"`` or ``"action"``.
        limit: How many names to print; the rest are counted as ``+k more``.
            None prints every name.

    Returns:
        ``N <unit>(s) held nothing to prove: a, b, c``, ending ``, +k more``
        when cut.

    Raises:
        ContractViolation: When *names* is empty or *limit* is below 1.
    """
    if not names:
        raise ContractViolation("a nothing-to-prove clause names at least one unit")
    if limit is not None and limit < 1:
        raise ContractViolation(f"a clause shows at least one name, got {limit!r}")
    shown = list(names) if limit is None else list(names)[:limit]
    clause = f"{len(names)} {unit}(s) held nothing to prove: " + ", ".join(shown)
    if len(names) > len(shown):
        clause += f", +{len(names) - len(shown)} more"
    return clause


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
        unevaluated: Names listed but never reached -- a timed-out or skipped
            isolate, or the top-level scope a fan-out never attempts. This is
            the field that makes "56 passed, 0 failed" self-refuting when the
            isolate the caller asked about is in here. A name Ivy entered and
            found nothing to prove in is not unreached: ivy_verify names it
            under ``witness[WITNESS_NO_OBLIGATIONS]`` instead.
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
        # field as a negative assertion, so ivy_index -- whose status reply is
        # {protocol, status, changed_files, total_files}, with refusal or reason
        # and rebuild_with for an index that is refused or was built with other
        # excluded folders, and no success key at all --
        # reported ERROR/"unknown error" for a call that worked.
        # An opaque success still asserts one thing: the call did its job.
        out = make(tool, PASS, evidence_=evidence("none", evaluated=1, discharged=1))
    # Derived once, after the branch, so no branch can forget it. Setting it
    # per-branch is what once let a cancelled run ship partial=False while
    # _error_result called the same reason partial.
    out["partial"] = is_partial(out["reason"])
    validate(out)
    return out


def isolate_summary(result: dict) -> list[dict]:
    """The run's per-isolate summary, or an empty list.

    Args:
        result: One ``ivy_check`` run's dict, before formatting.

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
        result: One ``ivy_check`` run's dict, before formatting.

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
    aborted -- INCOMPLETE, which reads as a run worth retrying. Retrying a
    missing module helps nobody; a bad ``include`` is a defect in the model.

    Deliberately not gated on ``success is False`` the way ``run_aborted`` is:
    the Ivy runner clears ``success`` whenever an error diagnostic exists,
    so the two can never disagree, and requiring it would silently drop a
    shape that carries diagnostics without the key.

    Args:
        result: One ``ivy_check`` run's dict, before formatting.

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
        result: One ``ivy_check`` run's dict, before formatting.

    Returns:
        True when the run ended without reaching a verdict.
    """
    if result.get("timed_out") or result.get("success") is not False:
        return False
    return not any(e.get("failed", 0) > 0 for e in isolate_summary(result))


#: How Python opens the report of an exception nobody caught.
_TRACEBACK = "Traceback (most recent call last):"
#: The exception classes of Ivy's own package, as a traceback's last line names
#: them. Ivy raises them about the model it reads, its logic's sort errors too.
_IVY_EXCEPTION = re.compile(r"ivy(?:\.(?:<locals>|\w+))+(?::|$)")
# A frame names its function. The place that a SyntaxError prints does not.
_TRACEBACK_FRAME = re.compile(r'  File ".*", line \d+, in ')
# The line that ends a traceback, whatever the class is named: the class, and the
# message when there is one. Only a traceback before it tells it from Ivy's own
# "error: message". A class defined inside a function has ``<locals>`` in its name.
_TRACEBACK_END = re.compile(r"([A-Za-z_](?:<locals>|[\w.])*)(?::\s*(.*)|$)")


def traceback_ends(lines: Sequence[str]) -> dict[int, re.Match[str]]:
    """The line that ends each Python traceback in *lines*, by its index.

    The end is the first line after the last frame that reads as a class, with or
    without a message. A line printed between two frames, such as Ivy's own ``OK``,
    ends nothing. Only when no line after the last frame reads so is the end looked
    for after the frame before it, and so on: a message may hold a line that reads
    as a frame.

    A traceback may stand behind a prefix, such as an indentation. Its lines are
    read without the prefix when its frames carry it too, and a line that does not
    carry it is then no part of the traceback. Behind a prefix, the first line opens
    a traceback only when a frame follows it. So the exceptions of an exception
    group are read, each behind the group's margin, and the group's own line is not.

    Args:
        lines: A run's output, one string per line.

    Returns:
        For each traceback that has an end, the match of that line without its
        prefix: the class as group 1, the message or None as group 2.
    """
    ends: dict[int, re.Match[str]] = {}
    named = [i for i, line in enumerate(lines) if _TRACEBACK in line]
    opened: list[tuple[int, str, list[int]]] = []
    for start, stop in zip(named, [*named[1:], len(lines)]):
        prefix = lines[start].partition(_TRACEBACK)[0]
        body = range(start + 1, stop)
        frames = [
            i
            for i in body
            if lines[i].startswith(prefix)
            and _TRACEBACK_FRAME.match(lines[i], len(prefix))
        ]
        if prefix and not frames:
            prefix = ""
            frames = [i for i in body if _TRACEBACK_FRAME.match(lines[i])]
            if not frames:
                continue
        opened.append((start, prefix, frames))
    stops = [*(start for start, _, _ in opened[1:]), len(lines)]
    for (start, prefix, frames), stop in zip(opened, stops):
        bounds = [*(frames or [start]), stop]
        spans = [range(frame + 1, after) for frame, after in zip(bounds, bounds[1:])]
        for i in (i for span in reversed(spans) for i in span):
            if not lines[i].startswith(prefix):
                continue
            end = _TRACEBACK_END.match(lines[i].removeprefix(prefix))
            if end is not None:
                ends[i] = end
                break
    return ends


def last_exception(output: str) -> str:
    """The line that ends the last Python traceback of *output* that has an end.

    Args:
        output: A run's output.

    Returns:
        The last exception of a chain: its class, and its message when there is
        one, without what stands before the traceback's lines. Empty for none.
    """
    ends = traceback_ends(output.splitlines())
    return ends[max(ends)].group().strip() if ends else ""


def ivy_crashed(result: dict) -> bool:
    """Whether Ivy died on a Python exception before it said anything of the model.

    The discriminator against :func:`load_failed`, which any error diagnostic
    satisfies, the exception's own line included. A run is a crash when its
    output holds a Python traceback and nothing in it is Ivy's word on the
    model: no check evaluated, no error of Ivy's or of the C++ build, and no
    exception of Ivy's own package.

    Args:
        result: One Ivy run's dict, before formatting. ``raw_output`` is read
            for the traceback: without it no run reads as a crash.

    Returns:
        True for a crash. False for a run that timed out, whatever it printed.
    """
    if result.get("timed_out") or result.get("success") is not False:
        return False
    raw = str(result.get("raw_output") or "")
    if _TRACEBACK not in raw:
        return False
    if any(check_evaluated(entry) for entry in isolate_summary(result)):
        return False
    if any(d.get("source") != "python_exception" for d in error_diagnostics(result)):
        return False
    lines = raw.splitlines()
    # A traceback behind a prefix, or in a group, names its exception there too.
    raised = [end.group() for end in traceback_ends(lines).values()]
    return not any(
        line.startswith(_IVY_ERROR_PREFIX) or _IVY_EXCEPTION.match(line)
        for line in [*lines, *raised]
    )


def crash_detail(result: dict) -> str:
    """The exception line of a run :func:`ivy_crashed` reads as a crash.

    Args:
        result: The run's dict, before formatting.

    Returns:
        The line that ends the last traceback, so the last exception of a chain;
        only the class for one that carries no message.
    """
    raw = str(result.get("raw_output") or "")
    return last_exception(raw) or "Ivy died on a Python exception"


def ivy_reported(result: dict, *messages: str) -> bool:
    """Whether the run ended with one of *messages* as Ivy's own error.

    Matched in full, never as a substring: another name, a name that merely
    contains the one asked for, or a trailing word is another error.

    Args:
        result: One Ivy run's dict, before formatting.
        *messages: The error texts, as Ivy words them, without ``error: ``.

    Returns:
        True when an error diagnostic carries one of them, or the error summary
        or the last line of ``raw_output`` prints it.
    """
    for diag in error_diagnostics(result):
        if str(diag.get("message") or "").strip() in messages:
            return True
    # The last non-empty line of the raw output, and no other line (controller
    # Ruling 12). A passed initializer check, which ``action=`` still runs,
    # makes the summary report the passed count, so this line is then the only
    # place Ivy's message survives. A sentence followed by later output is not
    # the run's end.
    raw = str(result.get("raw_output") or "")
    last = next((line for line in reversed(raw.splitlines()) if line.strip()), "")
    printed = {f"{_IVY_ERROR_PREFIX}{message}" for message in messages}
    return bool(
        {str(result.get("error_summary") or "").strip(), last.strip()} & printed
    )


def isolate_unknown(result: dict, isolate: str | None) -> bool:
    """Whether Ivy ended the run because the file has no isolate of that name.

    Args:
        result: One Ivy run's dict, before formatting.
        isolate: The run's ``isolate=`` argument, if any.

    Returns:
        True when Ivy itself says so; a run given no isolate never is.
    """
    return bool(isolate) and ivy_reported(result, f"undefined isolate: {isolate}")


def unknown_isolate_detail(isolate: str | None) -> str:
    """Name what ``isolate`` takes, for a run :func:`isolate_unknown` matches."""
    return (
        f"Invalid 'isolate' {isolate!r}: Ivy finds no isolate of that name. Pass one "
        "the file or its includes define, or leave it out."
    )


def compute_verify_outcome(
    result: dict,
    requested_isolate: str | None,
    *,
    requested_action: str | None = None,
    known_actions: Sequence[str] | None = None,
) -> dict:
    """Derive ivy_verify's outcome, refusing to claim more than was checked.

    A per-action run's ``check_results`` are keyed by the isolate, exactly like
    a whole-isolate run's. So the verdict is computed against
    ``requested_isolate``, and ``requested_action`` relabels it through
    :func:`label_action_scoped`. Comparing the action against the evaluated
    subjects instead would make every per-action run VACUOUS ``empty_scope``.

    The action decides one verdict itself (controller Ruling 9). A run that
    ended with Ivy's own error for it -- ``X is not an exported action of any
    isolate`` (``ivy_check.py:949-950``), matched exactly, as an error
    diagnostic's message, as the error summary, or as the last non-empty line
    of ``raw_output`` (controller Ruling 12), with or without ``ext:`` on the
    name -- is ERROR ``unknown_action``, never the INCOMPLETE ``aborted``
    its non-zero exit would otherwise read as. It is derived here, from the
    result, so the journal writes the same word as the tool. A timed-out run
    stays INCOMPLETE ``timeout``: it never reached the end-of-run error.

    Args:
        result: One ``ivy_check`` run's dict, before formatting.
        requested_isolate: The run's ``isolate=`` argument, if any.
        requested_action: Keyword-only. The run's bare ``action=`` name
            (``ext:`` already stripped), or None for a whole-isolate run. None
            returns exactly the outcome this function returned before the
            parameter existed.
        known_actions: Keyword-only. The isolate's public actions when a
            cached public-action probe knows them. A non-empty one is named, in
            the order given, in the ``unknown_action`` detail (67 R2); it
            affects no other verdict, and nothing without
            ``requested_action``.

    Returns:
        A validated outcome envelope; action-scoped, as
        :func:`label_action_scoped` describes, when ``requested_action`` is
        given.

    Raises:
        ContractViolation: When ``requested_action`` is given but empty, or
            without a ``requested_isolate``.
    """
    if requested_action is None:
        return _isolate_verify_outcome(result, requested_isolate)
    if not requested_action or not requested_isolate:
        raise ContractViolation(
            "a per-action verdict reads 'action X of isolate I' and needs both, "
            f"got requested_action={requested_action!r}, "
            f"requested_isolate={requested_isolate!r}"
        )
    out = _unknown_action_outcome(result, requested_action, known_actions)
    if out is None:
        out = _isolate_verify_outcome(result, requested_isolate)
        if out["status"] == VACUOUS and out["reason"] == "no_obligations":
            # 317's R11: the action's own words, not the isolate's. The base
            # detail is replaced here; the relabel adds "action A of isolate I: ".
            out = _validated(dict(out, detail=_NOTHING_TO_PROVE_ACTION))
    return label_action_scoped(out, action=requested_action, isolate=requested_isolate)


#: The ``mode`` every per-action verdict carries (map #9's 33 ruling 2), beside
#: the isolate fan-out's ``"fan_out"``. A consumer that folds outcomes never
#: reads it as a whole-isolate word.
ACTION_MODE = "action"


def label_action_scoped(outcome: dict, *, action: str, isolate: str) -> dict:
    """Relabel an outcome as one action's verdict: the one route for it (67 R7).

    A per-action check runs only "external actions must preserve the
    invariant" for ``action``; initialization and properties are skipped. The
    relabel says so and changes nothing else. ``status``, ``reason``,
    ``evidence`` and ``partial`` are the input's, so ``partial`` keeps its one
    meaning, "the run started and was interrupted", and gains none.

    * PASS: ``detail`` becomes exactly ``action X of isolate I preserves the
      invariants; initialization and properties were not checked.``, period
      included, as map #9's 33 quotes it (controller Ruling 11).
    * Every other status, ERROR included: ``detail`` keeps its text behind
      the prefix ``action X of isolate I: ``. An empty detail becomes the bare
      ``action X of isolate I``.
    * Every status: ``mode`` is :data:`ACTION_MODE` and ``subject`` is
      ``action``, carried as the top-level ``make`` extras that ``fan_out``
      and the isolate ``subject`` already use. VACUOUS ``empty_scope``'s
      ``subject`` moves from the isolate to the action; the isolate stays
      named in the prefix.

    Relabelling an outcome that already carries ``mode: "action"`` and the
    same ``subject`` returns an equal copy, so the prefix never doubles.

    Args:
        outcome: A valid envelope for one run on ``isolate``: from
            :func:`compute_verify_outcome` or :func:`make`, or the ``outcome``
            a tool's error path built. It is not modified. Its nested
            ``evidence`` block is shared with the returned envelope.
        action: Keyword-only. The bare action name (``ext:`` stripped).
        isolate: Keyword-only. The isolate the action was checked in.

    Returns:
        A new, validated envelope.

    Raises:
        ContractViolation: When ``action`` or ``isolate`` is empty, when the
            outcome is already labelled for a different action, when it
            carries another ``mode`` (a fold speaks for several runs, never
            for one action), or when the input itself is invalid.
    """
    if not action or not isolate:
        raise ContractViolation(
            "an action-scoped outcome needs both an action and an isolate, got "
            f"action={action!r}, isolate={isolate!r}"
        )
    mode = outcome.get("mode")
    if mode == ACTION_MODE:
        if outcome.get("subject") != action:
            raise ContractViolation(
                f"outcome is already action {outcome.get('subject')!r}'s verdict; "
                f"it cannot be relabelled as action {action!r}'s"
            )
        return _validated(dict(outcome))
    if mode is not None:
        raise ContractViolation(
            f"a mode {mode!r} outcome speaks for several runs; it cannot be "
            f"relabelled as action {action!r}'s verdict"
        )

    scope = f"action {action} of isolate {isolate}"
    if outcome.get("status") == PASS:
        detail = (
            f"{scope} preserves the invariants; "
            "initialization and properties were not checked."
        )
    elif outcome.get("detail"):
        detail = f"{scope}: {outcome['detail']}"
    else:
        detail = scope
    labelled = dict(outcome)
    labelled.update(detail=detail, mode=ACTION_MODE, subject=action)
    return _validated(labelled)


#: The tail of Ivy's end-of-run error when ``action=`` named no public action
#: (``ivy_check.py:949-950``): ``"{} is not an exported action of any
#: isolate".format(checked_action.get())``, the name exactly as passed. Ivy's
#: ``ErrorPrinter`` prints it through ``IvyError.__str__``, which has no
#: location for it, as ``error: <message>``: ``parse_ivy_output`` reads no
#: diagnostic from that, so it reaches the result as the error summary's
#: last-line fallback, or as a diagnostic's message when a rendering carries a
#: location, and as the last non-empty line of ``raw_output`` (controller
#: Ruling 12).
_UNKNOWN_ACTION_TAIL = " is not an exported action of any isolate"
_IVY_ERROR_PREFIX = "error: "


def _reports_unknown_action(result: dict, action: str) -> bool:
    """Whether the run ended with Ivy's unknown-action error for *action*.

    An ``ext:`` on the name is tolerated, since Ivy echoes the argument as it
    was passed.
    """
    message = action + _UNKNOWN_ACTION_TAIL
    return ivy_reported(result, message, f"ext:{message}")


def _unknown_action_outcome(
    result: dict, action: str, known_actions: Sequence[str] | None
) -> dict | None:
    """ERROR ``unknown_action`` for a run Ivy refused the action of, else None.

    Not yet labelled: :func:`compute_verify_outcome` labels it like any other
    per-action verdict. ``partial`` is False, as for every ERROR, and the
    evidence names nothing evaluated: whatever initializer checks ran before
    the error are not a verdict on the action.
    """
    if result.get("timed_out") or not _reports_unknown_action(result, action):
        return None
    detail = action + _UNKNOWN_ACTION_TAIL
    if known_actions:
        detail += "; known public actions: " + ", ".join(known_actions)
    return _validated(
        make(
            "ivy_verify",
            ERROR,
            reason="unknown_action",
            detail=detail,
            evidence_=evidence("checks"),
        )
    )


def _isolate_verify_outcome(result: dict, requested_isolate: str | None) -> dict:
    """The isolate-scoped verdict :func:`compute_verify_outcome` returns.

    Args:
        result: One ``ivy_check`` run's dict, before formatting.
        requested_isolate: The run's ``isolate=`` argument, if any.

    Returns:
        A validated outcome envelope.
    """
    if result.get("timed_out"):
        return _partial_verify(result, "timeout", requested_isolate)
    # Both before load_failed: a crash's exception line and a refused name can
    # each be an error diagnostic, and neither is a word on the model.
    if ivy_crashed(result):
        return _nothing_checked("ivy_crashed", crash_detail(result), requested_isolate)
    if isolate_unknown(result, requested_isolate):
        detail = unknown_isolate_detail(requested_isolate)
        return _nothing_checked("invalid_argument", detail, requested_isolate)
    if load_failed(result):
        return _diagnostic_failure(result, requested_isolate)
    if run_aborted(result):
        return _partial_verify(result, "aborted", requested_isolate)

    entries = isolate_summary(result)
    subjects = [e["name"] for e in entries if e.get("name") and check_evaluated(e)]
    # A completed run's entry with no check is an isolate Ivy entered -- the
    # entry is created on its `Isolate X:` header -- and found nothing to prove
    # in (317's R3). It is named under the witness, never in `unevaluated`,
    # which keeps its one meaning: listed, and never reached.
    empty = [e["name"] for e in entries if e.get("name") and not check_evaluated(e)]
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
        witness={WITNESS_NO_OBLIGATIONS: empty} if empty else None,
    )

    # `subject` is carried only where `evidence` cannot answer "what did the
    # caller ask about". Past this branch the requested isolate is provably in
    # `subjects`, so repeating it on a PASS or FAIL would put one fact in two
    # places -- the drift this contract exists to prevent. A per-action verdict
    # is the one stated exception: `evidence.subjects` names the isolate, so it
    # cannot say which action was asked about, and `label_action_scoped`
    # carries the action as `subject` on every status (67 R7).
    if requested_isolate and requested_isolate in empty:
        # 317's R1: Ivy entered the requested isolate and found no property,
        # invariant or assertion -- no verdict on it, never its pass, and
        # never an isolate the run did not reach.
        return _validated(
            make(
                "ivy_verify",
                VACUOUS,
                reason="no_obligations",
                detail=_NOTHING_TO_PROVE_ISOLATE.format(isolate=requested_isolate),
                evidence_=ev,
                subject=requested_isolate,
            )
        )
    if requested_isolate and requested_isolate not in subjects:
        # A name no summary entry carries: Ivy never entered it (an `extract`
        # prints no header). A misspelt name ends the run with Ivy's own error,
        # which `isolate_unknown` read above.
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


def _nothing_checked(reason: str, detail: str, requested_isolate: str | None) -> dict:
    """ERROR for a run that ended before Ivy checked anything of the model."""
    return _validated(
        make(
            "ivy_verify",
            ERROR,
            reason=reason,
            detail=detail,
            evidence_=evidence("checks"),
            subject=requested_isolate,
        )
    )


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
    """Derive ivy_coverage's outcome, splitting the ambiguous zero five ways.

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
    *absence* of a failure flag, which is the inference
    :func:`default_outcome` above explicitly forbids. An unestablished
    precondition is now INCOMPLETE, which sends nobody to the reindex that
    could not have helped.

    A model fills one analysed file at a time, so a reading taken before it
    has analysed every file in the scope counts only the files it has. Such a
    reading is INCOMPLETE however its counts read: a low count is never a
    PASS and an empty one is never VACUOUS, since the files not yet analysed
    may hold the very annotations the counts lack.

    A fifth zero is a protocol none of whose requirements manifests lists a
    requirement. It has none to cover, which is VACUOUS ``no_obligations`` --
    not ``no_evidence``, which says requirements were looked at. That zero is
    read from the manifests at the call, so no file still to analyse and no
    stale index can change it, and it comes ahead of both.

    Args:
        result: The dict the coverage handler returns before formatting.
            ``covered`` is expected to be the *honest* count, with
            requirements whose only exact assertions are trivial already
            removed. ``model_state`` is the builder state read at the moment
            the model was obtained; when it is absent no claim about
            readiness is made, since absence asserts nothing.
            ``no_requirement_detail`` is passed only for a protocol none of
            whose manifests lists a requirement, and is the outcome's detail.

    Returns:
        A validated outcome envelope.
    """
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

    no_requirement = result.get("no_requirement_detail")
    if no_requirement:
        return _validated(
            make(
                "ivy_coverage",
                VACUOUS,
                reason="no_obligations",
                detail=str(no_requirement),
                evidence_=ev,
                freshness=known,
            )
        )

    # A model that is still filling has not read every file in the scope, so
    # none of the readings below -- stale, empty, zero or covered -- can be
    # made of it yet. The counts stay, as a reading over the analysed files.
    analysed = result.get("analysed")
    if isinstance(analysed, dict):
        files, of = analysed.get("files"), analysed.get("of")
        if isinstance(files, int) and isinstance(of, int) and files < of:
            return _validated(
                make(
                    "ivy_coverage",
                    INCOMPLETE,
                    reason="still_computing",
                    detail=f"{files} of {of} files in the scope are analysed; "
                    "the counts read those files only",
                    evidence_=ev,
                    partial=is_partial("still_computing"),
                    freshness=known,
                )
            )

    if freshness == "stale_major":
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


def compute_rfc_section_outcome(
    result: dict, *, model_half_pending: bool = False
) -> dict:
    """Derive ivy_rfc's outcome for a section call read for an active workspace.

    The RFC half -- the section's text and normative statements -- is served
    whole on every branch, so the status speaks for the model information
    beside it:

    - No ``model_information`` because the host that reads the model half did
      not answer in time, or its answer was lost (*model_half_pending*):
      INCOMPLETE ``still_computing``, partial, with an RFC reply's own
      evidence; the host may still be reading it, so it is not read again.
    - No ``model_information`` otherwise (withheld or left out, a warning says
      why): the RFC half alone answers, PASS with an RFC reply's own evidence.
    - A block whose reading holds files not yet analysed: INCOMPLETE
      ``still_computing``, partial, since its counts read the analysed files
      only.
    - Otherwise PASS. With a requirement covered, the evidence is coverage's
      over the section: evaluated and discharged the covered count, skipped the
      rest of the requirements it lists. With none covered a PASS may not claim
      nothing evaluated, so the evidence is an RFC reply's own, and the zero is
      read from the block's records.

    Args:
        result: The section reply before formatting.
        model_half_pending: Whether the block is withheld because its host did
            not answer in time or its answer was lost; the reply's warnings say
            which.

    Returns:
        A validated outcome envelope.
    """
    tool = "ivy_rfc"
    rfc_half = evidence("none", evaluated=1, discharged=1)
    block = result.get("model_information")
    if not isinstance(block, dict):
        warnings = result.get("warnings") or []
        detail = str(warnings[-1]) if warnings else ""
        if model_half_pending:
            return _validated(
                make(
                    tool,
                    INCOMPLETE,
                    reason="still_computing",
                    detail=detail,
                    evidence_=rfc_half,
                    partial=is_partial("still_computing"),
                )
            )
        return _validated(make(tool, PASS, detail=detail, evidence_=rfc_half))

    records = block.get("requirements") or []
    listed = len(records)
    covered = sum(1 for record in records if record.get("covered"))
    known = {"index": block.get("index_freshness"), "model": block.get("model_state")}
    ev = evidence(
        "requirements",
        evaluated=covered,
        discharged=covered,
        skipped=max(listed - covered, 0),
    )

    analysed = block.get("analysed")
    if isinstance(analysed, dict):
        files, of = analysed.get("files"), analysed.get("of")
        if isinstance(files, int) and isinstance(of, int) and files < of:
            return _validated(
                make(
                    tool,
                    INCOMPLETE,
                    reason="still_computing",
                    detail=f"{files} of {of} files in the reading are analysed; "
                    "the model information reads those files only",
                    evidence_=ev,
                    partial=is_partial("still_computing"),
                    freshness=known,
                )
            )

    counted = (
        f"{covered} of the {listed} requirements the section lists are covered, "
        "as ivy_coverage counts them"
    )
    if covered == 0:
        return _validated(
            make(
                tool,
                PASS,
                detail=f"{counted}; the evidence is the RFC section's own",
                evidence_=rfc_half,
                freshness=known,
            )
        )
    return _validated(make(tool, PASS, detail=counted, evidence_=ev, freshness=known))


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
            payloads of ``action="status"`` and ``action="stop"`` are different
            families -- they report staleness, or which builds were ended, not a
            build -- and keep :func:`default_outcome`.

    Returns:
        A validated outcome envelope.
    """
    summaries = result.get("summaries") or []
    stopped = [s for s in summaries if s.get("status") == "stopped"]

    # build_protocol returns the refusal rather than raising, so it arrives
    # here unchanged. One refused protocol is enough: build_mcp_model needs
    # every protocol's cached graph, so the workspace model is affected too.
    refused = [s for s in summaries if s.get("status") == "refused_tier_downgrade"]
    if refused and not stopped:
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

    if stopped:
        # Only an ``ok`` among the others has a new index; a skipped or a refused
        # one keeps what it had, so each is named with its status.
        names = ", ".join(str(s.get("protocol")) for s in stopped)
        others = ", ".join(
            f"{s.get('protocol')} ({s.get('status')})"
            for s in summaries
            if s.get("status") != "stopped"
        )
        return _validated(
            make(
                "ivy_index",
                INCOMPLETE,
                reason="cancelled",
                detail=f"stopped, and no new index written: {names}"
                + (f"; the others: {others}" if others else ""),
                partial=is_partial("cancelled"),
                evidence_=ev,
            )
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


# The reply header: the fixed block every ivy-tools reply opens with. It states
# the outcome, the context, where the whole result is kept, and the values hooks
# read. The engine writes it in front of every reply's markdown and the plugin's
# hooks read it back, so both halves of its grammar live here, in the one
# byte-vendored module, where the label table below cannot drift between the two
# repos.
#
# The block is the reply's leading lines: line 1 is ``**Outcome**: <STATUS>``,
# each later line is a column-0 ``**Label**: value`` line or a ``> `` banner
# line, and the first blank line ends it. The reader reads that block alone, so
# a body line that happens to look like a header line can never stand in for one.

#: The values hooks read from a reply, in header order: ``(wire key, label,
#: kind)``. The wire key is the result dict's own name for the value, which is
#: what the reader returns it under; the label is the header's. ``kind`` says how
#: the value is spelled on its line. A value is written only when the result
#: carries one: ``None``, an empty string, an empty list and an empty dict are
#: skipped, while ``False`` and ``0`` are written.
REPLY_HEADER_VALUES: tuple[tuple[str, str, str], ...] = (
    ("success", "Success", "bool"),
    ("duration_seconds", "Duration", "seconds"),
    ("isolate", "Isolate", "str"),
    ("target", "Target", "str"),
    ("file", "File", "str"),
    ("protocol", "Protocol", "str"),
    ("test_name", "Test", "str"),
    ("iut_name", "IUT", "str"),
    ("trusted", "Trusted", "bool"),
    ("axiom_count", "Axioms", "int"),
    ("verdict", "Verdict", "str"),
    ("output_dir", "Output dir", "str"),
    ("experiment_summary", "Experiment summary", "summary"),
    ("message", "Message", "text"),
    ("check_results", "Failed checks", "checks"),
    ("act", "Act", "str"),
    ("record_id", "Record id", "str"),
    ("at", "At", "str"),
    ("protocol_dir", "Protocol dir", "str"),
    ("journal_protocol_dir", "Journal protocol dir", "str"),
    ("ticket_id", "Ticket id", "str"),
    ("event_id", "Event id", "str"),
    ("question_ticket_id", "Question ticket id", "str"),
    ("journal_event_ids", "Journal event ids", "names"),
    ("superseded_ids", "Superseded ids", "names"),
    ("total_manifests", "Manifests", "int"),
    ("results", "Results", "count"),
    ("reports", "Reports", "count"),
    ("recovered_from", "Recovered from", "str"),
    ("completed_at", "Completed at", "str"),
    ("recoverable", "Recoverable", "bool"),
)

#: The witness lists the header writes, as outcome lines: ``(witness key,
#: label)``. The rest of a witness is per-family detail that no hook reads.
_WITNESS_LINES: tuple[tuple[str, str], ...] = (
    (WITNESS_NO_OBLIGATIONS, "No obligations"),
    ("stale", "Stale"),
)

#: The file an ``ivy_iut_test`` run writes its summary to, in its output
#: directory. The header names this file rather than writing the summary out: it
#: is nested, and it is on disk for any reader that wants it.
EXPERIMENT_SUMMARY_FILE = "experiment_summary.json"

_HEADER_LINE_RE = re.compile(r"^\*\*(?P<label>[^*]+)\*\*: (?P<value>.*)$")
_BANNER_PAIR_RE = re.compile(r"^\*\*(?P<label>[^*]+)\*\*:\s*(?P<value>.*)$")
_EVIDENCE_RE = re.compile(
    r"^(?P<kind>[^,]+), (?P<evaluated>\d+) evaluated, "
    r"(?P<discharged>\d+) discharged, "
    r"(?P<refuted>\d+) refuted, (?P<skipped>\d+) skipped$"
)
_PRESERVED_RE = re.compile(
    r"^(?:`(?P<path>[^`]*)` )?"
    r"\(digest (?P<digest>[0-9a-f]+), (?P<size>\d+) bytes, "
    r"(?P<sub_kind>[^,]+), protocol (?P<protocol>[^)]*)\)$"
)
_CHECKS_RE = re.compile(r"^(?P<failed>\d+) of (?P<total>\d+)(?:: (?P<names>.*))?$")
_NAME_RE = re.compile(r"`([^`]*)`")
_ESCAPE_RE = re.compile(r"\\(\\|n)")


def _one_line(text: object) -> str:
    r"""Spell free text on one line: ``\`` as ``\\``, a newline as ``\n``, no CR."""
    return str(text).replace("\\", "\\\\").replace("\r", "").replace("\n", "\\n")


def _from_one_line(value: str) -> str:
    """Undo :func:`_one_line`."""
    return _ESCAPE_RE.sub(lambda m: "\\" if m.group(1) == "\\" else "\n", value)


def _names(names: Sequence[object]) -> str:
    """Spell a list of names, each in backticks, comma-separated."""
    return ", ".join(f"`{name}`" for name in names)


def _read_names(value: str) -> list[str]:
    """Undo :func:`_names`."""
    return _NAME_RE.findall(value)


def _unwrap(value: str) -> str:
    """Remove one pair of surrounding backticks."""
    if len(value) >= 2 and value.startswith("`") and value.endswith("`"):
        return value[1:-1]
    return value


def _carried(value: object) -> bool:
    """Whether a result value is worth a header line: not None, "", [] or {}."""
    return value is not None and value != "" and value != [] and value != {}


def _outcome_lines(contract: dict) -> list[str]:
    """The reply header's outcome lines, in their fixed order."""
    lines = [f"**Outcome**: {contract.get('status')}"]
    if contract.get("reason"):
        lines.append(f"**Reason**: {contract['reason']}")
    if contract.get("detail"):
        lines.append(f"**Detail**: {_one_line(contract['detail'])}")
    found = contract.get("evidence")
    ev: dict = found if isinstance(found, dict) else {}
    counts = [
        f"{int(ev.get(field) or 0)} {field}"
        for field in ("evaluated", "discharged", "refuted", "skipped")
    ]
    lines.append(f"**Evidence**: {ev.get('kind', 'none')}, " + ", ".join(counts))
    if ev.get("subjects"):
        lines.append(f"**Subjects**: {_names(ev['subjects'])}")
    if ev.get("unevaluated"):
        lines.append(f"**Unevaluated**: {_names(ev['unevaluated'])}")
    found_witness = ev.get("witness")
    witness: dict = found_witness if isinstance(found_witness, dict) else {}
    for key, label in _WITNESS_LINES:
        names = witness.get(key)
        if isinstance(names, list) and names:
            lines.append(f"**{label}**: {_names(names)}")
    if contract.get("mode"):
        lines.append(f"**Mode**: {contract['mode']}")
    if contract.get("subject"):
        lines.append(f"**Subject**: {contract['subject']}")
    if contract.get("partial"):
        lines.append("**Partial**: true")
    lines.append(f"**Contract**: {contract.get('contract_version', CONTRACT_VERSION)}")
    return lines


def _preserved_line(pointer: object, path: str | None) -> str | None:
    """The preserved-output line: the pointer plus its path, or why there is none."""
    if isinstance(pointer, dict) and pointer.get("digest"):
        where = f"`{path}` " if path else ""
        size = pointer.get("size", 0)
        sub_kind = pointer.get("sub_kind", "")
        protocol = pointer.get("protocol", "")
        return (
            f"**Preserved**: {where}(digest {pointer['digest']}, {size} bytes, "
            f"{sub_kind}, protocol {protocol})"
        )
    if isinstance(pointer, str) and pointer:
        return f"**Preserved**: {_one_line(pointer)}"
    return None


def _value_line(result: dict, key: str, label: str, kind: str) -> str | None:
    """One hook-read value's line, or None when the result carries none."""
    value = result.get(key)
    if kind == "count":
        # A list's length, written even at 0: a reader tests the key's presence.
        return f"**{label}**: {len(value)}" if isinstance(value, list) else None
    if not _carried(value):
        return None
    if kind == "bool" and isinstance(value, bool):
        return f"**{label}**: {'true' if value else 'false'}"
    if (
        kind == "seconds"
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    ):
        return f"**{label}**: {value:.2f}s"
    if kind == "names" and isinstance(value, list):
        return f"**{label}**: {_names(value)}"
    if kind == "summary":
        output_dir = result.get("output_dir")
        if not output_dir:
            return None
        return f"**{label}**: `{output_dir}/{EXPERIMENT_SUMMARY_FILE}`"
    if kind == "checks":
        if not isinstance(value, dict) or not int(value.get("failed") or 0) > 0:
            return None
        isolates: list[str] = []
        for group in value.get("failed_checks") or []:
            isolate = group.get("isolate") if isinstance(group, dict) else None
            if isolate and isolate not in isolates:
                isolates.append(isolate)
        line = f"**{label}**: {int(value['failed'])} of {int(value.get('total') or 0)}"
        return line + (f": {_names(isolates)}" if isolates else "")
    return f"**{label}**: {_one_line(value)}"


def format_reply_header(
    result: dict,
    *,
    banner: str = "",
    preserved_path: str | None = None,
    tool: str = "",
) -> str:
    """Write the reply header of one ivy-tools result.

    In order: the outcome lines (``**Outcome**``, ``**Reason**``, ``**Detail**``,
    ``**Evidence**``, ``**Subjects**`` and the rest of :func:`_outcome_lines`),
    the context banner, the preserved-output line, then each value of
    :data:`REPLY_HEADER_VALUES` the result carries. The block ends with a blank
    line, so the caller appends the body.

    Args:
        result: The result dict, with its ``outcome`` when it has one; one is
            derived with :func:`default_outcome` when it has none.
        banner: The context banner's ``> `` line(s), or "" for none.
        preserved_path: Where the preserved copy named by
            ``result["preserved_output"]`` is stored, written on the
            preserved-output line; None writes the pointer alone.
        tool: The bare tool name, for an outcome derived here.

    Returns:
        The header block, ending with a blank line.
    """
    contract = result.get("outcome")
    if not isinstance(contract, dict) or not contract.get("status"):
        contract = default_outcome(tool or "unknown", result)
    lines = _outcome_lines(contract)
    if banner:
        lines.extend(line for line in banner.split("\n") if line)
    preserved = _preserved_line(result.get("preserved_output"), preserved_path)
    if preserved is not None:
        lines.append(preserved)
    for key, label, kind in REPLY_HEADER_VALUES:
        line = _value_line(result, key, label, kind)
        if line is not None:
            lines.append(line)
    return "\n".join(lines) + "\n\n"


def _header_block(text: str) -> list[str] | None:
    """The leading header block's lines, or None when the text opens with no header."""
    lines = text.split("\n")
    first = _HEADER_LINE_RE.match(lines[0]) if lines else None
    if first is None or first.group("label") != "Outcome":
        return None
    block: list[str] = []
    for line in lines:
        if not line or not (line.startswith("> ") or _HEADER_LINE_RE.match(line)):
            break
        block.append(line)
    return block


def _read_value(kind: str, value: str) -> object:
    """Undo :func:`_value_line` for one value of ``kind``."""
    if kind == "bool":
        return {"true": True, "false": False}.get(value, value)
    if kind == "seconds":
        try:
            return float(value[:-1] if value.endswith("s") else value)
        except ValueError:
            return value
    if kind in ("int", "count"):
        return int(value) if value.lstrip("-").isdigit() else value
    if kind == "names":
        return _read_names(value)
    if kind == "text":
        return _from_one_line(value)
    if kind == "checks":
        match = _CHECKS_RE.match(value)
        if match is None:
            return value
        names = _read_names(match.group("names") or "")
        return {
            "failed": int(match.group("failed")),
            "total": int(match.group("total")),
            "failed_checks": [{"isolate": name} for name in names],
        }
    return _unwrap(value)


def parse_reply_header(text: object) -> dict | None:
    """Read the reply header back into the result's own field names.

    Args:
        text: An ivy-tools reply's text.

    Returns:
        A dict with ``outcome`` (``contract_version``, ``status``, ``reason``,
        ``detail``, ``evidence`` with ``kind``, the four counts, ``subjects``,
        ``unevaluated`` and a ``witness`` holding only the no-obligation names,
        ``partial``, and ``mode`` and ``subject`` when the header has them),
        ``banner`` (the banner's ``**Label**`` pairs, when there is a banner),
        ``preserved_output`` (the pointer dict, with ``path`` when the line
        names one, or the engine's reason string) and each value of
        :data:`REPLY_HEADER_VALUES` the header carries, under its wire key.
        None when the text does not open with ``**Outcome**:``.
    """
    if not isinstance(text, str):
        return None
    block = _header_block(text)
    if block is None:
        return None
    contract: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "status": None,
        "reason": None,
        "detail": "",
        "evidence": evidence(),
        "partial": False,
    }
    ev = contract["evidence"]
    parsed: dict[str, Any] = {"outcome": contract}
    by_label = {label: (key, kind) for key, label, kind in REPLY_HEADER_VALUES}
    witness_labels = {label: key for key, label in _WITNESS_LINES}
    banner: dict[str, str] = {}
    for line in block:
        if line.startswith("> "):
            for part in line[2:].split(" | "):
                pair = _BANNER_PAIR_RE.match(part.strip())
                if pair is not None:
                    banner[pair.group("label").strip()] = pair.group("value").strip()
            continue
        match = _HEADER_LINE_RE.match(line)
        if match is None:
            continue
        label, value = match.group("label"), match.group("value")
        if label == "Outcome":
            contract["status"] = value
        elif label == "Reason":
            contract["reason"] = value
        elif label == "Detail":
            contract["detail"] = _from_one_line(value)
        elif label == "Evidence":
            counts = _EVIDENCE_RE.match(value)
            if counts is not None:
                ev["kind"] = counts.group("kind")
                for field in ("evaluated", "discharged", "refuted", "skipped"):
                    ev[field] = int(counts.group(field))
        elif label == "Subjects":
            ev["subjects"] = _read_names(value)
        elif label == "Unevaluated":
            ev["unevaluated"] = _read_names(value)
        elif label in witness_labels:
            ev["witness"][witness_labels[label]] = _read_names(value)
        elif label == "Mode":
            contract["mode"] = value
        elif label == "Subject":
            contract["subject"] = value
        elif label == "Partial":
            contract["partial"] = value == "true"
        elif label == "Contract":
            contract["contract_version"] = value
        elif label == "Preserved":
            pointer = _PRESERVED_RE.match(value)
            if pointer is None:
                parsed["preserved_output"] = _from_one_line(value)
            else:
                found: dict[str, Any] = {
                    "digest": pointer.group("digest"),
                    "size": int(pointer.group("size")),
                    "sub_kind": pointer.group("sub_kind"),
                    "protocol": pointer.group("protocol"),
                }
                if pointer.group("path"):
                    found["path"] = pointer.group("path")
                parsed["preserved_output"] = found
        elif label in by_label:
            key, kind = by_label[label]
            parsed[key] = _read_value(kind, value)
    if banner:
        parsed["banner"] = banner
    return parsed
