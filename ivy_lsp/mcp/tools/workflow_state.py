"""Workflow state management tool: ivy_workflow_state.

Manages the active-workflow flag and build-state files that track
multi-session workflow progress for Ivy protocol models.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from typing import IO, Annotated, Any, Callable, Literal, get_args
from uuid import uuid4

import yaml
from pydantic import Field

from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.protocol_names import identifier_problem
from ivy_lsp.infra.utils.protocol_store import in_its_protocol, way_out
from ivy_lsp.infra.utils.serialization import (
    UNREADABLE_YAML_ERRORS,
    unreadable_yaml_reason,
    write_atomic,
    write_atomic_stream,
)
from ivy_lsp.mcp.tools import error_response, invalid_argument, safe_tool
from ivy_lsp.mcp.tools._helpers import least_or_error, validated_identifier_or_error
from ivy_lsp.mcp.tools.journal_locking import journal_lock
from ivy_lsp.mcp.tools.record_schema import RECORD_LOCK_NAME

logger = get_logger(__name__)

_TOOL = "ivy_workflow_state"

_STATE_DIR = ".panther-ivy"
_ACTIVE_WORKFLOW_FILE = "active-workflow"
_BUILD_STATE_FILE = "build-state.yaml"
# The build state's hand-kept blocks: set_build keeps each exactly as written.
_HAND_KEPT_BUILD_KEYS = ("decisions", "layers", "open_items", "tracks")
_JOURNAL_FILE = "workflow-journal.yaml"
_JOURNAL_ARCHIVE_DIR = "journal-archive"
#: The most rows the journal may hold before its older half is archived.
_JOURNAL_ROWS_KEPT = 200
#: The remedy for a link that takes one of the home's files out of its protocol.
_REMOVE_THE_LINK = "Remove the link, or put in its place what it leads to."

# The canonical workflow names. Mirrors `_KNOWN_WORKFLOWS` in the plugin's
# `hooks/scripts/lib/workflow_state/context.py`; parity is enforced by the
# plugin's `tests/test_event_types_parity.py`.
#
# This tool is the only writer of the active-workflow file, so its warning is
# the one check a name meets when it is written; the plugin's copy of the set is
# what the plugin's readers judge the flag by. That is why the two must move
# together: a workflow name outside this set renders PROJECT.md as `mode: idle`
# (the render script rejects it against `VALID_MODES`), so warm-resume silently
# stops offering to resume a workflow that is genuinely outstanding.
#
# Warn, never reject: the name may belong to a workflow being added, and
# refusing the write would strand the caller with no active workflow at all --
# failing louder than the drift it is guarding against.
_KNOWN_WORKFLOWS = frozenset(
    {
        "build",
        "refine",
        "experiment",
        "review",
        "triage",
        "meta",
    }
)

_VALID_EVENT_TYPES = frozenset(
    {
        "session_start",
        "turn_end",
        "decision",
        "phase_transition",
        "progress",
        "error",
        "gate_dispatched",
        "gate_verdict",
        "plan_approved",
        "knowledge_captured",
        "verify_result",
        "iut_result",
        "workflow_ended",
        "ticket_opened",
        "ticket_claimed",
        "ticket_released",
        "ticket_closed",
    }
)
# `context_switch` was retired 2026-09-21 (journal map ticket 07, ruling 6): no
# writer since 2026-04-28 on either surface. Its archived rows stay readable;
# this set is consulted only on the write path.
#
# `pending_dispatch` and `workflow_resumed` were retired the same way, with the
# orchestrator's last instruction to write them: after a SOUND plan gate it
# sets the plan's workflow and dispatches in the same turn. Their archived
# rows stay readable, and are read back exactly as written.
#
# `session_end` became `turn_end` on 2026-09-21 (journal map ticket 13): the
# plugin's writer is a Stop hook, so the row lands on every turn end while a
# workflow is active and never meant "the session ended". Old rows are not
# rewritten and are read back exactly as written. Same ticket:
# `session_start.stale_cleared` was retired.

# Event types whose payload keys are open-ended evidence rather than a
# closed field list: `progress` was already exempt (contract §3 declares
# it as `detail` OR `kind` + kind-specific fields); `gate_verdict`,
# `decision`, and `error` carry the same shape -- ad-hoc diagnostic keys
# attached per-event (`tally`, `rationale`, `tools_denied`, ...) are the
# point, not drift. The extra-key guard in `_handle_append_journal` only
# fires for event types NOT in this set. Mirrored in the plugin's
# `hooks/scripts/lib/workflow_state/context.py`; parity is enforced by
# the plugin's `tests/test_event_types_parity.py`.
_OPEN_PAYLOAD_TYPES = frozenset(
    {
        "progress",
        "gate_verdict",
        "decision",
        "error",
    }
)


# Payload shape per event type, transcribed from journaling-contract.md §3.
# Kept as a literal beside _VALID_EVENT_TYPES rather than derived from it:
# the plugin's tests/test_event_types_parity.py AST-parses a literal
# frozenset and a literal dict, and deriving one from the other would
# break that parser.
_EVENT_PAYLOAD_SCHEMA: dict[str, dict[str, tuple[str, ...]]] = {
    "session_start": {
        "required": ("resumed_from",),
        "optional": (),
    },
    "turn_end": {
        "required": ("reason",),
        "optional": ("clean", "phase_at_exit"),
    },
    "phase_transition": {
        "required": ("from", "to"),
        "optional": (),
    },
    # The pointer row of a determination: its one-line gist and its id. Only a
    # determination's writer appends it, and always with the id. Rows written
    # before the pointer existed carry `context` and no id, and read back as
    # free notes.
    "decision": {
        "required": ("summary", "determination_id"),
        "optional": ("context",),
    },
    "progress": {
        "required": (),
        "optional": ("detail", "kind"),
    },
    "error": {
        "required": ("pattern",),
        "optional": (
            "file",
            "line",
            "tool",
            "tool_name",
            "recoverable",
            "tool_result_excerpt",
        ),
    },
    "gate_dispatched": {
        "required": ("gate", "trigger", "artifact"),
        "optional": (
            "methodology",
            "artifacts",
            "tool_name",
            "plan_approved_ts",
            "observed_action",
            # G6's batch, written by the plugin's Stop hook at the turn end
            # (hook-review ticket 33): its size and the bounds that rebuild it.
            "candidate_count",
            "since_ts",
            "turn_end_ts",
            # G4 and G5: the judged run's preserved output, copied from the
            # tool result by the plugin's dispatch hooks, which the gate's
            # determination cites.
            "preserved_output",
        ),
    },
    "gate_verdict": {
        "required": ("gate", "verdict", "vote"),
        "optional": (
            "patterns",
            "cycle",
            "tier",
            "duration_s",
            "abstain_reason",
            "tally",
            "disagreements",
            "answer",
            "answers",
            "dispatch_event_id",
            "supersedes",
            "workflow",
            "phase",
        ),
    },
    "plan_approved": {
        "required": ("workflow", "phase_before_plan", "plan_file"),
        "optional": ("supersedes",),
    },
    "knowledge_captured": {
        "required": ("rule_file", "summary"),
        "optional": ("g6_cycle", "kept_count", "dropped_count"),
    },
    "verify_result": {
        "required": ("status", "isolate"),
        # `action` on an action-scoped run, `seed` when non-zero (map #9's 33
        # ruling 3; Engine Landing 41 ruling 3).
        "optional": ("cycle", "duration_s", "reason", "action", "seed"),
    },
    "iut_result": {
        "required": ("iut", "verdict"),
        "optional": ("test", "duration_s"),
    },
    "workflow_ended": {
        "required": ("outcome", "workflow", "last_phase"),
        "optional": ("idle_for_s", "detail"),
    },
    # A ticket's four acts. Each row names the ticket, its home (the writer's
    # `protocol` argument verbatim) and the act's closed facts; a release note
    # and a close's detail stay in the ticket file. `record_id` is the cited
    # question record on a `by: user` row; `reopened` is only ever `true`.
    "ticket_opened": {
        "required": ("ticket_id", "home", "kind", "effort_id", "by"),
        "optional": ("record_id", "reopened"),
    },
    "ticket_claimed": {
        "required": ("ticket_id", "home"),
        "optional": (),
    },
    "ticket_released": {
        "required": ("ticket_id", "home", "by", "holder_session_id"),
        "optional": ("record_id",),
    },
    "ticket_closed": {
        "required": ("ticket_id", "home", "word", "by", "cites"),
        "optional": ("record_id",),
    },
}


# Closed vocabularies, per field (journal map ticket 07, ruling 2): a value
# drawn from a fixed list is closed, whoever picks it -- a hook, the engine, a
# model or a person; prose is free. A ticket's close word is picked by its
# closer and is closed all the same, with no `unspecified` fallback. Mirrors the
# plugin's `hooks/scripts/lib/workflow_state/context.py::_EVENT_VALUE_ENUMS`; the
# plugin's tests/test_journal_value_enums.py AST-parses both, so every member
# is a string literal here too, not an import. A value outside
# the set warns and is still written -- the missing-required-key policy.
_EVENT_VALUE_ENUMS: dict[str, dict[str, frozenset[str]]] = {
    "turn_end": {
        "reason": frozenset({"clean_stop", "stale_workflow"}),
    },
    "workflow_ended": {
        "outcome": frozenset(
            {"completed", "abandoned", "expired", "superseded", "unspecified"}
        ),
    },
    "verify_result": {
        "status": frozenset({"PASS", "FAIL", "VACUOUS", "INCOMPLETE", "ERROR"}),
        "reason": frozenset(
            {
                "counterexample",
                "check_failed",
                "diagnostic_error",
                "gate_failed",
                "empty_scope",
                "no_obligations",
                "trivial_obligations",
                "no_evidence",
                "timeout",
                "cancelled",
                "queue_timeout",
                "aborted",
                "memory_exhausted",
                "still_computing",
                "index_stale",
                "index_unknown",
                "resolver_unavailable",
                "model_not_ready",
                "invalid_argument",
                "file_not_found",
                "environment_missing",
                "permission_denied",
                "schema_downgrade",
                "lock_contended",
                "ivy_install_mismatch",
                "no_files_matched",
                "no_test_scope",
                "no_requirements",
                "no_coverage_baseline",
                "no_stored_index",
                "unknown_action",
                "model_unavailable",
                "staging_failed",
                "ivy_crashed",
                "internal_error",
            }
        ),
    },
    "gate_verdict": {
        "verdict": frozenset({"sound", "unsound", "abstain"}),
    },
    "gate_dispatched": {
        "gate": frozenset(
            {"g0", "g0b", "g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8"}
        ),
        "methodology": frozenset({"nct", "nact", "nsct"}),
    },
    "iut_result": {
        "verdict": frozenset(
            {
                "NO_VIOLATION_FOUND",
                "NON_COMPLIANT",
                "TESTER_CRASH",
                "IUT_CRASH",
                "INCONCLUSIVE",
            }
        ),
    },
    "ticket_opened": {
        "kind": frozenset({"question", "research", "work"}),
        "by": frozenset(
            {
                "session",
                "user",
                "question_recorder",
                "gate_tally_writer",
                "determination_writer",
                "withdrawal_writer",
            }
        ),
    },
    "ticket_released": {
        "by": frozenset({"holder", "user"}),
    },
    "ticket_closed": {
        "word": frozenset({"done", "out_of_scope", "abandoned"}),
        "by": frozenset({"holder", "user"}),
    },
}

# Free-text fields and their write-time caps (ticket 07, ruling 3): truncated
# with a visible marker, never dropped. Mirrors the plugin's `_FREE_TEXT_LIMITS`.
_FREE_TEXT_LIMITS: dict[str, dict[str, int]] = {
    "workflow_ended": {"detail": 500},
    "gate_dispatched": {"observed_action": 500},
}
_TRUNCATION_MARKER = " …[truncated]"

# Path-shaped fields and their length caps (journal map ticket 15, from 04's
# rulings 1-2): the value is a filesystem path to the one thing the event
# names -- `gate_dispatched.artifact` is the file the gate judged -- so it is
# newline-free and short. A value that fails is moved into the warning and the
# field is written as None: warn-and-write, never a dropped row, and a reader
# that treats the field as a path never receives a heredoc (five archived G0b
# rows hold one). Mirrors the plugin's `_FIELD_SHAPES`; parity is pinned by the
# plugin's tests/test_journal_value_enums.py, so every entry stays a literal.
# A list-valued field is checked element by element: each element that is not
# a string, holds a newline or runs over the cap is written as None with a
# warning naming its index, and the list itself is never dropped or capped.
# `ticket_closed.cites` is such a list: each element is a record id or a path
# to research findings.
_FIELD_SHAPES: dict[str, dict[str, int]] = {
    "gate_dispatched": {"artifact": 1024},
    "ticket_closed": {"cites": 1024},
}

#: The outcomes a clear may name (ticket 01, ruling 3); `unspecified` is the
#: warn-and-write fallback, never a choice.
_WORKFLOW_OUTCOMES = _EVENT_VALUE_ENUMS["workflow_ended"]["outcome"]


def _validate_payload_values(
    event_type: str, payload: dict, warnings: list[str]
) -> dict:
    """Warn on out-of-vocabulary values, cap free text, null a non-path value.

    Returns the payload to write -- a copy when truncation or nulling changed
    it, so the caller's dict is never rewritten under it. Mirrors the value
    check, the free-text cap and the shape rule in the plugin's
    ``append_journal_event``.
    """
    for field, members in _EVENT_VALUE_ENUMS.get(event_type, {}).items():
        if field in payload and payload[field] not in members:
            warnings.append(
                f"{event_type}.{field}={payload[field]!r} is not in its closed "
                f"vocabulary {sorted(members)} (journaling-writers.md §3)"
            )
    for field, limit in _FREE_TEXT_LIMITS.get(event_type, {}).items():
        value = payload.get(field)
        if isinstance(value, str) and len(value) > limit:
            payload = dict(payload)
            payload[field] = (
                value[: limit - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
            )
    # Path-shaped fields (journal map ticket 15): a newline or an over-limit
    # value is not a path. It goes into the warning and the field is written
    # as None, so the row and its gate survive while no reader that treats
    # the field as a path is handed free text.
    for field, limit in _FIELD_SHAPES.get(event_type, {}).items():
        value = payload.get(field)
        # A list-valued field (`ticket_closed.cites`) is checked per element:
        # a malformed element is nulled with a warning naming its index, and
        # the list is kept whole -- never dropped, never capped.
        if isinstance(value, list):
            checked = list(value)
            for index, element in enumerate(value):
                if not isinstance(element, str):
                    why = "not a string"
                elif "\n" in element:
                    why = "contains a newline"
                elif len(element) > limit:
                    why = f"{len(element)} characters, over the {limit} cap"
                else:
                    continue
                warnings.append(
                    f"{event_type}.{field}[{index}] is malformed ({why}) -- "
                    "written as null (journaling-writers.md §3)"
                )
                checked[index] = None
            if checked != value:
                payload = dict(payload)
                payload[field] = checked
            continue
        if isinstance(value, str) and ("\n" in value or len(value) > limit):
            why = (
                "contains a newline"
                if "\n" in value
                else f"{len(value)} characters, over the {limit} cap"
            )
            warnings.append(
                f"{event_type}.{field} is not path-shaped ({why}) -- written "
                "as null (journaling-writers.md §3)"
            )
            payload = dict(payload)
            payload[field] = None
    return payload


def _idle_seconds(active: dict) -> int | None:
    """Seconds since the flag's last activity, or None when it cannot be read."""
    raw = active.get("last_activity") or active.get("started")
    if not raw:
        return None
    try:
        last = datetime.fromisoformat(str(raw))
    except (TypeError, ValueError):
        return None
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    return max(0, int((datetime.now(timezone.utc) - last).total_seconds()))


def _workflow_ended_entry(
    active: dict, outcome: str | None, detail: str | None, warnings: list[str]
) -> dict:
    """Build the ``workflow_ended`` envelope for ``active`` (ticket 01, ruling 1).

    The journal's one terminal event is written by the clear itself, so no
    caller can end a workflow without recording why. ``None`` or an unknown
    outcome is recorded as ``unspecified`` with a warning (ruling 4): refusing
    the clear would leave the zombie flag the event exists to end.
    """
    if outcome is None:
        warnings.append(
            "clear called without an outcome; recording workflow_ended"
            "{outcome: unspecified} -- pass one of "
            f"{sorted(_WORKFLOW_OUTCOMES - {'unspecified'})}"
        )
        outcome = "unspecified"
    elif outcome not in _WORKFLOW_OUTCOMES:
        warnings.append(
            f"unknown workflow outcome {outcome!r}; recording workflow_ended"
            "{outcome: unspecified} -- expected one of "
            f"{sorted(_WORKFLOW_OUTCOMES - {'unspecified'})}"
        )
        outcome = "unspecified"
    payload: dict[str, Any] = {
        "outcome": outcome,
        "workflow": active.get("workflow"),
        "last_phase": active.get("phase"),
    }
    if outcome == "expired":
        idle = _idle_seconds(active)
        if idle is not None:
            payload["idle_for_s"] = idle
    if detail:
        payload["detail"] = detail
    payload = _validate_payload_values("workflow_ended", payload, warnings)
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "type": "workflow_ended",
        "workflow": active.get("workflow"),
        "phase": active.get("phase"),
        "payload": payload,
        "event_id": uuid4().hex[:12],
        # session_id: the engine is handed no session identity (journal map
        # ticket 02); the plugin's PostToolUse hook `record/journal-stamp.py`
        # stamps the rows whose event_id the tool response names. A
        # `superseded` row is deliberately NOT named in any response: it ends
        # a workflow that may be a peer's, so it stays null.
        "session_id": None,
    }


#: The reserved protocol name of the plugin home: work that concerns no
#: protocol -- plugin self-maintenance -- keeps its flag and journal in
#: ``protocol-testing/.panther-ivy/``, the state directory of the
#: ``protocol-testing/`` root itself (journal map ticket 06, ruling 5).
_PLUGIN_HOME = "plugin"


def _resolve_protocol_dir(
    ctx: Any, protocol: str | None, *, for_write: bool = False
) -> str | None:
    """Resolve the home a workflow's state lives in.

    An explicit ``protocol`` names ``protocol-testing/<protocol>/``, or the
    ``protocol-testing/`` root itself for the reserved name ``plugin``. Without
    one, a READ may fall back to the server's in-memory active workspace as a
    scope; a WRITE may not (journal map ticket 06, rulings 2 and 6): a journal
    row is filed in the home of the workflow it belongs to, never by whatever
    someone last selected, so ``for_write=True`` returns ``None`` and the
    caller refuses with an error naming the parameter.

    A non-empty ``protocol`` that is not a bare identifier names no home at
    all: it is never joined. ``ivy_workflow_state`` refuses it with an error
    naming ``protocol`` before it gets here; the other callers (the verify
    journal, the fingerprint recorder) infer or receive a protocol themselves
    and decline on the ``None``.
    """
    root = getattr(ctx, "root", None)
    if root is None:
        return None
    if protocol and identifier_problem("protocol", protocol) is not None:
        return None

    proto_testing = os.path.join(root, "protocol-testing")
    if not os.path.isdir(proto_testing):
        return None

    if protocol == _PLUGIN_HOME:
        return proto_testing

    if protocol:
        candidate = os.path.join(proto_testing, protocol)
        return candidate if os.path.isdir(candidate) else None

    if for_write:
        return None

    ws = getattr(ctx, "active_workspace", None)
    if ws is not None:
        group = getattr(ws, "active_group", None)
        if group:
            candidate = os.path.join(proto_testing, group)
            if os.path.isdir(candidate):
                return candidate

    return None


def _write_destination(
    ctx: Any, protocol: str | None
) -> tuple[str | None, dict | None]:
    """The home a write goes to, or the error reply that refuses it.

    Five refusals, told apart on purpose: no ``protocol`` at all (the caller
    must name the workflow's home -- the workspace setting is not a
    destination); no ``protocol-testing/`` root under the workspace at all,
    so that no name, the reserved one included, can resolve (the first wire
    run of ``plugin-home-g0b`` hit this and was told the NAME was wrong);
    a name that matches no directory under a root that exists; a home whose
    ``.panther-ivy`` is a link that leads nowhere or no folder at all; and one
    whose ``.panther-ivy`` may not be written in, or may not be made. The first
    and the third are the caller's, ERROR ``invalid_argument``; the others are
    the workspace's state, which no other argument would change.
    """
    if not protocol:
        return None, invalid_argument(
            _TOOL,
            "This write requires 'protocol': a journal row is filed in the home "
            "of the workflow it belongs to, never by the workspace setting "
            "(journaling-contract.md section 1). Pass the workflow's protocol, "
            "or 'plugin' for plugin-maintenance work.",
        )
    protocol_dir = _resolve_protocol_dir(ctx, protocol, for_write=True)
    if protocol_dir is None:
        refusal = _names_no_home(ctx, protocol)
        if refusal is None:
            root = getattr(ctx, "root", None)
            refusal = error_response(
                f"no protocol-testing/ directory under the workspace root "
                f"({root or 'unresolved'}), so protocol '{protocol}' has no home to "
                "be filed in."
            )
        return None, refusal
    fault = _write_fault(_state_dir(protocol_dir)) or _linked_away(protocol_dir)
    if fault is not None:
        why, remedy = fault
        return None, error_response(
            f"{why}, so nothing can be filed in the home of protocol '{protocol}'. "
            f"{remedy} Nothing was written."
        )
    return protocol_dir, None


def _names_no_home(ctx: Any, protocol: str, tool: str = _TOOL) -> dict | None:
    """Refuse a protocol name that no directory under ``protocol-testing/`` has.

    None for a home, and for a workspace with no ``protocol-testing/`` at all:
    there no name can resolve, so the name is not what is wrong.

    Args:
        ctx: The tool context; its workspace root locates the homes.
        protocol: The name a caller gave.
        tool: The calling tool's bare name, for the refusal's outcome.

    Returns:
        None, or an error reply typed ERROR ``invalid_argument``.
    """
    root = getattr(ctx, "root", None)
    if root is None or not os.path.isdir(os.path.join(root, "protocol-testing")):
        return None
    if _resolve_protocol_dir(ctx, protocol) is not None:
        return None
    return invalid_argument(
        tool,
        f"protocol '{protocol}' names no directory under protocol-testing/ "
        "(and is not the reserved name 'plugin').",
    )


def home_refusal(ctx: Any, protocol: str, tool: str) -> dict | None:
    """Refuse the ``protocol`` of a run whose records would have nowhere to go.

    A tool that keeps its output in a home asks before it runs, since it would
    else say so only once the run had ended.

    Args:
        ctx: The tool context; its workspace root locates the homes.
        protocol: The name a caller gave.
        tool: The calling tool's bare name, for the refusal's outcome.

    Returns:
        None for a home, else an error reply typed ERROR ``invalid_argument``.
    """
    return validated_identifier_or_error("protocol", protocol, tool) or (
        _names_no_home(ctx, protocol, tool)
    )


def _state_dir(protocol_dir: str) -> str:
    return os.path.join(protocol_dir, _STATE_DIR)


def _ensure_state_dir(protocol_dir: str) -> str:
    path = in_its_protocol(_state_dir(protocol_dir))
    os.makedirs(path, exist_ok=True)
    return path


def _read_active_state(state_path: str) -> dict | None:
    """Read and parse the active-workflow YAML file."""
    filepath = os.path.join(state_path, _ACTIVE_WORKFLOW_FILE)
    if not os.path.exists(filepath):
        return None
    try:
        with open(in_its_protocol(filepath), encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except UNREADABLE_YAML_ERRORS:
        return None
    return data if isinstance(data, dict) else None


def _journal_file(state_path: str) -> str:
    """Return the journal path for a ``.panther-ivy`` state directory.

    Single source for the path so ``_read_journal``, ``_write_journal`` and
    ``journal_lock`` cannot drift onto different files -- an advisory lock on
    a different path protects nothing.
    """
    return os.path.join(state_path, _JOURNAL_FILE)


class JournalUnreadableError(Exception):
    """The journal, or a link in its place, exists but cannot be read as a list.

    Callers must not fall back to ``[]``: a writer that does so appends one
    entry onto an assumed-empty history and replaces the damaged file with
    it. That path once replaced 826 live entries with one. Mirror of the
    plugin's ``hooks/scripts/lib/workflow_state/schema.py`` exception.
    """


def _leads_nowhere(path: str) -> bool:
    """Whether *path*, or the folder it is in, is a link that leads nowhere."""
    return any(
        os.path.islink(link) and not os.path.exists(link)
        for link in (os.path.dirname(path), path)
    )


def _folder_fault(path: str) -> tuple[str, str] | None:
    """Why what stands at *path* cannot serve as a folder, and the remedy.

    None for a folder, and for a path where nothing stands: one can be made there.
    """
    if _leads_nowhere(path):
        return f"{path} is a link that leads nowhere", "Repair or remove the link."
    if os.path.exists(path) and not os.path.isdir(path):
        return f"{path} is not a folder", "Move or remove it."
    why = way_out(path)
    return None if why is None else (why, _REMOVE_THE_LINK)


def _linked_away(protocol_dir: str) -> tuple[str, str] | None:
    """Name the first of a home's own files that a link takes out of the protocol.

    Returned as :func:`_folder_fault` returns it. Whoever wrote the repository can have
    put the link there, so no such file is read, written or locked.
    """
    state = _state_dir(protocol_dir)
    for name in (
        _JOURNAL_FILE,
        f"{_JOURNAL_FILE}.lock",
        _JOURNAL_ARCHIVE_DIR,
        RECORD_LOCK_NAME,
        _ACTIVE_WORKFLOW_FILE,
        _BUILD_STATE_FILE,
    ):
        why = way_out(os.path.join(state, name))
        if why is not None:
            return why, _REMOVE_THE_LINK
    return None


def _write_fault(path: str) -> tuple[str, str] | None:
    """Why no file can be made in the folder at *path*, and the remedy; None if one can.

    A folder that is not there is made in the nearest one above that is, so that one
    is asked.
    """
    fault = _folder_fault(path)
    if fault is not None:
        return fault
    asked = os.path.abspath(path)
    while not os.path.isdir(asked):
        asked = os.path.dirname(asked)
    if os.access(asked, os.W_OK | os.X_OK):
        return None
    return f"{asked} cannot be written to", "Change its permissions or unlock it."


def _unreadable_home(protocol_dir: str, home: str) -> dict | None:
    """The refusal of a read over a home or state folder that cannot be used, or None.

    Either may be closed, the state folder may be broken, and a link can take it, or a
    file in it, out of the protocol. A home with no state folder is not refused: it
    holds nothing yet.
    """
    path = _state_dir(protocol_dir)
    fault = _folder_fault(path)
    for folder in (protocol_dir, path):
        if fault is None and os.path.isdir(folder) and not os.access(folder, os.X_OK):
            fault = f"{folder} cannot be entered", "Change its permissions."
    fault = fault or _linked_away(protocol_dir)
    if fault is None:
        return None
    why, remedy = fault
    return error_response(
        f"{why}, so nothing in the home of protocol '{home}' can be read. {remedy}"
    )


def _load_entries(filepath: str) -> list[dict]:
    """Read a YAML entry list, or raise :class:`JournalUnreadableError`.

    Returns:
        The entry list, or ``[]`` only when the file does not exist. A link that
        leads nowhere, on the file or on its folder, is not a missing file. An
        empty existing file parses to ``None`` and is unreadable: it is the
        signature of a truncated write, not of an empty history.

    Raises:
        JournalUnreadableError: The file cannot be reached or read, a link on it
            or on its folder leads nowhere or out of the protocol, or the file is
            not UTF-8, is unparseable, holds a value YAML cannot build (a date
            with month 99) or parses to something other than a list.
    """
    try:
        os.stat(in_its_protocol(filepath))
    except OSError as exc:
        if isinstance(exc, FileNotFoundError) and not _leads_nowhere(filepath):
            return []
        raise JournalUnreadableError(
            f"cannot read journal at {filepath}: {exc}"
        ) from exc
    try:
        with open(filepath, encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
    except UNREADABLE_YAML_ERRORS as exc:
        raise JournalUnreadableError(
            f"cannot parse journal at {filepath}: {unreadable_yaml_reason(exc)}"
        ) from exc
    if not isinstance(loaded, list):
        raise JournalUnreadableError(
            f"journal at {filepath} parsed to {type(loaded).__name__}, expected a list"
        )
    return loaded


def _read_journal(state_path: str) -> list[dict]:
    """Read the journal of a ``.panther-ivy`` state directory; see _load_entries."""
    return _load_entries(_journal_file(state_path))


def _dump_yaml(data: Any, stream: IO[str]) -> None:
    yaml.safe_dump(data, stream, default_flow_style=False)


def _dump_yaml_atomic(
    path: str, data: Any, *, write: Callable[[Any, IO[str]], None] = _dump_yaml
) -> None:
    """Serialise *data* to *path* through the shared atomic writer.

    ``open(path, "w")`` truncates before the bytes land, so a crash, a full
    disk, or a serialisation error left the journal empty. The writer places
    its temp file beside *path*, which keeps the rename on one filesystem.
    *write* turns the data into text and runs exactly once per write.
    """
    os.makedirs(in_its_protocol(os.path.dirname(path)), exist_ok=True)
    write_atomic_stream(
        path,
        lambda f: write(data, f),
        mode="w",
        encoding="utf-8",
    )


def _write_journal(state_path: str, entries: list[dict]) -> None:
    """Write the journal YAML file atomically."""
    _dump_yaml_atomic(_journal_file(state_path), entries)


def _load_or_quarantine(state_path: str, warnings: list[str]) -> list[dict]:
    """Read the journal for a write; quarantine it if it cannot be read.

    Callers must hold ``journal_lock``. The damaged bytes move to a sibling
    ``<name>.corrupt-<UTC stamp>`` file, same naming as the plugin's hook, so
    one search finds both repos' quarantines. If the rename finds the file
    gone, the plugin's hook quarantined first and started a fresh journal;
    re-read it rather than assume empty, or this append would discard the
    entry that writer just made.
    """
    try:
        return _read_journal(state_path)
    except JournalUnreadableError as exc:
        return _quarantine(state_path, str(exc), warnings)


def _quarantine(state_path: str, problem: str, warnings: list[str]) -> list[dict]:
    """Move the journal to its ``.corrupt-<UTC stamp>`` name; warn with *problem*.

    Returns:
        The rows to append to: ``[]``, or those of the journal a peer started when
        it moved this one first.
    """
    journal_path = _journal_file(state_path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    quarantine = f"{journal_path}.corrupt-{stamp}"
    try:
        os.replace(journal_path, quarantine)
    except FileNotFoundError:
        return _read_journal(state_path)
    message = (
        f"{problem}; moved to {os.path.basename(quarantine)} and started a "
        "fresh journal -- recover it by hand"
    )
    logger.warning("[ivy-journal] %s", message)
    warnings.append(f"[ivy-journal] {message}")
    return []


def _append_or_quarantine(
    state_path: str, new_entries: list[dict], warnings: list[str]
) -> list[dict]:
    """Append to the journal; quarantine one that cannot be read or written back.

    Callers must hold ``journal_lock``. A journal nested too deep loads, but
    ``yaml.safe_dump`` cannot write it back: the dumper recurses deeper than the
    loader. New entries nested too deep raise, and the readable journal stays.

    Returns:
        The entries the journal now holds.
    """
    entries = _load_or_quarantine(state_path, warnings)
    try:
        _write_journal(state_path, entries + new_entries)
    except RecursionError as exc:
        # Which half is at fault: the same write, made from this frame, tries the
        # old rows and then the new ones beside the journal. A dump called from
        # here has a few more levels left than the write, so it cannot tell.
        with tempfile.TemporaryDirectory(dir=state_path, suffix=".tmp") as scratch:
            try:
                _write_journal(scratch, entries)
            except RecursionError:
                _write_journal(scratch, new_entries)
            else:
                raise
        journal_path = _journal_file(state_path)
        problem = f"journal at {journal_path} nests too deep to be written back: {exc}"
        entries = _quarantine(state_path, problem, warnings)
        _write_journal(state_path, entries + new_entries)
    return entries + new_entries


#: The actions that only read a home, where a write names it on its own.
_HOME_READS = ("get", "get_build", "get_journal")

_WorkflowStateAction = Literal[
    "set",
    "get",
    "clear",
    "get_build",
    "set_build",
    "append_journal",
    "get_journal",
    "record",
    "standing",
    "dossier",
]


def register_workflow_state_tools(mcp: Any, ctx: Any) -> None:
    """Register workflow state management MCP tools."""

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_workflow_state(
        action: Annotated[
            _WorkflowStateAction,
            Field(
                description="The operation to run; the description gives each "
                "action one line."
            ),
        ],
        workflow: Annotated[
            str | None,
            Field(
                description='For action="set": one of the six canonical '
                'workflow names -- "build", "refine", "experiment", "review", '
                '"triage", "meta". Anything else is written but warned about.'
            ),
        ] = None,
        phase: Annotated[
            str | None,
            Field(
                description='For action="set": the current phase within the '
                "workflow."
            ),
        ] = None,
        protocol: Annotated[
            str | None,
            Field(
                description="The workflow's home: a protocol name (e.g. "
                '"bgp") or "plugin". Required by set, clear, append_journal, '
                "set_build, record and dossier, which refuse and write nothing "
                "without it; reads, standing included, fall back to the active "
                "workspace."
            ),
        ] = None,
        state: Annotated[
            str | dict | None,
            Field(
                description='JSON-encoded dict. For action="set_build": the '
                "build state, which replaces the file; leave out `decisions`, "
                "`layers`, `tracks` and `open_items` and the blocks on disk are "
                "kept, since a change to one is refused. "
                'For action="append_journal": the event payload. '
                'For action="record": the act\'s fields.'
            ),
        ] = None,
        act: Annotated[
            Literal[
                "determine",
                "withdraw",
                "correct",
                "attach",
                "open_ticket",
                "claim",
                "release",
                "close",
                "note",
                "amend_ticket",
                "defer",
                "open_effort",
                "close_effort",
                "set_goal",
                "amend_effort",
            ]
            | None,
            Field(
                description='For action="record": the act on the home\'s '
                "lifecycle record. Its fields go in `state`: `ticket_id` or "
                '`effort_id` for an existing record; `by` ("session", the '
                'default, or "user"); and for a user\'s act `record_id`, the '
                "id of the question record holding the user's answer, without "
                "which the act is refused. open_ticket takes `kind` (question, "
                "research, work), `text`, optional `effort`, `blockers` "
                "([{home, id}]), `subject` ({kind, value[, file]}, kind one of "
                "requirement_tag, file_symbol, plugin_topic), "
                "`citations` (the files it came from, each at a commit, "
                "which is named by its id and never by a branch, a tag or HEAD: "
                '[{kind: "file", pointer: {path, commit[, lines]}[, note]}]) '
                "and, for the user only, `deferred`. claim "
                "takes nothing more and is refused on a claimed, closed or "
                "blocked ticket. release takes a `note`. close takes `word` "
                '("done", "out of scope", "abandoned"), optional `detail` and '
                "`cites` (determination ids or findings paths); a done close "
                "of a question or research ticket must cite. note takes "
                "`text`. amend_ticket takes `text` and/or `blockers`, optional "
                "`reason`. defer (user only) marks a work ticket deferred. "
                "open_effort, close_effort and set_goal are the user's; "
                "open_effort and set_goal take `goal`, and close_effort is "
                "refused while a ticket of the effort is open. amend_effort "
                "takes `fog` and/or `note`. determine writes a determination: "
                "`decider` (model or tool; a user's or a gate's is not taken "
                "here), `question`, `answer`, `summary` (the pointer row's "
                "gist), optional `subject` ({kind, value[, file]}, kind one of "
                "requirement_tag, file_symbol, plugin_topic), "
                "`alternatives`, `rationale`, `open_discrepancy`, `citations` "
                "([{kind, pointer[, note]}]; a tool determination cites a "
                "journal_row or preserved_output), `ai_output` (the text the "
                "model produced, kept in the home's store and cited), `gaps` "
                "(one question ticket each) and `supersedes` (heads of this "
                "home it supersedes). A determination citing an AI output "
                "carries the five certification checks b1-b5: each a "
                "certification_check citation whose pointer is {check, result, "
                "runner, access, method, pointer[, missing, anomaly, diagnosis, "
                "names]}, `pointer` one {kind, pointer} citation it rests on; "
                "b1 and b5 are run by a tool only, b4 by the user only, and a "
                "check given no outcome reads `not verified: not run at "
                "settling`. withdraw takes `determination_id` and optional "
                "`reason`, and reopens or opens its question ticket; correct "
                "takes `determination_id` and the new `subject`; attach takes "
                "`determination_id` and `citations`, appended as late evidence "
                "such as a check's later outcome."
            ),
        ] = None,
        event_type: Annotated[
            str | None,
            Field(
                description='For action="append_journal": the event type '
                '(e.g. "decision", "error", "progress").'
            ),
        ] = None,
        last_n: Annotated[
            int,
            Field(
                description='For action="get_journal": the number of recent '
                "entries to return (default 20)."
            ),
        ] = 20,
        outcome: Annotated[
            str | None,
            Field(
                description='For action="clear": why the workflow ended -- one '
                'of "completed" (an ops-skill\'s terminal gate), "abandoned" '
                '(the user chose to stop), "expired" (a later session cleared '
                'a flag silent for more than 2 h), "superseded" (replaced by '
                'a different workflow). Omitting it records "unspecified" '
                "with a warning; the clear is never refused, because a zombie "
                "flag is the worse failure. The clear writes the journal's "
                "terminal `workflow_ended` event itself."
            ),
        ] = None,
        detail: Annotated[
            str | None,
            Field(
                description='For action="clear": optional free text beside '
                "the closed outcome, truncated at 500 characters, never "
                "parsed."
            ),
        ] = None,
        effort_id: Annotated[
            str | None,
            Field(
                description='For action="standing" or "dossier": narrow to this '
                "effort of the home (its goal, fog and out-of-scope list, its "
                "tickets, and the answers its question tickets' closes cite)."
            ),
        ] = None,
        subject_prefix: Annotated[
            str | None,
            Field(
                description='For action="dossier": narrow to the subjects whose '
                "value starts with this text, e.g. a requirement tag's prefix."
            ),
        ] = None,
        limit: Annotated[
            int | None,
            Field(
                description='For action="standing": the most lines each section '
                "shows. The report always says how many lines it left out of "
                "which section; without it, every line is shown."
            ),
        ] = None,
    ) -> dict:
        """Manages workflow state files for multi-session build tracking.

        Responses are trimmed to novel information only (no echo of input
        parameters). Success paths return ``{"success": True, ...}``; failures
        say what refused the call.

        Actions:
        - set — start a workflow (workflow, phase, protocol)
        - get — the active flag
        - clear — end it with an ``outcome``
        - get_build / set_build — the build-state dict; set_build keeps the
          hand-kept blocks a state leaves out and refuses a change to one
        - append_journal — one event
        - get_journal — the last N entries
        - record — one act on the home's tickets or efforts (``act``)
        - standing — the Standing report: what is still undecided, what is
          still to do, and who decided the rest, with counts per section
        - dossier — the Derivation dossier: the home's determinations
          reproduced word for word, kept and exported; returns where

        Use set at workflow start, append_journal for progress events,
        get_journal to resume after session break.
        """
        if protocol:
            refusal = validated_identifier_or_error("protocol", protocol, _TOOL)
            if refusal is None and action in _HOME_READS:
                refusal = _names_no_home(ctx, protocol)
            if refusal is not None:
                return refusal
        if action == "set":
            return _handle_set(ctx, protocol, workflow, phase)
        elif action == "get":
            return _handle_get(ctx, protocol)
        elif action == "clear":
            return _handle_clear(ctx, protocol, outcome, detail)
        elif action == "get_build":
            return _handle_get_build(ctx, protocol)
        elif action == "set_build":
            return _handle_set_build(ctx, protocol, state)
        elif action == "append_journal":
            return _handle_append_journal(ctx, protocol, event_type, state)
        elif action == "get_journal":
            return _handle_get_journal(ctx, protocol, last_n)
        elif action == "record":
            # Imported here: the record module builds on this module's helpers.
            from ivy_lsp.mcp.tools.record import handle_record

            return handle_record(ctx, protocol, act, state)
        elif action == "standing":
            # Imported here: the report's reader builds on this module's helpers.
            from ivy_lsp.mcp.tools.standing_report import handle_standing

            return handle_standing(ctx, protocol, effort_id, limit)
        elif action == "dossier":
            # Imported here: the dossier's reader builds on this module's helpers.
            from ivy_lsp.mcp.tools.dossier import handle_dossier

            return handle_dossier(ctx, protocol, effort_id, subject_prefix)
        else:
            return invalid_argument(
                _TOOL,
                f"Unknown action '{action}'. "
                f"Valid: {', '.join(get_args(_WorkflowStateAction))}.",
            )


def _handle_set(
    ctx: Any,
    protocol: str | None,
    workflow: str | None,
    phase: str | None,
) -> dict:
    if not workflow:
        return invalid_argument(_TOOL, "action='set' requires 'workflow' parameter.")
    if not phase:
        return invalid_argument(_TOOL, "action='set' requires 'phase' parameter.")

    protocol_dir, refusal = _write_destination(ctx, protocol)
    if refusal is not None:
        return refusal
    assert protocol_dir is not None

    state_path = _ensure_state_dir(protocol_dir)

    prev_state = _read_active_state(state_path)
    previous_phase = prev_state.get("phase") if prev_state else None
    warnings: list[str] = []

    # A set of a DIFFERENT workflow over a live flag ends the old one (journal
    # map ticket 01, ruling 3: `superseded`), recorded BEFORE the new flag
    # replaces it. A set naming the same workflow is an update, not an end.
    if (
        prev_state
        and prev_state.get("workflow")
        and prev_state.get("workflow") != workflow
    ):
        ended = _workflow_ended_entry(
            prev_state,
            "superseded",
            f"replaced by {workflow} ({phase})",
            warnings,
        )
        _append_journal_entries(state_path, [ended], warnings)
        previous_phase = None  # the phase belonged to the workflow just ended

    started = datetime.now(timezone.utc).isoformat()
    data: dict[str, Any] = {
        "workflow": workflow,
        "phase": phase,
        "started": started,
        # Mirrors hooks/scripts/lib/workflow_state/active.py (panther-ivy-plugin):
        # is_workflow_stale reads last_activity first. _handle_set already
        # re-stamps `started` on every set call, not just on a phase change
        # (the previous_phase != phase check below gates only the journal's
        # phase_transition entry), so reuse that value rather than a second
        # now() call -- every set call through this tool refreshes
        # last_activity as a side effect.
        "last_activity": started,
    }

    filepath = os.path.join(state_path, _ACTIVE_WORKFLOW_FILE)
    _dump_yaml_atomic(filepath, data)

    phase_transition: dict[str, str] | None = None
    journal_event_ids: list[str] = []
    if workflow not in _KNOWN_WORKFLOWS:
        warnings.append(
            f"[ivy-workflow] '{workflow}' is not a known workflow "
            f"({', '.join(sorted(_KNOWN_WORKFLOWS))}); the state was written, but "
            "PROJECT.md renders mode: idle for an unknown name, so warm-resume "
            "will not offer to resume it"
        )
    if previous_phase and previous_phase != phase:
        phase_transition = {"from": previous_phase, "to": phase}
        # One critical section over read-modify-write: the plugin's hook
        # processes append to this same file, and flock only serialises
        # writers that both take it.
        transition_entry = {
            "ts": started,
            "type": "phase_transition",
            "workflow": workflow,
            "phase": phase,
            "payload": phase_transition,
            # event_id: see _handle_append_journal's comment below.
            "event_id": uuid4().hex[:12],
            "session_id": None,
        }
        with journal_lock(_journal_file(state_path)):
            _append_or_quarantine(state_path, [transition_entry], warnings)
        journal_event_ids.append(transition_entry["event_id"])

    logger.info("Workflow state set: %s/%s in %s", workflow, phase, protocol_dir)
    result: dict = {
        "success": True,
        "protocol_dir": protocol_dir,
        "started": started,
        "phase_transition": phase_transition,
        # Only the rows this caller's own workflow produced; the `superseded`
        # row (if any) ended a workflow that may be a peer's and is not listed.
        "journal_event_ids": journal_event_ids,
    }
    if warnings:
        result["warnings"] = warnings
    return result


def _handle_get(ctx: Any, protocol: str | None) -> dict:
    protocol_dir = _resolve_protocol_dir(ctx, protocol)
    if protocol_dir is None:
        return {
            "success": True,
            "active": False,
            "workflow": None,
            "phase": None,
            "message": "No protocol directory resolved.",
        }
    refusal = _unreadable_home(protocol_dir, protocol or os.path.basename(protocol_dir))
    if refusal is not None:
        return refusal

    filepath = os.path.join(_state_dir(protocol_dir), _ACTIVE_WORKFLOW_FILE)
    if not os.path.exists(filepath):
        return {
            "success": True,
            "active": False,
            "workflow": None,
            "phase": None,
            "protocol_dir": protocol_dir,
        }

    try:
        with open(filepath, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except UNREADABLE_YAML_ERRORS:
        data = {}
    if not isinstance(data, dict):
        data = {}

    return {
        "success": True,
        "active": bool(data.get("workflow")),
        "protocol_dir": protocol_dir,
        **data,
    }


def _handle_clear(
    ctx: Any,
    protocol: str | None,
    outcome: str | None = None,
    detail: str | None = None,
) -> dict:
    """End the active workflow: record ``workflow_ended``, then delete the flag.

    Mirrors the plugin's ``clear_active_workflow``. The event is written FIRST:
    a crash between the two steps leaves a flag with a recorded end -- visible,
    and the next clear records a second end -- rather than a deleted flag with
    no record at all. A clear with no active workflow records nothing.
    """
    protocol_dir, refusal = _write_destination(ctx, protocol)
    if refusal is not None:
        return refusal
    assert protocol_dir is not None

    state_path = _ensure_state_dir(protocol_dir)
    warnings: list[str] = []
    active = _read_active_state(state_path)
    ended = False
    journal_event_ids: list[str] = []
    if active and active.get("workflow"):
        entry = _workflow_ended_entry(active, outcome, detail, warnings)
        _append_journal_entries(state_path, [entry], warnings)
        ended = True
        journal_event_ids.append(entry["event_id"])

    filepath = os.path.join(state_path, _ACTIVE_WORKFLOW_FILE)
    try:
        os.unlink(filepath)
    except FileNotFoundError:
        pass

    logger.info("Workflow state cleared in %s (ended=%s)", protocol_dir, ended)
    result: dict[str, Any] = {
        "success": True,
        "protocol_dir": protocol_dir,
        "ended": ended,
        "journal_event_ids": journal_event_ids,
    }
    if warnings:
        result["warnings"] = warnings
    return result


def _handle_get_build(ctx: Any, protocol: str | None) -> dict:
    protocol_dir = _resolve_protocol_dir(ctx, protocol)
    if protocol_dir is None:
        return {
            "success": True,
            "has_build": False,
            "state": None,
            "message": "No protocol directory resolved.",
        }
    refusal = _unreadable_home(protocol_dir, protocol or os.path.basename(protocol_dir))
    if refusal is not None:
        return refusal

    filepath = os.path.join(_state_dir(protocol_dir), _BUILD_STATE_FILE)
    if not os.path.exists(filepath):
        return {
            "success": True,
            "has_build": False,
            "state": None,
            "protocol_dir": protocol_dir,
        }

    try:
        with open(filepath, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except UNREADABLE_YAML_ERRORS:
        data = None

    return {
        "success": True,
        "has_build": data is not None,
        "state": data,
        "protocol_dir": protocol_dir,
    }


def _keep_hand_kept_blocks(
    filepath: str, state: dict
) -> tuple[dict | None, dict | None]:
    """Carry the file's hand-kept blocks into *state*, or refuse the write.

    A hand-kept block stays exactly as written. A state that leaves one out
    keeps the block on disk; a state that changes one, or names one the file
    never had, is refused.

    Args:
        filepath: The home's ``build-state.yaml``; it need not exist.
        state: The build state the caller asked to write.

    Returns:
        ``(merged, None)`` when the write may go ahead, else ``(None, refusal)``.
        A file that cannot be read, or a link that leads nowhere in its place,
        cannot say which blocks it holds, so it is never written over.
    """
    try:
        with open(filepath, encoding="utf-8") as f:
            on_disk = yaml.safe_load(f)
    except FileNotFoundError:
        if _leads_nowhere(filepath):
            return None, error_response(
                f"set_build refuses to write over {_BUILD_STATE_FILE}: {filepath} is "
                "a link that leads nowhere, so the hand-kept blocks behind it would "
                "be lost. Repair or remove the link. Nothing was written."
            )
        on_disk = None
    except UNREADABLE_YAML_ERRORS as exc:
        reason = " ".join(unreadable_yaml_reason(exc).split())
        return None, error_response(
            f"set_build refuses to write over {_BUILD_STATE_FILE}: it cannot be "
            f"read ({reason}), so the hand-kept blocks it may hold would be lost. "
            "Repair the file by hand. Nothing was written."
        )
    if on_disk is None:
        on_disk = {}
    if not isinstance(on_disk, dict):
        return None, error_response(
            f"set_build refuses to write over {_BUILD_STATE_FILE}: its top level "
            f"is a {type(on_disk).__name__}, not a mapping, so the hand-kept "
            "blocks it may hold would be lost. Repair the file by hand. Nothing "
            "was written."
        )

    merged = dict(state)
    offending = []
    for key in _HAND_KEPT_BUILD_KEYS:
        if key not in state:
            if key in on_disk:
                merged[key] = on_disk[key]
        elif key not in on_disk or state[key] != on_disk[key]:
            offending.append(key)
    if offending:
        names = ", ".join(f"`{key}`" for key in offending)
        noun = "block" if len(offending) == 1 else "blocks"
        return None, invalid_argument(
            _TOOL,
            f"set_build refuses a change to the hand-kept {names} {noun}: a "
            "hand-kept block stays exactly as written, and a build state without "
            "one never gains it. Leave the key out of `state` to keep what is on "
            "disk. Nothing was written.",
        )
    return merged, None


def _handle_set_build(
    ctx: Any, protocol: str | None, state_json: str | dict | None
) -> dict:
    if not state_json:
        return invalid_argument(
            _TOOL, "action='set_build' requires 'state' parameter (JSON string)."
        )

    if isinstance(state_json, dict):
        state_dict = state_json
    else:
        try:
            state_dict = json.loads(state_json)
        except (json.JSONDecodeError, TypeError) as exc:
            return invalid_argument(_TOOL, f"Invalid JSON in 'state' parameter: {exc}")
        if not isinstance(state_dict, dict):
            return invalid_argument(_TOOL, "'state' must be a JSON object.")

    protocol_dir, refusal = _write_destination(ctx, protocol)
    if refusal is not None:
        return refusal
    assert protocol_dir is not None

    # Checked before the state directory is made, so a refused write leaves a
    # home that had none without one.
    filepath = os.path.join(_state_dir(protocol_dir), _BUILD_STATE_FILE)
    merged, refusal = _keep_hand_kept_blocks(filepath, state_dict)
    if refusal is not None:
        return refusal
    assert merged is not None

    _ensure_state_dir(protocol_dir)
    _dump_yaml_atomic(filepath, merged)

    logger.info("Build state written in %s", protocol_dir)
    return {
        "success": True,
        "protocol_dir": protocol_dir,
    }


def _handle_append_journal(
    ctx: Any,
    protocol: str | None,
    event_type: str | None,
    payload_json: str | dict | None,
) -> dict:
    if not event_type:
        return invalid_argument(
            _TOOL, "action='append_journal' requires 'event_type' parameter."
        )
    if event_type not in _VALID_EVENT_TYPES:
        return invalid_argument(
            _TOOL,
            f"Invalid event_type '{event_type}'. "
            f"Valid: {', '.join(sorted(_VALID_EVENT_TYPES))}.",
        )

    payload: dict = {}
    if payload_json:
        if isinstance(payload_json, dict):
            payload = payload_json
        else:
            try:
                payload = json.loads(payload_json)
            except (json.JSONDecodeError, TypeError) as exc:
                return invalid_argument(
                    _TOOL, f"Invalid JSON in 'state' parameter (event payload): {exc}"
                )
            if not isinstance(payload, dict):
                return invalid_argument(
                    _TOOL, "'state' parameter (event payload) must be a JSON object."
                )

    # Shape validation: presence, not truthiness. Contract §3 declares
    # session_start.resumed_from as "(str or null)" — a truthiness test
    # (`not payload.get(f)`) would false-warn on it. Known blind spot: a
    # required field that is present but empty (e.g. artifact="") is not
    # caught.
    #
    # Known type missing a required field warns and still writes; it is
    # never converted into an error_response — dropping a real event
    # costs more diagnostically than a flagged incomplete one.
    schema = _EVENT_PAYLOAD_SCHEMA.get(event_type, {})
    missing = [f for f in schema.get("required", ()) if f not in payload]
    warnings: list[str] = []
    if missing:
        warnings.append(
            f"{event_type} payload missing required {', '.join(missing)} "
            "(journaling-contract.md §3)"
        )

    # Undocumented-key check, layered onto the same warning collection point.
    # `_OPEN_PAYLOAD_TYPES` exempts events whose payload is deliberately
    # open-ended ad-hoc evidence rather than a closed field list; every
    # other known type is closed and an extra key is a drift signal exactly
    # like a missing required one -- same warn-and-write treatment, never a
    # dropped entry.
    #
    # No `allowed and` guard: a closed event type registered with an empty
    # required/optional schema (never happens today -- every registered
    # closed type has at least one required field, per journaling-contract.md
    # §3 -- but nothing prevents it) must still flag every payload key as
    # undocumented, not silently exempt itself because `allowed` is falsy.
    allowed = set(schema.get("required", ())) | set(schema.get("optional", ()))
    if event_type not in _OPEN_PAYLOAD_TYPES:
        extra = sorted(set(payload) - allowed)
        if extra:
            warnings.append(
                f"{event_type} payload has undocumented {', '.join(extra)} "
                "(journaling-contract.md §3)"
            )

    # Closed vocabularies and free-text caps (journal map ticket 07): an
    # out-of-vocabulary value is a drift signal exactly like an undocumented
    # key and gets the same warn-and-write treatment; capped text is truncated
    # with a marker, never dropped.
    payload = _validate_payload_values(event_type, payload, warnings)

    protocol_dir, refusal = _write_destination(ctx, protocol)
    if refusal is not None:
        return refusal
    assert protocol_dir is not None

    state_path = _ensure_state_dir(protocol_dir)

    entry = _journal_entry(state_path, event_type, payload)
    journal_size, rotated = _append_journal_entries(state_path, [entry], warnings)

    logger.info("Journal event appended: %s in %s", event_type, protocol_dir)
    result: dict[str, Any] = {
        "success": True,
        "protocol_dir": protocol_dir,
        "ts": entry["ts"],
        "event_id": entry["event_id"],
        "journal_event_ids": [entry["event_id"]],
        "journal_size": journal_size,
        "rotated": rotated,
    }
    if warnings:
        result["warnings"] = warnings
    return result


def _journal_entry(state_path: str, event_type: str, payload: dict) -> dict:
    """Build one journal envelope, its workflow and phase read from the active flag."""
    active = _read_active_state(state_path)
    # event_id mirrors hooks/scripts/lib/workflow_state/schema.py::new_event_id.
    # Deliberately duplicated rather than shared: separate packages, separate
    # processes. Cross-repo agreement is enforced by the plugin's
    # tests/test_event_types_parity.py envelope check.
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "type": event_type,
        "workflow": active.get("workflow") if active else None,
        "phase": active.get("phase") if active else None,
        "payload": payload,
        "event_id": uuid4().hex[:12],
        # Written null: the engine has no session identity. The plugin's
        # PostToolUse hook `record/journal-stamp.py` stamps this row under
        # journal_lock, keyed by the event_id the writer returns (journal map 02).
        "session_id": None,
    }


def _append_journal_entries(
    state_path: str, new_entries: list[dict], warnings: list[str]
) -> tuple[int, bool]:
    """Append complete journal envelopes under one lock; return (size, rotated).

    One critical section spans read, write and rotate: a plugin hook
    appending between the read and the write would be silently dropped, and
    one landing mid-rotation would be archived and truncated in one step.
    ``journal_lock`` is not re-entrant, so ``_rotate_journal`` must not take it.

    Args:
        state_path: The protocol's ``.panther-ivy`` directory.
        new_entries: Envelopes with ``ts``, ``type``, ``workflow``, ``phase``,
            ``payload`` and ``event_id`` already set.
        warnings: Collector for quarantine and rotation warnings.

    Returns:
        The journal size after the write (post-rotation when it ran) and
        whether rotation ran.
    """
    rotated = False
    with journal_lock(_journal_file(state_path)):
        entries = _append_or_quarantine(state_path, new_entries, warnings)
        journal_size = len(entries)
        if journal_size > _JOURNAL_ROWS_KEPT:
            rotated = _rotate_journal(state_path, entries, warnings)
            if rotated:
                journal_size -= journal_size // 2
    return journal_size, rotated


def _not_held(archive: list[dict], rows: list[dict]) -> list[dict]:
    """The *rows* that *archive* does not hold yet, in their order.

    A row is known by its ``event_id``, and one without an id, or with an empty one, is
    compared whole. The rows are compared with the archive only, never with each other:
    one with the id of an archived row, or with no id and equal to one, is taken for
    that row. A row can be any value: a journal edited by hand can hold one that is not
    a mapping.
    """

    def row_id(row: object) -> str | None:
        event_id = row.get("event_id") if isinstance(row, dict) else None
        return event_id if event_id and isinstance(event_id, str) else None

    held = {row_id(row) for row in archive}
    return [
        row
        for row in rows
        if (row not in archive if row_id(row) is None else row_id(row) not in held)
    ]


def _journal_write_failed_since(entries: list[dict], written: float) -> bool:
    """Whether an archive written at *written* may hold rows of the journal still.

    A rotation runs once the journal holds a row past ``_JOURNAL_ROWS_KEPT``, and it
    takes the older half out. So a row that far in the journal is, as a rule, younger
    than every archive, but not after a rotation that wrote its archive and could not
    write the journal. A row whose ``ts`` cannot be read counts as older, and so does
    one written less than a second after the archive: a file system may keep whole
    seconds only. In doubt the answer is yes: that costs a read, never a row.
    """
    row = entries[min(_JOURNAL_ROWS_KEPT, len(entries) - 1)]
    try:
        at = datetime.fromisoformat(str(row["ts"]))
    except (KeyError, TypeError, ValueError):
        return True
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    return at.timestamp() < written + 1


def _held_by_earlier_archives(
    archive_path: str, entries: list[dict], warnings: list[str]
) -> list[dict]:
    """The rows of the earlier days' archives that may hold rows of *entries* still.

    An archive is read only where a failed rotation is possible. One that cannot be
    read is passed over with a warning: its rows may be archived twice.
    """
    folder, today = os.path.split(archive_path)
    held: list[dict] = []
    try:
        names = sorted(n for n in os.listdir(folder) if n.endswith(".yaml"))
    except FileNotFoundError:
        return held
    except OSError as exc:
        message = f"earlier archives not compared: {exc}"
        logger.warning("[ivy-journal] %s", message)
        warnings.append(f"[ivy-journal] {message}")
        return held
    for name in names:
        path = os.path.join(folder, name)
        try:
            if name < today and _journal_write_failed_since(
                entries, os.stat(path).st_mtime
            ):
                held += _load_entries(path)
        except (OSError, JournalUnreadableError) as exc:
            message = f"earlier archive {name} not compared: {exc}"
            logger.warning("[ivy-journal] %s", message)
            warnings.append(f"[ivy-journal] {message}")
    return held


def _rotate_journal(state_path: str, entries: list[dict], warnings: list[str]) -> bool:
    """Archive oldest half of journal entries; return whether rotation ran.

    A write that fails after the archive was written leaves the older half in both
    files. The next rotation, on that day or a later one, adds only the rows that no
    such archive holds yet.

    Callers must already hold ``journal_lock``. This function deliberately
    does NOT take it: ``flock`` on a second descriptor from the same process
    blocks on the first, so locking here would self-deadlock its only caller,
    ``_append_journal_entries``.
    """
    split_at = len(entries) // 2
    archive_entries = entries[:split_at]
    keep_entries = entries[split_at:]

    archive_name = datetime.now(timezone.utc).strftime("%Y-%m-%d") + ".yaml"
    archive_path = os.path.join(state_path, _JOURNAL_ARCHIVE_DIR, archive_name)

    try:
        existing = _load_entries(archive_path)
    except JournalUnreadableError as exc:
        # Rotation is maintenance, not a write path: an unreadable archive is
        # left exactly as it is rather than overwritten by the half being
        # rotated out.
        message = f"skipping rotation: {exc}"
        logger.warning("[ivy-journal] %s", message)
        warnings.append(f"[ivy-journal] {message}")
        return False

    # Archive first, truncate second, both atomically. A crash between the
    # two leaves the archived half present in both files -- visible and
    # recoverable by hand rather than lost, and the next rotation leaves
    # out the rows that archive holds. The kept half is dumped before
    # either, so that one that nests too deep leaves both files as they were.
    try:
        kept = yaml.safe_dump(keep_entries, default_flow_style=False)
        earlier = _held_by_earlier_archives(archive_path, entries, warnings)
        fresh = _not_held(earlier + existing, archive_entries)
        if fresh:
            _dump_yaml_atomic(archive_path, existing + fresh)
        write_atomic(_journal_file(state_path), kept)
    except RecursionError as exc:
        message = (
            f"skipping rotation: the journal at {_journal_file(state_path)} or its "
            f"archive {archive_name} nests too deep to be written back: {exc}"
        )
        logger.warning("[ivy-journal] %s", message)
        warnings.append(f"[ivy-journal] {message}")
        return False
    return True


def _handle_get_journal(
    ctx: Any,
    protocol: str | None,
    last_n: int = 20,
) -> dict:
    refusal = least_or_error("last_n", last_n, _TOOL, 1)
    if refusal is not None:
        return refusal
    protocol_dir = _resolve_protocol_dir(ctx, protocol)
    if protocol_dir is None:
        return {
            "success": True,
            "entries": [],
            "message": "No protocol directory resolved.",
        }
    refusal = _unreadable_home(protocol_dir, protocol or os.path.basename(protocol_dir))
    if refusal is not None:
        return refusal

    try:
        entries = _read_journal(_state_dir(protocol_dir))
    except JournalUnreadableError as exc:
        # A read must not quarantine: leave the bytes for the next write to
        # preserve, and say so instead of reporting an empty history.
        return error_response(str(exc))
    result_entries = entries[-last_n:] if last_n < len(entries) else entries
    return {
        "success": True,
        "entries": result_entries,
        "count": len(result_entries),
        "total": len(entries),
        "protocol_dir": protocol_dir,
    }
