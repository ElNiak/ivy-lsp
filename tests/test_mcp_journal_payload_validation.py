"""Tests for MCP-side journal payload shape validation.

Phase 1 of the parity work added ``_EVENT_PAYLOAD_SCHEMA``-driven shape
validation on the hook write path (plugin repo). This file pins the mirror
mechanism on the MCP write path: ``ivy_workflow_state(action="append_journal")``
in ``ivy_lsp/mcp/tools/workflow_state.py``.

Kept separate from ``test_tool_workflow_state.py`` (which locks the general
trimmed-response shape of every ``ivy_workflow_state`` action) because this
file is scoped to one concern -- payload shape validation semantics -- and
grows independently of the broader response-shape contract.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))


@dataclass
class MockToolContext:
    """Minimal ToolContext stand-in, mirroring test_tool_workflow_state.py."""

    root: str
    active_workspace: Any = None
    workspace_groups: dict = field(default_factory=dict)
    include_resolver: Any = field(default_factory=MagicMock)

    def build_context_metadata(self) -> dict:
        """Minimal mock matching ToolContext.build_context_metadata()."""
        ctx: dict = {}
        ws = self.active_workspace
        if ws is None or not getattr(ws, "active_group", None):
            return ctx
        ctx["workspace"] = ws.active_group
        ctx["layers"] = sorted(ws.active_layers)
        ctx["set_by"] = getattr(ws, "set_by", "unknown")
        return ctx


def _make_ctx_with_protocol(tmp_path: Path, protocol: str) -> MockToolContext:
    """Create a context with a protocol-testing/<protocol>/ directory."""
    proto_dir = tmp_path / "protocol-testing" / protocol
    proto_dir.mkdir(parents=True)
    return MockToolContext(root=str(tmp_path))


def _register_and_capture(ctx: MockToolContext):
    """Register the workflow-state tool set and return the captured callable."""
    from ivy_lsp.mcp.tools.workflow_state import register_workflow_state_tools

    mcp = MagicMock()
    tool_fn = None

    def capture_tool():
        def decorator(fn):
            nonlocal tool_fn
            tool_fn = fn
            return fn

        return decorator

    mcp.tool = capture_tool
    register_workflow_state_tools(mcp, ctx)
    assert tool_fn is not None
    return tool_fn


@pytest.fixture
def workflow_tool(tmp_path):
    """Registered ivy_workflow_state tool bound to a bgp protocol dir."""
    ctx = _make_ctx_with_protocol(tmp_path, "bgp")
    tool_fn = _register_and_capture(ctx)
    return tool_fn, ctx, tmp_path


@pytest.mark.asyncio
async def test_conforming_payload_writes_with_no_warning(workflow_tool):
    """A payload satisfying every required field writes and carries no warning."""
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="phase_transition",
        state=json.dumps({"from": "init", "to": "compile"}),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" not in result

    journal_file = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "workflow-journal.yaml"
    )
    assert journal_file.exists()


def _journal_payloads(tmp_path: Path) -> list[dict]:
    """Read the bgp journal back from disk and return each entry's payload."""
    journal_file = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "workflow-journal.yaml"
    )
    return [entry["payload"] for entry in yaml.safe_load(journal_file.read_text())]


@pytest.mark.asyncio
async def test_out_of_vocabulary_value_warns_and_still_writes(workflow_tool):
    """gate_verdict.verdict='SOUND' warns and is written as given.

    Journal map ticket 07 ruling 2: an out-of-vocabulary value gets the
    missing-required-key treatment -- warned, never dropped. The upper-case
    SOUND is the real archived drift: eight rows carry it from the
    orchestrator's fallback path while record/return-shape.py lower-cases,
    and until this check the engine could not tell the two apart.
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="gate_verdict",
        state=json.dumps({"gate": "g2", "verdict": "SOUND", "vote": "2-of-3"}),
        protocol="bgp",
    )

    assert result["success"] is True
    warnings = result.get("warnings") or []
    assert any(
        "gate_verdict.verdict='SOUND'" in w and "closed" in w for w in warnings
    ), warnings
    assert _journal_payloads(tmp_path)[-1]["verdict"] == "SOUND"


@pytest.mark.asyncio
async def test_a_member_value_does_not_warn(workflow_tool):
    """The lower-case verdict the hook writer produces passes silently."""
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="gate_verdict",
        state=json.dumps({"gate": "g2", "verdict": "sound", "vote": "2-of-3"}),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" not in result


@pytest.mark.asyncio
async def test_detail_over_the_cap_is_truncated_with_a_marker(workflow_tool):
    """workflow_ended.detail past its cap is cut on write, with a visible marker.

    Ticket 07 ruling 3: truncate, never drop. Read back from DISK rather than
    from the response: the property under test is that _handle_append_journal
    writes the dict _validate_payload_values returns, not the caller's.
    """
    from ivy_lsp.mcp.tools.workflow_state import _FREE_TEXT_LIMITS, _TRUNCATION_MARKER

    tool_fn, ctx, tmp_path = workflow_tool
    limit = _FREE_TEXT_LIMITS["workflow_ended"]["detail"]

    result = await tool_fn(
        action="append_journal",
        event_type="workflow_ended",
        state=json.dumps(
            {
                "outcome": "abandoned",
                "workflow": "refine",
                "last_phase": "compile",
                "detail": "x" * (limit + 250),
            }
        ),
        protocol="bgp",
    )

    assert result["success"] is True
    written = _journal_payloads(tmp_path)[-1]["detail"]
    assert len(written) == limit
    assert written.endswith(_TRUNCATION_MARKER)


@pytest.mark.asyncio
async def test_known_type_missing_required_field_warns_and_still_writes(
    workflow_tool,
):
    """phase_transition without 'to' still writes, with a warning naming it."""
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="phase_transition",
        state=json.dumps({"from": "init"}),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" in result
    assert any(
        "phase_transition payload missing required to" in w for w in result["warnings"]
    ), result["warnings"]
    assert result["journal_size"] == 1

    journal_file = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "workflow-journal.yaml"
    )
    assert journal_file.exists()


@pytest.mark.asyncio
async def test_unknown_event_type_still_rejected(workflow_tool):
    """An unknown event_type is rejected via error_response, unchanged."""
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="not_a_real_event_type",
        state=json.dumps({"anything": "goes"}),
        protocol="bgp",
    )

    assert result.get("success") is False
    assert "message" in result

    journal_file = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "workflow-journal.yaml"
    )
    assert not journal_file.exists()


@pytest.mark.asyncio
async def test_presence_not_truthiness_null_value_does_not_warn(workflow_tool):
    """session_start.resumed_from=null must not false-warn.

    Contract §3 allows a null ``resumed_from`` on a cold start. A truthiness
    check (`not payload.get(f)`) would incorrectly warn here; the check must
    be presence-based (`f not in payload`).
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="session_start",
        state=json.dumps({"resumed_from": None}),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" not in result


# Every _VALID_EVENT_TYPES member except the four open-payload evidence
# carriers (progress, gate_verdict, decision, error). Hard-coded rather than
# imported from the registry under test: importing it here would make the
# assertion tautological -- it would pass no matter what the registry says.
_CLOSED_TYPE_PAYLOADS = [
    ("session_start", {"resumed_from": None}, "bogus_extra"),
    ("turn_end", {"reason": "clean_stop"}, "bogus_extra"),
    ("phase_transition", {"from": "a", "to": "b"}, "bogus_extra"),
    ("gate_dispatched", {"gate": "g2", "trigger": "t", "artifact": "a"}, "bogus_extra"),
    (
        "workflow_ended",
        {"outcome": "completed", "workflow": "refine", "last_phase": "compile"},
        "bogus_extra",
    ),
    (
        "plan_approved",
        {"workflow": "w", "phase_before_plan": "p", "plan_file": "f"},
        "dispatch_shape",
    ),
    ("knowledge_captured", {"rule_file": "r", "summary": "s"}, "bogus_extra"),
    ("verify_result", {"status": "PASS", "isolate": "i"}, "bogus_extra"),
    ("iut_result", {"iut": "i", "verdict": "NO_VIOLATION_FOUND"}, "bogus_extra"),
    (
        "ticket_opened",
        {
            "ticket_id": "t-0123456789ab",
            "home": "bgp",
            "kind": "question",
            "effort_id": None,
            "by": "session",
        },
        "bogus_extra",
    ),
    ("ticket_claimed", {"ticket_id": "t-0123456789ab", "home": "bgp"}, "bogus_extra"),
    (
        "ticket_released",
        {
            "ticket_id": "t-0123456789ab",
            "home": "bgp",
            "by": "holder",
            "holder_session_id": "s",
        },
        "note",
    ),
    (
        "ticket_closed",
        {
            "ticket_id": "t-0123456789ab",
            "home": "bgp",
            "word": "done",
            "by": "holder",
            "cites": [],
        },
        "detail",
    ),
]


# Journal map ticket 13 (2026-09-21): `session_end` -> `turn_end`. Rows already
# on disk are a record and are read back under the current names at the read
# door (`get_journal`), never rewritten. A row of a retired type, here a
# `pending_dispatch` written under its old `reason` field, is read back exactly
# as written.
_LEGACY_ROWS = """\
- ts: '2026-09-03T00:00:00+00:00'
  type: session_end
  workflow: refine
  phase: '1'
  payload:
    reason: clean_stop
    clean: true
  event_id: aaaaaaaaaaaa
- ts: '2026-09-03T00:00:01+00:00'
  type: pending_dispatch
  workflow: refine
  phase: '1'
  payload:
    target_workflow: review
    reason: post-G0-SOUND
  event_id: bbbbbbbbbbbb
"""


@pytest.mark.asyncio
async def test_session_end_is_no_longer_a_registered_type(workflow_tool):
    """The retired name is refused on write; the Stop hook writes `turn_end`."""
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="session_end",
        state=json.dumps({"reason": "clean_stop"}),
        protocol="bgp",
    )

    assert result["success"] is False
    assert "session_end" in result["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_type,payload",
    [
        ("pending_dispatch", {"target_workflow": "refine", "detail": "d"}),
        (
            "workflow_resumed",
            {
                "workflow": "refine",
                "phase_after_resume": "0",
                "source_pending_dispatch_event_id": "0123456789ab",
            },
        ),
    ],
)
async def test_the_retired_hand_off_pair_is_refused(workflow_tool, event_type, payload):
    """Nothing is instructed to write the pair, so neither type is registered.

    After a SOUND plan gate the orchestrator dispatches in the same turn, so no
    hand-off waits for a later turn and no consume-marker pairs with one.
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type=event_type,
        state=json.dumps(payload),
        protocol="bgp",
    )

    assert result["success"] is False
    assert event_type in result["message"]
    journal_file = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "workflow-journal.yaml"
    )
    assert not journal_file.exists()


@pytest.mark.asyncio
async def test_get_journal_reads_legacy_rows_under_their_current_names(workflow_tool):
    """Old rows: `session_end` reads as `turn_end`, a retired type as written."""
    tool_fn, ctx, tmp_path = workflow_tool
    journal_file = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "workflow-journal.yaml"
    )
    journal_file.parent.mkdir(parents=True, exist_ok=True)
    journal_file.write_text(_LEGACY_ROWS)

    result = await tool_fn(action="get_journal", protocol="bgp")

    assert result["success"] is True
    assert [e["type"] for e in result["entries"]] == ["turn_end", "pending_dispatch"]
    assert result["entries"][1]["payload"] == {
        "target_workflow": "review",
        "reason": "post-G0-SOUND",
    }
    assert result["total"] == 2
    assert journal_file.read_text() == _LEGACY_ROWS


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type,payload,extra_key", _CLOSED_TYPE_PAYLOADS)
async def test_closed_type_extra_key_warns_and_still_writes(
    workflow_tool, event_type, payload, extra_key
):
    """Every closed-payload event type enforces its key set.

    An extra key on any of these is a drift signal -- same warn-and-write
    treatment as a missing required field, never a dropped entry.
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type=event_type,
        state=json.dumps({**payload, extra_key: "unexpected"}),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" in result, f"{event_type} did not warn on extra key {extra_key!r}"
    assert any(extra_key in w for w in result["warnings"])


# The four open-payload evidence carriers: ad-hoc keys are the point, not
# drift. Hard-coded for the same anti-tautology reason as the closed list.
_OPEN_TYPE_PAYLOADS = [
    ("progress", {"detail": "did a thing"}, "kind_specific_evidence"),
    ("gate_verdict", {"gate": "g2", "verdict": "sound", "vote": "2-of-3"}, "tally"),
    ("decision", {"summary": "s", "determination_id": "d-0123456789ab"}, "rationale"),
    ("error", {"pattern": "p"}, "tools_denied"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type,payload,extra_key", _OPEN_TYPE_PAYLOADS)
async def test_open_payload_type_extra_key_is_not_flagged(
    workflow_tool, event_type, payload, extra_key
):
    """progress/gate_verdict/decision/error are open-payload evidence carriers.

    The live corpus holds ~230 undocumented-key occurrences across ~96
    distinct keys concentrated on these four event types, almost all
    legitimate one-off evidence. Warning on them would fire on most future
    writes to exactly the events people care about, training everyone to
    ignore the warning.
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type=event_type,
        state=json.dumps({**payload, extra_key: "unexpected"}),
        protocol="bgp",
    )

    assert result["success"] is True
    assert (
        "warnings" not in result
    ), f"{event_type} must not warn on ad-hoc evidence key {extra_key!r}"


@pytest.mark.asyncio
async def test_gate_dispatched_heredoc_artifact_is_nulled_with_a_warning(
    workflow_tool,
):
    """Ticket 15 (from 04): a heredoc `artifact` is nulled, with a warning.

    `gate_dispatched.artifact` is a filesystem path to the one thing the gate
    judged, never free text. A value with a newline fails the shape rule in `_FIELD_SHAPES`: it is
    moved into a warning and the row is written with `artifact: null` --
    warn-and-write, like the enums, so the gate is still recorded. Five
    archived G0b rows hold whole shell heredocs here; this is the door they
    came in by. Read back from DISK: the property is what was written.
    """
    tool_fn, ctx, tmp_path = workflow_tool
    heredoc = "cat <<'EOF' > x.py\nprint(1)\nEOF"

    result = await tool_fn(
        action="append_journal",
        event_type="gate_dispatched",
        state=json.dumps({"gate": "g0b", "trigger": "t", "artifact": heredoc}),
        protocol="bgp",
    )

    assert result["success"] is True
    warnings = result.get("warnings") or []
    assert any(
        "gate_dispatched.artifact is not path-shaped" in w and "null" in w
        for w in warnings
    ), warnings
    written = _journal_payloads(tmp_path)[-1]
    assert written["artifact"] is None
    assert written["gate"] == "g0b"


@pytest.mark.asyncio
async def test_gate_dispatched_artifact_length_cap_is_the_edge(workflow_tool):
    """At the cap the path is written as given; one over, it is nulled."""
    from ivy_lsp.mcp.tools.workflow_state import _FIELD_SHAPES

    tool_fn, ctx, tmp_path = workflow_tool
    limit = _FIELD_SHAPES["gate_dispatched"]["artifact"]

    at_cap = await tool_fn(
        action="append_journal",
        event_type="gate_dispatched",
        state=json.dumps({"gate": "g2", "trigger": "t", "artifact": "p" * limit}),
        protocol="bgp",
    )
    assert "warnings" not in at_cap
    assert _journal_payloads(tmp_path)[-1]["artifact"] == "p" * limit

    over = await tool_fn(
        action="append_journal",
        event_type="gate_dispatched",
        state=json.dumps({"gate": "g2", "trigger": "t", "artifact": "p" * (limit + 1)}),
        protocol="bgp",
    )
    assert any("over the" in w for w in over.get("warnings") or []), over
    assert _journal_payloads(tmp_path)[-1]["artifact"] is None


@pytest.mark.asyncio
async def test_gate_dispatched_methodology_is_a_closed_vocabulary(workflow_tool):
    """04's ruling 4: `methodology` stays, closed to {nct, nact, nsct}.

    A member passes silently; anything else warns and is written as given.
    The hook writers omit the key when they have no value, so `null` is no
    longer a shape any plugin writer can produce.
    """
    tool_fn, ctx, tmp_path = workflow_tool

    member = await tool_fn(
        action="append_journal",
        event_type="gate_dispatched",
        state=json.dumps(
            {"gate": "g2", "trigger": "t", "artifact": "a.ivy", "methodology": "nct"}
        ),
        protocol="bgp",
    )
    assert "warnings" not in member

    stranger = await tool_fn(
        action="append_journal",
        event_type="gate_dispatched",
        state=json.dumps(
            {
                "gate": "g2",
                "trigger": "t",
                "artifact": "a.ivy",
                "methodology": "banana",
            }
        ),
        protocol="bgp",
    )
    warnings = stranger.get("warnings") or []
    assert any(
        "gate_dispatched.methodology='banana'" in w and "closed" in w for w in warnings
    ), warnings
    assert _journal_payloads(tmp_path)[-1]["methodology"] == "banana"


@pytest.mark.asyncio
async def test_gate_dispatched_observed_action_is_capped_free_text(workflow_tool):
    """04's ruling 3: `observed_action` is capped free text beside the artifact.

    A G0b action -- a Bash command or a file path -- is not the artifact; it
    rides beside it in `observed_action`, free text capped at 500 with the
    marker, and is a documented key (no extra-key warning).
    """
    from ivy_lsp.mcp.tools.workflow_state import _FREE_TEXT_LIMITS, _TRUNCATION_MARKER

    tool_fn, ctx, tmp_path = workflow_tool
    limit = _FREE_TEXT_LIMITS["gate_dispatched"]["observed_action"]

    result = await tool_fn(
        action="append_journal",
        event_type="gate_dispatched",
        state=json.dumps(
            {
                "gate": "g0b",
                "trigger": "t",
                "artifact": "/plans/p.md",
                "observed_action": "echo " + "x" * (limit + 100),
            }
        ),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" not in result
    written = _journal_payloads(tmp_path)[-1]
    assert written["artifact"] == "/plans/p.md"
    assert len(written["observed_action"]) == limit
    assert written["observed_action"].endswith(_TRUNCATION_MARKER)


@pytest.mark.asyncio
async def test_gate_dispatched_preserved_output_is_a_documented_key(workflow_tool):
    """A G4 or G5 dispatch carries the judged run's preserved output.

    The gate's determination cites the tool output the critics judged, and the
    dispatch row is where it is found; the pointer or the reason it is absent
    is written as given, with no extra-key warning.
    """
    tool_fn, _ctx, tmp_path = workflow_tool
    pointer = {
        "digest": "ab" * 32,
        "size": 7,
        "sub_kind": "tool_output",
        "protocol": "bgp",
    }

    result = await tool_fn(
        action="append_journal",
        event_type="gate_dispatched",
        state=json.dumps(
            {
                "gate": "g4",
                "trigger": "t",
                "artifact": "bgp/bgp_test.ivy",
                "preserved_output": pointer,
            }
        ),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" not in result
    assert _journal_payloads(tmp_path)[-1]["preserved_output"] == pointer


@pytest.mark.asyncio
async def test_gate_dispatched_layer_is_an_extra_key_now(workflow_tool):
    """A build's blueprint is work tickets, so no gate row names a layer.

    A writer that still sends ``layer`` is drift, flagged the closed-type
    way: warned, and the row is written.
    """
    tool_fn, _ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="gate_dispatched",
        state=json.dumps(
            {
                "gate": "g2",
                "trigger": "t",
                "artifact": "bgp/bgp_fsm.ivy",
                "layer": "bgp_fsm",
            }
        ),
        protocol="bgp",
    )

    assert result["success"] is True
    assert any("layer" in w for w in result.get("warnings", [])), result
    assert _journal_payloads(tmp_path)[-1]["layer"] == "bgp_fsm"


@pytest.mark.asyncio
async def test_gate_dispatched_g6_batch_fields_are_documented(workflow_tool):
    """Hook-review ticket 33, the user's ruling 1 at landing (2026-09-22).

    The plugin's Stop hook records G6 at the turn end as
    ``gate_dispatched{g6, candidate_count, since_ts, turn_end_ts}``: the batch
    size and the bounds that rebuild it. The three are registered optional
    fields on both surfaces, so a row carrying them draws no extra-key warning.
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="gate_dispatched",
        state=json.dumps(
            {
                "gate": "g6",
                "trigger": "record/turn-end.py",
                "artifact": None,
                "candidate_count": 3,
                "since_ts": "2026-09-22T10:00:00+00:00",
                "turn_end_ts": "2026-09-22T11:00:00+00:00",
            }
        ),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" not in result, result.get("warnings")
    written = _journal_payloads(tmp_path)[-1]
    assert written["candidate_count"] == 3
    assert written["turn_end_ts"] == "2026-09-22T11:00:00+00:00"


def test_closed_and_open_types_cover_the_full_registry() -> None:
    """Every _VALID_EVENT_TYPES member is either closed-tested or open-exempt.

    Mirrors the plugin's guard in tests/test_journal_schema_validation.py for
    journaling-contract.md §3's "adding a new event type" checklist: a type
    added to the registry without being routed to either
    `_CLOSED_TYPE_PAYLOADS` (closed, key-set enforced above) or the real
    `_OPEN_PAYLOAD_TYPES` registry constant (deliberately open) would
    otherwise carry zero test coverage from this file, with nothing failing
    to say so. `_CLOSED_TYPE_PAYLOADS` stays hard-coded rather than derived
    from the registry -- deriving it would make this assertion vacuous.
    """
    from ivy_lsp.mcp.tools.workflow_state import _OPEN_PAYLOAD_TYPES, _VALID_EVENT_TYPES

    closed_types = {event_type for event_type, _, _ in _CLOSED_TYPE_PAYLOADS}
    uncovered = _VALID_EVENT_TYPES - closed_types - _OPEN_PAYLOAD_TYPES
    assert not uncovered, (
        f"event type(s) {sorted(uncovered)} are neither in "
        "_CLOSED_TYPE_PAYLOADS above nor in the registry's _OPEN_PAYLOAD_TYPES "
        "-- add a case to one of them"
    )


# A ticket's open, claim, release and close each get a closed-payload row that
# names the ticket and the act's closed facts; the prose stays in the ticket file.
_TICKET_ROWS = [
    (
        "ticket_opened",
        {
            "ticket_id": "t-0123456789ab",
            "home": "bgp",
            "kind": "work",
            "effort_id": "e-0123456789ab",
            "by": "gate_tally_writer",
        },
    ),
    (
        "ticket_opened",
        {
            "ticket_id": "t-0123456789ab",
            "home": "bgp",
            "kind": "question",
            "effort_id": None,
            "by": "withdrawal_writer",
            "reopened": True,
        },
    ),
    ("ticket_claimed", {"ticket_id": "t-0123456789ab", "home": "bgp"}),
    (
        "ticket_released",
        {
            "ticket_id": "t-0123456789ab",
            "home": "bgp",
            "by": "user",
            "holder_session_id": "s",
            "record_id": "0123456789ab",
        },
    ),
    (
        "ticket_closed",
        {
            "ticket_id": "t-0123456789ab",
            "home": "bgp",
            "word": "out_of_scope",
            "by": "holder",
            "cites": ["d-0123456789ab", "research/findings.md"],
        },
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type,payload", _TICKET_ROWS)
async def test_a_ticket_row_with_its_documented_fields_writes_with_no_warning(
    workflow_tool, event_type, payload
):
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type=event_type,
        state=json.dumps(payload),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" not in result, result.get("warnings")
    assert _journal_payloads(tmp_path)[-1] == payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_type,payload,field,value",
    [
        ("ticket_opened", _TICKET_ROWS[0][1], "kind", "chore"),
        ("ticket_opened", _TICKET_ROWS[0][1], "by", "model"),
        ("ticket_released", _TICKET_ROWS[3][1], "by", "session"),
        ("ticket_closed", _TICKET_ROWS[4][1], "word", "unspecified"),
        ("ticket_closed", _TICKET_ROWS[4][1], "by", "session"),
    ],
)
async def test_a_ticket_row_value_outside_its_fixed_list_warns_and_is_written(
    workflow_tool, event_type, payload, field, value
):
    """A value drawn from a fixed list is closed, whoever picks it.

    A close word has no `unspecified` fallback, and a stray `by` is drift.
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type=event_type,
        state=json.dumps({**payload, field: value}),
        protocol="bgp",
    )

    assert result["success"] is True
    warnings = result.get("warnings") or []
    assert any(
        f"{event_type}.{field}={value!r}" in w and "closed" in w for w in warnings
    ), warnings
    assert _journal_payloads(tmp_path)[-1][field] == value


@pytest.mark.asyncio
async def test_each_malformed_cites_element_is_nulled_and_the_list_is_kept(
    workflow_tool,
):
    """Each malformed `cites` element is nulled with a warning naming its index.

    A heredoc, an over-cap string and a non-string are each written as null;
    the other elements, and the list's length, are kept as given. Read back
    from disk.
    """
    tool_fn, ctx, tmp_path = workflow_tool
    good = ["d-0123456789ab", "research/findings.md"]
    cites = [good[0], "cat <<EOF\nx\nEOF", "p" * 1025, good[1], 7]

    result = await tool_fn(
        action="append_journal",
        event_type="ticket_closed",
        state=json.dumps({**_TICKET_ROWS[4][1], "cites": cites}),
        protocol="bgp",
    )

    assert result["success"] is True
    warnings = result.get("warnings") or []
    for index in (1, 2, 4):
        assert any(
            f"ticket_closed.cites[{index}]" in w and "null" in w for w in warnings
        ), (index, warnings)
    assert not any("cites[0]" in w or "cites[3]" in w for w in warnings), warnings
    assert _journal_payloads(tmp_path)[-1]["cites"] == [
        good[0],
        None,
        None,
        good[1],
        None,
    ]


@pytest.mark.asyncio
async def test_a_close_citing_nothing_writes_an_empty_list_with_no_warning(
    workflow_tool,
):
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="ticket_closed",
        state=json.dumps({**_TICKET_ROWS[4][1], "word": "abandoned", "cites": []}),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" not in result, result.get("warnings")
    assert _journal_payloads(tmp_path)[-1]["cites"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"summary": "s", "determination_id": "d-0123456789ab"},
        {"summary": "s", "determination_id": "d-0123456789ab", "context": "c"},
    ],
)
async def test_a_decision_row_is_a_summary_and_a_determination_id(
    workflow_tool, payload
):
    """A `decision` row is the pointer to a determination: its gist and its id.

    `context` stays optional; with both required keys present the row draws
    no warning.
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="decision",
        state=json.dumps(payload),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" not in result, result.get("warnings")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"summary": "s"},
        {"summary": "s", "context": "a free note, not a pointer"},
    ],
)
async def test_a_decision_row_without_a_determination_id_is_warned_about(
    workflow_tool, payload
):
    """Only a determination's writer writes `decision`, and it always names the id.

    A row without one is still written (a dropped row costs more than a
    flagged one) and the warning names the missing key.
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="decision",
        state=json.dumps(payload),
        protocol="bgp",
    )

    assert result["success"] is True
    assert any(
        "missing required determination_id" in w for w in result.get("warnings", [])
    ), result.get("warnings")
    assert _journal_payloads(tmp_path)[-1]["summary"] == "s"
