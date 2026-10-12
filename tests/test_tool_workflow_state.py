"""Tests for the ivy_workflow_state MCP tool.

Locks the trimmed response shape so future edits don't reintroduce echoed
input fields ("action", echoed workflow/phase/state). The source of truth
for state is the YAML files on disk; responses only carry novel info.
"""

from __future__ import annotations

import json
import shutil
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
    ctx = _make_ctx_with_protocol(tmp_path, "bgp")
    tool_fn = _register_and_capture(ctx)
    return tool_fn, ctx, tmp_path


# ---------------------------------------------------------------------------
# set: response carries only novel info (no echoed workflow/phase/action)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_response_is_trimmed(workflow_tool):
    """action='set' returns success + novel fields only. No echoed inputs."""
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="set", workflow="build", phase="scoped", protocol="bgp"
    )

    assert result["success"] is True
    assert "started" in result  # novel: server-generated timestamp
    assert result["phase_transition"] is None  # novel: no prior state
    assert "protocol_dir" in result
    # Echoed inputs must NOT appear in the response
    assert "action" not in result
    assert "workflow" not in result
    assert "phase" not in result
    assert "invocation_depth" not in result
    assert "caller" not in result


@pytest.mark.asyncio
async def test_set_persists_full_data_to_file(workflow_tool):
    """The YAML file persists the canonical 4-field active-workflow schema."""
    tool_fn, ctx, tmp_path = workflow_tool

    await tool_fn(
        action="set",
        workflow="build",
        phase="scoped",
        protocol="bgp",
    )

    state_file = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "active-workflow"
    )
    assert state_file.exists()
    data = yaml.safe_load(state_file.read_text())
    assert data["workflow"] == "build"
    assert data["phase"] == "scoped"
    assert "started" in data
    # Regression guard for the journaling-contract.md §4 invariant: the YAML
    # carries the 4-field current-state schema only; what ran before lives in
    # the workflow journal.
    # last_activity mirrors the plugin-side hooks/scripts/lib/workflow_state/
    # active.py schema (panther-ivy-plugin) so is_workflow_stale's SessionStart
    # cleanup reads a genuine activity signal regardless of which surface
    # (this MCP tool or the plugin's hook scripts) wrote the file.
    assert set(data.keys()) == {"workflow", "phase", "started", "last_activity"}
    # _handle_set already re-stamps `started` on every set call, not just
    # on a phase change (the previous_phase != phase check gates only the
    # journal's phase_transition entry -- see
    # test_set_surfaces_phase_transition_when_phase_changes below), so
    # last_activity reuses that same timestamp rather than a second
    # datetime.now() call -- the two must always agree for a single set().
    # This equality is an artifact of that re-stamping, not a property of
    # the schema: if `started` is later fixed to mean "true workflow
    # start" (preserved across phase transitions, as it already does on
    # the plugin side in hooks/scripts/lib/workflow_state/active.py),
    # this assertion goes false on any phase transition and must be
    # DELETED, not preserved or loosened.
    assert data["last_activity"] == data["started"]


@pytest.mark.asyncio
async def test_set_warns_on_a_workflow_name_outside_the_canonical_seven(
    workflow_tool,
):
    """An unrecognised workflow name is written, and warned about.

    This tool is the *production* writer of `.panther-ivy/active-workflow`: the
    plugin's own `set_active_workflow` has no caller outside its test suite
    (grepped 2026-09-10), so the identical check added there runs nowhere. The
    consequence of an unrecognised name is quiet rather than loud --
    `render-project-md.py` measures it against `VALID_MODES` and rolls
    PROJECT.md to `mode: idle`, so warm-resume silently stops offering to
    resume a workflow that is genuinely outstanding.

    Warn, never reject: the name may belong to a workflow being added, and
    refusing the write would leave the caller with no active workflow at all --
    failing harder than the drift being guarded against. So the assertions
    below check BOTH halves: the warning fires, and the state still lands.
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="set", workflow="not-a-workflow", phase="scoped", protocol="bgp"
    )

    assert result["success"] is True
    warnings = result.get("warnings") or []
    assert any("not a known workflow" in w for w in warnings), warnings
    assert any("not-a-workflow" in w for w in warnings), warnings

    # The write still happened -- the warning does not gate it.
    active = yaml.safe_load(
        (
            tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "active-workflow"
        ).read_text()
    )
    assert active["workflow"] == "not-a-workflow"


@pytest.mark.asyncio
async def test_set_does_not_warn_for_a_canonical_workflow_name(workflow_tool):
    """A canonical name passes silently.

    Without this, a check that warned on *every* set would look identical to a
    working one in the test above.
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="set", workflow="build", phase="modeling", protocol="bgp"
    )

    assert result["success"] is True
    warnings = result.get("warnings") or []
    assert not any("not a known workflow" in w for w in warnings), warnings


@pytest.mark.asyncio
@pytest.mark.parametrize("retired", ["scaffold", "navigate"])
async def test_set_warns_for_a_name_that_is_no_longer_a_workflow(
    workflow_tool, retired
):
    """A retired name is written and warned about, like any unknown name.

    No alias maps ``scaffold`` or ``navigate`` to a workflow.
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="set", workflow=retired, phase="modeling", protocol="bgp"
    )

    assert result["success"] is True
    warnings = result.get("warnings") or []
    assert any("not a known workflow" in w and retired in w for w in warnings), warnings


@pytest.mark.asyncio
async def test_set_surfaces_phase_transition_when_phase_changes(workflow_tool):
    """phase_transition is novel info (server derives it); it appears only on change."""
    tool_fn, ctx, tmp_path = workflow_tool

    await tool_fn(action="set", workflow="build", phase="scoped", protocol="bgp")
    result = await tool_fn(
        action="set", workflow="build", phase="compiled", protocol="bgp"
    )

    assert result["phase_transition"] == {"from": "scoped", "to": "compiled"}


@pytest.mark.asyncio
async def test_set_phase_transition_entry_persists_event_id(workflow_tool):
    """_handle_set's own journal write (not append_journal) must mint event_id too.

    _handle_set is the exclusive writer of phase_transition entries -- no
    plugin hook emits that event type -- so this site needs its own direct
    regression guard rather than relying on the append_journal coverage.
    """
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(action="set", workflow="build", phase="scoped", protocol="bgp")
    await tool_fn(action="set", workflow="build", phase="compiled", protocol="bgp")

    journal_file = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "workflow-journal.yaml"
    )
    entries = yaml.safe_load(journal_file.read_text())
    assert len(entries) == 1
    assert entries[0]["type"] == "phase_transition"
    event_id = entries[0]["event_id"]
    assert len(event_id) == 12
    assert all(c in "0123456789abcdef" for c in event_id)


# ---------------------------------------------------------------------------
# get / get_build / get_journal: read tools, no "action" echo
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_response_drops_action(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(action="set", workflow="build", phase="scoped", protocol="bgp")

    result = await tool_fn(action="get", protocol="bgp")

    assert result["success"] is True
    assert result["active"] is True
    assert result["workflow"] == "build"  # this is a READ, not an echo
    assert result["phase"] == "scoped"
    assert "action" not in result


@pytest.mark.asyncio
async def test_get_build_response_drops_action(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(
        action="set_build",
        protocol="bgp",
        state=json.dumps({"stage": "done", "artifacts": ["a.out"]}),
    )

    result = await tool_fn(action="get_build", protocol="bgp")

    assert result["success"] is True
    assert result["has_build"] is True
    assert result["state"] == {"stage": "done", "artifacts": ["a.out"]}
    assert "action" not in result


# ---------------------------------------------------------------------------
# set_build: drops echoed "state" dict from response
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_build_response_drops_echoed_state(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="set_build",
        protocol="bgp",
        state=json.dumps({"stage": "compiled"}),
    )

    assert result == {
        "success": True,
        "protocol_dir": str(tmp_path / "protocol-testing" / "bgp"),
    }


@pytest.mark.asyncio
async def test_set_build_persists_state_to_file(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(
        action="set_build", protocol="bgp", state=json.dumps({"stage": "compiled"})
    )

    build_file = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "build-state.yaml"
    )
    assert yaml.safe_load(build_file.read_text()) == {"stage": "compiled"}


# ---------------------------------------------------------------------------
# set_build: the four hand-kept blocks stay exactly as written
# ---------------------------------------------------------------------------

_HAND_KEPT = {
    "decisions": ["Track 1 before Track 2", "New sections: 4.1, 6.4"],
    "layers": {"bgp_fsm": {"file": "bgp_stack/bgp_fsm.ivy", "status": "exists"}},
    "open_items": ["RESOLVED: every gate owed on the collision work"],
    "tracks": {"track1_annotations": {"status": "complete", "targets": 11}},
}
_SCAFFOLD = {"methodology": "nct", "protocol": "bgp", "workflow": "build"}


def _build_file(tmp_path: Path) -> Path:
    return tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "build-state.yaml"


def _seed_build_state(tmp_path: Path, state: dict) -> bytes:
    """Write *state* the way the engine's dumper does; return the bytes."""
    path = _build_file(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(state, default_flow_style=False))
    return path.read_bytes()


@pytest.mark.parametrize("key", sorted(_HAND_KEPT))
@pytest.mark.asyncio
async def test_set_build_keeps_an_omitted_hand_kept_block_as_written(
    workflow_tool, key
):
    tool_fn, ctx, tmp_path = workflow_tool
    _seed_build_state(tmp_path, {**_HAND_KEPT, **_SCAFFOLD})
    state = {k: v for k, v in _HAND_KEPT.items() if k != key}
    state.update(_SCAFFOLD, methodology="nact", effort="e-0123456789ab")

    result = await tool_fn(action="set_build", protocol="bgp", state=json.dumps(state))

    assert result["success"] is True
    text = _build_file(tmp_path).read_text()
    assert yaml.safe_dump({key: _HAND_KEPT[key]}, default_flow_style=False) in text
    on_disk = yaml.safe_load(text)
    assert on_disk == {**_HAND_KEPT, **state}


@pytest.mark.asyncio
async def test_set_build_accepts_hand_kept_blocks_sent_unchanged(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    _seed_build_state(tmp_path, {**_HAND_KEPT, **_SCAFFOLD})
    state = {**_HAND_KEPT, **_SCAFFOLD, "methodology": "nsct"}

    result = await tool_fn(action="set_build", protocol="bgp", state=json.dumps(state))

    assert result["success"] is True
    assert yaml.safe_load(_build_file(tmp_path).read_text()) == state


@pytest.mark.parametrize("key", sorted(_HAND_KEPT))
@pytest.mark.asyncio
async def test_set_build_refuses_a_changed_hand_kept_block(workflow_tool, key):
    tool_fn, ctx, tmp_path = workflow_tool
    before = _seed_build_state(tmp_path, {**_HAND_KEPT, **_SCAFFOLD})
    state = {**_HAND_KEPT, **_SCAFFOLD, key: ["something else"]}

    result = await tool_fn(action="set_build", protocol="bgp", state=json.dumps(state))

    assert result["success"] is False
    assert f"`{key}`" in result["message"]
    assert "stays exactly as written" in result["message"]
    assert _build_file(tmp_path).read_bytes() == before


@pytest.mark.parametrize("key", sorted(_HAND_KEPT))
@pytest.mark.asyncio
async def test_set_build_refuses_a_hand_kept_key_the_file_lacks(workflow_tool, key):
    tool_fn, ctx, tmp_path = workflow_tool
    before = _seed_build_state(tmp_path, dict(_SCAFFOLD))
    state = {**_SCAFFOLD, key: []}

    result = await tool_fn(action="set_build", protocol="bgp", state=json.dumps(state))

    assert result["success"] is False
    assert f"`{key}`" in result["message"]
    assert _build_file(tmp_path).read_bytes() == before


@pytest.mark.parametrize("key", sorted(_HAND_KEPT))
@pytest.mark.asyncio
async def test_set_build_refuses_a_hand_kept_key_in_a_home_without_build_state(
    workflow_tool, key
):
    tool_fn, ctx, tmp_path = workflow_tool
    state = {**_SCAFFOLD, key: _HAND_KEPT[key]}

    result = await tool_fn(action="set_build", protocol="bgp", state=json.dumps(state))

    assert result["success"] is False
    assert f"`{key}`" in result["message"]
    assert not (tmp_path / "protocol-testing" / "bgp" / ".panther-ivy").exists()


@pytest.mark.asyncio
async def test_set_build_names_every_offending_key_in_one_refusal(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    state = {**_SCAFFOLD, **_HAND_KEPT}

    result = await tool_fn(action="set_build", protocol="bgp", state=json.dumps(state))

    assert result["success"] is False
    for key in _HAND_KEPT:
        assert f"`{key}`" in result["message"]


@pytest.mark.asyncio
async def test_set_build_writes_effort_and_the_scaffold_keys_with_no_hand_kept_block(
    workflow_tool,
):
    tool_fn, ctx, tmp_path = workflow_tool
    state = {
        **_SCAFFOLD,
        "started": "2026-04-14T15:28:00Z",
        "effort": "e-0123456789ab",
    }

    result = await tool_fn(action="set_build", protocol="bgp", state=json.dumps(state))

    assert result["success"] is True
    assert yaml.safe_load(_build_file(tmp_path).read_text()) == state


@pytest.mark.parametrize(
    "content",
    ["decisions: [never closed\n", "- a list, not a mapping\n"],
    ids=["unparseable", "not-a-mapping"],
)
@pytest.mark.asyncio
async def test_set_build_refuses_over_an_unreadable_build_state(workflow_tool, content):
    tool_fn, ctx, tmp_path = workflow_tool
    path = _build_file(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(content)

    result = await tool_fn(
        action="set_build", protocol="bgp", state=json.dumps(dict(_SCAFFOLD))
    )

    assert result["success"] is False
    assert "build-state.yaml" in result["message"]
    assert path.read_text() == content


# ---------------------------------------------------------------------------
# clear: response is minimal
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clear_response_drops_action(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(action="set", workflow="refine", phase="scoped", protocol="bgp")

    result = await tool_fn(action="clear", protocol="bgp", outcome="completed")

    # journal map ticket 14: the clear names the workflow_ended row it wrote so
    # the plugin's PostToolUse stamp hook can find it.
    (event,) = [e for e in _journal_events(tmp_path) if e["type"] == "workflow_ended"]
    assert result == {
        "success": True,
        "protocol_dir": str(tmp_path / "protocol-testing" / "bgp"),
        "ended": True,
        "journal_event_ids": [event["event_id"]],
    }


# ---------------------------------------------------------------------------
# clear: the terminal event is written by the clear itself (journal map
# tickets 01 + 12, 2026-09-21)
# ---------------------------------------------------------------------------


def _journal_events(tmp_path) -> list[dict]:
    journal = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "workflow-journal.yaml"
    )
    return yaml.safe_load(journal.read_text()) if journal.exists() else []


@pytest.mark.asyncio
async def test_clear_records_workflow_ended_then_unlinks(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(action="set", workflow="refine", phase="compile", protocol="bgp")

    await tool_fn(
        action="clear", protocol="bgp", outcome="completed", detail="phase 4 PASS"
    )

    flag = tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "active-workflow"
    assert not flag.exists()
    (event,) = [e for e in _journal_events(tmp_path) if e["type"] == "workflow_ended"]
    assert event["payload"] == {
        "outcome": "completed",
        "workflow": "refine",
        "last_phase": "compile",
        "detail": "phase 4 PASS",
    }
    assert event["workflow"] == "refine" and event["phase"] == "compile"
    assert len(event["event_id"]) == 12


@pytest.mark.asyncio
async def test_clear_without_an_outcome_records_unspecified_and_warns(workflow_tool):
    """Ticket 01 ruling 4: warn-and-write, never refuse.

    A refused clear would leave the zombie flag the event exists to end.
    """
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(action="set", workflow="refine", phase="compile", protocol="bgp")

    result = await tool_fn(action="clear", protocol="bgp")

    assert result["ended"] is True
    assert any("unspecified" in w for w in result["warnings"])
    (event,) = [e for e in _journal_events(tmp_path) if e["type"] == "workflow_ended"]
    assert event["payload"]["outcome"] == "unspecified"


@pytest.mark.asyncio
async def test_clear_with_no_active_workflow_records_nothing(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(action="clear", protocol="bgp", outcome="completed")

    assert result["ended"] is False
    assert result["journal_event_ids"] == []
    assert "warnings" not in result
    assert [e for e in _journal_events(tmp_path) if e["type"] == "workflow_ended"] == []


@pytest.mark.asyncio
async def test_set_of_a_different_workflow_records_superseded_first(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(action="set", workflow="refine", phase="compile", protocol="bgp")

    result = await tool_fn(
        action="set", workflow="review", phase="coverage", protocol="bgp"
    )

    assert (
        result["phase_transition"] is None
    ), "the phase belonged to the workflow just ended"
    events = _journal_events(tmp_path)
    (event,) = [e for e in events if e["type"] == "workflow_ended"]
    assert event["payload"]["outcome"] == "superseded"
    assert event["payload"]["workflow"] == "refine"
    assert event["payload"]["last_phase"] == "compile"
    assert "review" in event["payload"]["detail"]
    assert "warnings" not in result
    # journal map ticket 14: the superseded row ended a workflow that may be a
    # peer's, so it is NOT named for the stamp hook; it stays session_id null.
    assert result["journal_event_ids"] == []
    assert event["session_id"] is None


@pytest.mark.asyncio
async def test_set_of_the_same_workflow_is_an_update_not_an_end(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(action="set", workflow="refine", phase="compile", protocol="bgp")

    result = await tool_fn(
        action="set", workflow="refine", phase="diagnose", protocol="bgp"
    )

    assert result["phase_transition"] == {"from": "compile", "to": "diagnose"}
    assert [e for e in _journal_events(tmp_path) if e["type"] == "workflow_ended"] == []
    # journal map ticket 14: the phase_transition row is this caller's own and
    # is named for the stamp hook; it is written with session_id null.
    (transition,) = [
        e for e in _journal_events(tmp_path) if e["type"] == "phase_transition"
    ]
    assert result["journal_event_ids"] == [transition["event_id"]]
    assert transition["session_id"] is None


# ---------------------------------------------------------------------------
# append_journal: novel-only (ts, journal_size, rotated)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_append_journal_response_shape(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(action="set", workflow="build", phase="scoped", protocol="bgp")

    result = await tool_fn(
        action="append_journal",
        event_type="progress",
        state=json.dumps({"note": "compiled ok"}),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "ts" in result  # novel
    assert result["journal_size"] == 1
    assert result["rotated"] is False
    # Old "event" echo must not reappear
    assert "event" not in result
    assert "action" not in result
    # journal map ticket 14: the append names the row it wrote, twice -- the
    # scalar for a reader, the list for the stamp hook's uniform shape.
    assert len(result["event_id"]) == 12
    assert result["journal_event_ids"] == [result["event_id"]]


@pytest.mark.asyncio
async def test_append_journal_persists_entry(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(action="set", workflow="build", phase="scoped", protocol="bgp")
    await tool_fn(
        action="append_journal",
        event_type="progress",
        state=json.dumps({"note": "x"}),
        protocol="bgp",
    )

    journal_file = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "workflow-journal.yaml"
    )
    entries = yaml.safe_load(journal_file.read_text())
    # One phase_transition was added by the second set() above? No, this test
    # only called set() once (no prior phase), so only the append is journaled.
    assert len(entries) == 1
    assert entries[0]["type"] == "progress"
    assert entries[0]["payload"] == {"note": "x"}
    # Regression guard for the event_id field _handle_append_journal mints:
    # a 12-hex-char id, not merely "some string" (round vs "wrong shape" bugs
    # both matter -- schema.py's own build_entry is tested to the same bar).
    event_id = entries[0]["event_id"]
    assert len(event_id) == 12
    assert all(c in "0123456789abcdef" for c in event_id)
    # journal map ticket 14: the sixth envelope key is present and null -- the
    # engine never guesses a session; the plugin's hook stamps it afterwards.
    assert "session_id" in entries[0]
    assert entries[0]["session_id"] is None


@pytest.mark.asyncio
async def test_append_journal_rotation_reports_post_rotation_size(workflow_tool):
    """On rotation, journal_size reflects the kept half, not the pre-rotation total."""
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(action="set", workflow="build", phase="scoped", protocol="bgp")

    # Seed 200 entries directly to avoid 200 MCP calls.
    state_path = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "workflow-journal.yaml"
    )
    state_path.parent.mkdir(parents=True, exist_ok=True)
    seeded = [
        {
            "ts": "seed",
            "type": "progress",
            "workflow": "build",
            "phase": "scoped",
            "payload": {"i": i},
        }
        for i in range(200)
    ]
    state_path.write_text(yaml.safe_dump(seeded))

    # The 201st entry triggers rotation.
    result = await tool_fn(
        action="append_journal",
        event_type="progress",
        state=json.dumps({"n": 201}),
        protocol="bgp",
    )

    assert result["rotated"] is True
    # After rotation: 201 -> archived 100, kept 101.
    assert result["journal_size"] == 101


@pytest.mark.asyncio
async def test_get_journal_response_drops_action(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    await tool_fn(action="set", workflow="build", phase="scoped", protocol="bgp")
    await tool_fn(
        action="append_journal",
        event_type="progress",
        state=json.dumps({"n": 1}),
        protocol="bgp",
    )

    result = await tool_fn(action="get_journal", protocol="bgp", last_n=10)

    assert result["success"] is True
    assert result["count"] == 1
    assert result["total"] == 1
    assert len(result["entries"]) == 1
    assert "action" not in result


# ---------------------------------------------------------------------------
# Journal map ticket 06 (landed by 16): a write names its home, or is refused.
# The workspace setting is the engine's include scope and a READ scope; it is
# never a destination.
# ---------------------------------------------------------------------------


def _with_workspace(ctx, group: str) -> None:
    from types import SimpleNamespace

    ctx.active_workspace = SimpleNamespace(
        active_group=group, active_layers=[group], set_by="test"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"action": "set", "workflow": "refine", "phase": "compile"},
        {"action": "clear", "outcome": "completed"},
        {
            "action": "append_journal",
            "event_type": "progress",
            "state": '{"detail": "x"}',
        },
        {"action": "set_build", "state": '{"layers": {}}'},
    ],
    ids=["set", "clear", "append_journal", "set_build"],
)
@pytest.mark.asyncio
async def test_a_write_without_protocol_is_refused_and_writes_nothing(
    workflow_tool, kwargs
):
    """Even with a workspace that a read would resolve, a write refuses.

    Until 2026-09-22 the write fell back to the server's in-memory active
    workspace -- shared mutable state any session's `set` rewrites -- and six
    archived G0b rows from plugin-maintenance sessions sit in bgp's journal
    because the workspace said bgp.
    """
    tool_fn, ctx, tmp_path = workflow_tool
    _with_workspace(ctx, "bgp")

    result = await tool_fn(**kwargs)

    assert result["success"] is False
    assert "requires 'protocol'" in result["message"]
    assert not (tmp_path / "protocol-testing" / "bgp" / ".panther-ivy").exists()


@pytest.mark.asyncio
async def test_a_write_naming_an_unknown_protocol_is_refused(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    result = await tool_fn(
        action="set", workflow="refine", phase="compile", protocol="nope"
    )
    assert result["success"] is False
    assert "names no directory" in result["message"]
    assert not (tmp_path / "protocol-testing" / "nope").exists()


@pytest.mark.asyncio
async def test_a_write_under_a_root_with_no_protocol_testing_names_the_root(
    workflow_tool,
):
    """A missing protocol-testing root is a different refusal from a wrong name.

    The reserved name resolves to the root, so with no root nothing can
    resolve -- and the first wire run of plugin-home-g0b was told 'plugin'
    was not the reserved name 'plugin'.
    """
    tool_fn, ctx, tmp_path = workflow_tool
    shutil.rmtree(tmp_path / "protocol-testing")

    result = await tool_fn(
        action="set", workflow="meta", phase="init", protocol="plugin"
    )

    assert result["success"] is False
    assert (
        "no protocol-testing/ directory under the workspace root" in result["message"]
    )
    assert "not the reserved name" not in result["message"]
    assert not (tmp_path / "protocol-testing").exists()


@pytest.mark.asyncio
async def test_a_read_still_scopes_by_the_active_workspace(workflow_tool):
    tool_fn, ctx, tmp_path = workflow_tool
    _with_workspace(ctx, "bgp")
    await tool_fn(action="set", workflow="refine", phase="compile", protocol="bgp")

    got = await tool_fn(action="get")

    assert got["active"] is True
    assert got["workflow"] == "refine"


@pytest.mark.asyncio
async def test_plugin_names_the_protocol_testing_root_as_the_home(workflow_tool):
    """06 ruling 5: `plugin` addresses the plugin home.

    Work that concerns no protocol lives in protocol-testing/.panther-ivy/ --
    the root's own state directory -- addressed by the reserved name.
    """
    tool_fn, ctx, tmp_path = workflow_tool
    root = tmp_path / "protocol-testing"

    result = await tool_fn(
        action="set", workflow="meta", phase="init", protocol="plugin"
    )
    assert result["success"] is True
    assert result["protocol_dir"] == str(root)
    assert (root / ".panther-ivy" / "active-workflow").exists()

    appended = await tool_fn(
        action="append_journal",
        event_type="progress",
        state='{"detail": "plugin-maintenance"}',
        protocol="plugin",
    )
    assert appended["success"] is True
    assert appended["protocol_dir"] == str(root)
    rows = yaml.safe_load((root / ".panther-ivy" / "workflow-journal.yaml").read_text())
    assert rows[-1]["workflow"] == "meta"
    assert rows[-1]["payload"] == {"detail": "plugin-maintenance"}

    got = await tool_fn(action="get", protocol="plugin")
    assert got["active"] is True
    assert got["workflow"] == "meta"
