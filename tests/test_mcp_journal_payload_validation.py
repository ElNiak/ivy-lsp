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
        event_type="pending_dispatch",
        state=json.dumps({"target_workflow": "refine", "reason": "scoped done"}),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" not in result

    journal_file = (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "workflow-journal.yaml"
    )
    assert journal_file.exists()


@pytest.mark.asyncio
async def test_known_type_missing_required_field_warns_and_still_writes(
    workflow_tool,
):
    """pending_dispatch without 'reason' still writes, with a warning naming it."""
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="pending_dispatch",
        state=json.dumps({"target_workflow": "refine"}),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" in result
    assert any("reason" in w for w in result["warnings"])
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
async def test_presence_not_truthiness_zero_value_does_not_warn(workflow_tool):
    """workflow_resumed.source_pending_dispatch_index=0 must not false-warn.

    Contract §3: source_pending_dispatch_index is 0 for the first hand-off.
    A truthiness check (`not payload.get(f)`) would incorrectly warn here;
    the check must be presence-based (`f not in payload`).
    """
    tool_fn, ctx, tmp_path = workflow_tool

    result = await tool_fn(
        action="append_journal",
        event_type="workflow_resumed",
        state=json.dumps(
            {
                "workflow": "refine",
                "phase_after_resume": "init",
                "source_pending_dispatch_index": 0,
            }
        ),
        protocol="bgp",
    )

    assert result["success"] is True
    assert "warnings" not in result
