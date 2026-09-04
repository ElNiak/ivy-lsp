"""Journal integrity on the MCP write and read paths.

Mirror of the plugin repo's ``tests/test_journal_integrity.py`` for the
``ivy_workflow_state`` tool: an unreadable journal is quarantined, never
overwritten; a failed write never truncates; ``get_journal`` reports
corruption instead of returning an empty list.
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

_CORRUPT = "- ts: 2026-09-03\n  type: [unclosed\n  : : :\n"


@dataclass
class MockToolContext:
    """Minimal ToolContext stand-in, mirroring test_tool_workflow_state.py."""

    root: str
    active_workspace: Any = None
    workspace_groups: dict = field(default_factory=dict)
    include_resolver: Any = field(default_factory=MagicMock)

    def build_context_metadata(self) -> dict:
        return {}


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
def bgp_tool(tmp_path):
    """Registered tool bound to a bgp protocol dir; returns (tool, state_dir)."""
    proto_dir = tmp_path / "protocol-testing" / "bgp"
    state_dir = proto_dir / ".panther-ivy"
    state_dir.mkdir(parents=True)
    tool_fn = _register_and_capture(MockToolContext(root=str(tmp_path)))
    return tool_fn, state_dir


def _journal(state_dir: Path) -> Path:
    return state_dir / "workflow-journal.yaml"


def _entry(i: int) -> dict:
    return {
        "ts": f"2026-09-03T00:00:{i:02d}+00:00",
        "type": "progress",
        "workflow": "refine",
        "phase": "1",
        "payload": {"detail": str(i)},
        "event_id": f"{i:012d}",
    }


# ---------------------------------------------------------------------------
# _read_journal contract
# ---------------------------------------------------------------------------


def test_read_journal_raises_on_corrupt_file(tmp_path):
    from ivy_lsp.mcp.tools.workflow_state import JournalUnreadableError, _read_journal

    _journal(tmp_path).write_text(_CORRUPT)
    with pytest.raises(JournalUnreadableError):
        _read_journal(str(tmp_path))


def test_read_journal_raises_when_root_is_not_a_list(tmp_path):
    from ivy_lsp.mcp.tools.workflow_state import JournalUnreadableError, _read_journal

    _journal(tmp_path).write_text("key: value\n")
    with pytest.raises(JournalUnreadableError):
        _read_journal(str(tmp_path))


def test_read_journal_treats_an_empty_existing_file_as_unreadable(tmp_path):
    """An empty journal is the signature of a truncated write, not of no history."""
    from ivy_lsp.mcp.tools.workflow_state import JournalUnreadableError, _read_journal

    _journal(tmp_path).write_text("")
    with pytest.raises(JournalUnreadableError):
        _read_journal(str(tmp_path))


def test_read_journal_returns_empty_for_missing_file(tmp_path):
    from ivy_lsp.mcp.tools.workflow_state import _read_journal

    assert _read_journal(str(tmp_path)) == []


# ---------------------------------------------------------------------------
# _write_journal is atomic
# ---------------------------------------------------------------------------


class _Unserializable:
    """yaml.safe_dump raises RepresenterError on an arbitrary object."""


def test_write_journal_leaves_original_bytes_on_serialization_failure(tmp_path):
    from ivy_lsp.mcp.tools.workflow_state import _read_journal, _write_journal

    good = [_entry(1)]
    _write_journal(str(tmp_path), good)
    before = _journal(tmp_path).read_bytes()

    with pytest.raises(Exception):
        _write_journal(str(tmp_path), good + [{"payload": _Unserializable()}])

    assert _journal(tmp_path).read_bytes() == before
    assert _read_journal(str(tmp_path)) == good
    leftovers = [p.name for p in tmp_path.iterdir() if ".tmp" in p.name]
    assert not leftovers, f"no temp file may be left behind; found {leftovers}"


# ---------------------------------------------------------------------------
# append_journal: quarantine, never overwrite
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_append_quarantines_corrupt_journal_instead_of_overwriting(bgp_tool):
    """The 826-entry data-loss defect: an unparseable journal must be kept."""
    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_text(_CORRUPT)

    result = await tool_fn(
        action="append_journal",
        event_type="pending_dispatch",
        state=json.dumps({"target_workflow": "refine", "reason": "scoped done"}),
        protocol="bgp",
    )

    assert result["success"] is True
    quarantined = list(state_dir.glob("workflow-journal.yaml.corrupt-*"))
    assert len(quarantined) == 1, "corrupt bytes must be preserved, not discarded"
    assert quarantined[0].read_text() == _CORRUPT

    entries = yaml.safe_load(_journal(state_dir).read_text())
    assert len(entries) == 1
    assert entries[0]["type"] == "pending_dispatch"
    assert any(
        "corrupt-" in w for w in result.get("warnings", [])
    ), f"the operator must be told where the bytes went; got {result}"


@pytest.mark.asyncio
async def test_append_re_reads_when_a_peer_quarantined_first(bgp_tool, monkeypatch):
    """The plugin's hook may quarantine between our read and our rename.

    Then the journal on disk is the peer's fresh one, and this append must
    land on top of it rather than assume an empty history.
    """
    import ivy_lsp.mcp.tools.workflow_state as ws

    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_text(_CORRUPT)
    peer_fresh = [_entry(7)]

    real_replace = ws.os.replace

    def peer_wins(src, dst, *args, **kwargs):
        if str(src) == str(_journal(state_dir)) and ".corrupt-" in str(dst):
            _journal(state_dir).write_text(yaml.safe_dump(peer_fresh))
            raise FileNotFoundError(src)
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(ws.os, "replace", peer_wins)

    result = await tool_fn(
        action="append_journal",
        event_type="pending_dispatch",
        state=json.dumps({"target_workflow": "refine", "reason": "scoped done"}),
        protocol="bgp",
    )

    assert result["success"] is True
    entries = yaml.safe_load(_journal(state_dir).read_text())
    assert [e["event_id"] for e in entries[:1]] == ["000000000007"]
    assert len(entries) == 2
    assert not list(state_dir.glob("workflow-journal.yaml.corrupt-*"))


@pytest.mark.asyncio
async def test_set_phase_transition_quarantines_corrupt_journal(bgp_tool):
    tool_fn, state_dir = bgp_tool
    first = await tool_fn(action="set", workflow="refine", phase="1", protocol="bgp")
    assert first["success"] is True
    _journal(state_dir).write_text(_CORRUPT)

    result = await tool_fn(action="set", workflow="refine", phase="2", protocol="bgp")

    assert result["success"] is True
    assert result["phase_transition"] == {"from": "1", "to": "2"}
    quarantined = list(state_dir.glob("workflow-journal.yaml.corrupt-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text() == _CORRUPT
    entries = yaml.safe_load(_journal(state_dir).read_text())
    assert [e["type"] for e in entries] == ["phase_transition"]
    assert any("corrupt-" in w for w in result.get("warnings", [])), result


# ---------------------------------------------------------------------------
# rotation writes the archive atomically too
# ---------------------------------------------------------------------------


def test_rotate_does_not_truncate_the_journal_when_its_write_fails(
    tmp_path, monkeypatch
):
    """Archive lands first; if the journal dump then dies, nothing is lost."""
    import ivy_lsp.mcp.tools.workflow_state as ws

    entries = [_entry(i) for i in range(10)]
    ws._write_journal(str(tmp_path), entries)

    real_dump = ws.yaml.safe_dump
    calls = {"n": 0}

    def dump_dies_on_the_journal(data, stream=None, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("disk full")
        return real_dump(data, stream, **kwargs)

    monkeypatch.setattr(ws.yaml, "safe_dump", dump_dies_on_the_journal)

    with pytest.raises(RuntimeError):
        ws._rotate_journal(str(tmp_path), entries, [])

    assert ws._read_journal(str(tmp_path)) == entries
    leftovers = [p.name for p in tmp_path.rglob("*") if ".tmp" in p.name]
    assert not leftovers, leftovers


def test_rotate_skips_when_the_archive_is_unreadable(tmp_path):
    """A corrupt archive must not be overwritten by the half being rotated out."""
    import ivy_lsp.mcp.tools.workflow_state as ws

    entries = [_entry(i) for i in range(10)]
    ws._write_journal(str(tmp_path), entries)
    archive_dir = tmp_path / "journal-archive"
    archive_dir.mkdir()
    from datetime import datetime, timezone

    archive = archive_dir / (datetime.now(timezone.utc).strftime("%Y-%m-%d") + ".yaml")
    archive.write_text(_CORRUPT)

    warnings: list[str] = []
    rotated = ws._rotate_journal(str(tmp_path), entries, warnings)

    assert rotated is False
    assert archive.read_text() == _CORRUPT
    assert ws._read_journal(str(tmp_path)) == entries
    assert any("skipping rotation" in w for w in warnings), warnings


# ---------------------------------------------------------------------------
# get_journal reports corruption instead of hiding it
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_journal_on_corrupt_file_fails_loudly_and_touches_nothing(bgp_tool):
    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_text(_CORRUPT)

    result = await tool_fn(action="get_journal", protocol="bgp")

    assert result["success"] is False
    assert "workflow-journal.yaml" in result["message"]
    assert _journal(state_dir).read_text() == _CORRUPT
    assert not list(state_dir.glob("workflow-journal.yaml.corrupt-*"))
