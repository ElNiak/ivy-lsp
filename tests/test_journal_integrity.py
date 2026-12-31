"""Journal integrity on the MCP write and read paths.

Mirror of the plugin repo's ``tests/test_journal_integrity.py`` for the
``ivy_workflow_state`` tool: an unreadable journal is quarantined, never
overwritten; a failed write never truncates; ``get_journal`` reports
corruption instead of returning an empty list.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml
from mcp.types import CallToolResult

from tests.helpers.access_denied import deny_entering, deny_listing
from tests.helpers.broken_folder import BROKEN_FOLDERS, broken_folder, deny_writing
from tests.helpers.unreadable_yaml import UNREADABLE_VALUES, kind_said
from tests.helpers.workflow_state_tool import (
    registered_workflow_state as _register_and_capture,
)

_CORRUPT = "- ts: 2026-09-03\n  type: [unclosed\n  : : :\n"


@dataclass
class MockToolContext:
    """Minimal ToolContext stand-in, as in tests/helpers/workflow_state_tool.py."""

    root: str
    active_workspace: Any = None
    workspace_groups: dict = field(default_factory=dict)
    include_resolver: Any = field(default_factory=MagicMock)

    def build_context_metadata(self) -> dict:
        return {}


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
        event_type="phase_transition",
        state=json.dumps({"from": "init", "to": "compile"}),
        protocol="bgp",
    )

    assert result["success"] is True
    quarantined = list(state_dir.glob("workflow-journal.yaml.corrupt-*"))
    assert len(quarantined) == 1, "corrupt bytes must be preserved, not discarded"
    assert quarantined[0].read_text() == _CORRUPT

    entries = yaml.safe_load(_journal(state_dir).read_text())
    assert len(entries) == 1
    assert entries[0]["type"] == "phase_transition"
    assert any(
        "corrupt-" in w for w in result.get("warnings", [])
    ), f"the operator must be told where the bytes went; got {result}"


@pytest.mark.parametrize("journal", ["broken YAML", "nested too deep"])
@pytest.mark.asyncio
async def test_append_re_reads_when_a_peer_quarantined_first(
    bgp_tool, monkeypatch, journal
):
    """The plugin's hook may quarantine between our read and our rename.

    Then the journal on disk is the peer's fresh one, and this append must
    land on top of it rather than assume an empty history.
    """
    import ivy_lsp.mcp.tools.workflow_state as ws

    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_text(
        _CORRUPT if journal == "broken YAML" else _too_deep_to_write()
    )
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
        event_type="phase_transition",
        state=json.dumps({"from": "init", "to": "compile"}),
        protocol="bgp",
    )

    assert result["success"] is True
    entries = yaml.safe_load(_journal(state_dir).read_text())
    assert [e["event_id"] for e in entries[:1]] == ["000000000007"]
    assert len(entries) == result["journal_size"] == 2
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
    """Archive lands first; if the journal write then dies, nothing is lost."""
    import ivy_lsp.mcp.tools.workflow_state as ws

    entries = [_entry(i) for i in range(10)]
    ws._write_journal(str(tmp_path), entries)

    real_replace = ws.os.replace

    def replace_dies_on_the_journal(src, dst, *args, **kwargs):
        if str(dst) == str(_journal(tmp_path)):
            raise RuntimeError("disk full")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(ws.os, "replace", replace_dies_on_the_journal)

    with pytest.raises(RuntimeError):
        ws._rotate_journal(str(tmp_path), entries, [])

    assert ws._read_journal(str(tmp_path)) == entries
    [archive] = (tmp_path / "journal-archive").iterdir()
    assert yaml.safe_load(archive.read_text()) == entries[:5]
    leftovers = [p.name for p in tmp_path.rglob("*") if ".tmp" in p.name]
    assert not leftovers, leftovers


def test_a_rotation_tried_again_archives_each_row_once(tmp_path, monkeypatch):
    """The archive was written and the journal was not, so the same half comes again.

    A row is known by its id, also when it changed after it was archived. Rows with no
    id of their own are compared whole, and two of them that are alike in one half are
    two rows.
    """
    import ivy_lsp.mcp.tools.workflow_state as ws

    journal, state_path = _journal(tmp_path), str(tmp_path)
    no_id = {"ts": "2026-05-01T00:00:00+00:00", "type": "decision", "payload": {}}
    odd_id = _entry(4) | {"event_id": ["a", "list"]}
    rows = [_entry(0), no_id, no_id, "bare text", odd_id]
    rows += [_entry(i) for i in range(5, 10)]
    ws._write_journal(state_path, rows)
    real_replace = ws.os.replace

    def refused(src, dst, *args, **kwargs):
        if str(dst) == str(journal):
            raise OSError("no space left")
        return real_replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as broken:
        broken.setattr(ws.os, "replace", refused)
        for _ in range(3):
            with pytest.raises(OSError, match="no space left"):
                ws._rotate_journal(state_path, rows, [])
    [archive] = (tmp_path / "journal-archive").iterdir()
    assert yaml.safe_load(archive.read_text()) == rows[:5]
    assert ws._read_journal(state_path) == rows

    longer = [rows[0] | {"session_id": "stamped-later"}, *rows[1:]]
    longer += [_entry(10), _entry(11)]
    warnings: list[str] = []
    assert ws._rotate_journal(state_path, longer, warnings) is True
    assert yaml.safe_load(archive.read_text()) == rows[:6]
    assert ws._read_journal(state_path) == longer[6:]
    assert warnings == []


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


# ---------------------------------------------------------------------------
# a file that is not UTF-8, or that YAML cannot build, is as unreadable as one
# with broken YAML
# ---------------------------------------------------------------------------


def _append(tool_fn, detail: str = "after"):
    return tool_fn(
        action="append_journal",
        event_type="progress",
        state=json.dumps({"detail": detail}),
        protocol="bgp",
    )


def _assert_moved_aside(state_dir: Path, damaged: bytes, result: dict) -> None:
    """The damaged journal is kept, the reply names it, a fresh one has one row."""
    assert result["success"] is True, result
    [kept] = state_dir.glob("workflow-journal.yaml.corrupt-*")
    assert kept.read_bytes() == damaged
    assert len(yaml.safe_load(_journal(state_dir).read_text())) == 1
    assert any(kept.name in w for w in result["warnings"]), result


@UNREADABLE_VALUES
@pytest.mark.asyncio
async def test_an_append_moves_an_unreadable_journal_aside(bgp_tool, value):
    tool_fn, state_dir = bgp_tool
    damaged = b"- type: " + value
    _journal(state_dir).write_bytes(damaged)

    _assert_moved_aside(state_dir, damaged, await _append(tool_fn))


@UNREADABLE_VALUES
@pytest.mark.asyncio
async def test_a_phase_change_moves_an_unreadable_journal_aside(bgp_tool, value):
    tool_fn, state_dir = bgp_tool
    damaged = b"- type: " + value
    await tool_fn(action="set", workflow="refine", phase="1", protocol="bgp")
    _journal(state_dir).write_bytes(damaged)

    result = await tool_fn(action="set", workflow="refine", phase="2", protocol="bgp")

    _assert_moved_aside(state_dir, damaged, result)


@UNREADABLE_VALUES
@pytest.mark.asyncio
async def test_get_journal_names_an_unreadable_journal_and_keeps_it(bgp_tool, value):
    tool_fn, state_dir = bgp_tool
    damaged = b"- type: " + value
    _journal(state_dir).write_bytes(damaged)

    result = await tool_fn(action="get_journal", protocol="bgp")

    assert result["success"] is False
    assert result["message"].startswith(
        f"cannot parse journal at {_journal(state_dir)}: {kind_said(value)}"
    )
    assert [p.name for p in state_dir.iterdir()] == ["workflow-journal.yaml"]
    assert _journal(state_dir).read_bytes() == damaged


@UNREADABLE_VALUES
@pytest.mark.asyncio
async def test_an_append_leaves_an_unreadable_archive_as_it_is(bgp_tool, value):
    tool_fn, state_dir = bgp_tool
    damaged = b"- type: " + value
    _journal(state_dir).write_text(yaml.safe_dump([_entry(i) for i in range(200)]))
    archive_dir = state_dir / "journal-archive"
    archive_dir.mkdir()
    # Tomorrow's too: the day may change before the append reads it.
    today = datetime.now(timezone.utc)
    archives = [
        archive_dir / f"{day:%Y-%m-%d}.yaml" for day in (today, today + timedelta(1))
    ]
    for archive in archives:
        archive.write_bytes(damaged)

    result = await _append(tool_fn)

    assert result["success"] is True, result
    assert (result["journal_size"], result["rotated"]) == (201, False)
    assert any("skipping rotation" in w for w in result["warnings"]), result
    assert [archive.read_bytes() for archive in archives] == [damaged] * 2


@UNREADABLE_VALUES
@pytest.mark.asyncio
async def test_an_unreadable_build_state_is_not_shown_and_not_written_over(
    bgp_tool, value
):
    tool_fn, state_dir = bgp_tool
    damaged = b"stage: " + value
    build_state = state_dir / "build-state.yaml"
    build_state.write_bytes(damaged)

    shown = await tool_fn(action="get_build", protocol="bgp")
    written = await tool_fn(
        action="set_build", state=json.dumps({"stage": "compiled"}), protocol="bgp"
    )

    assert shown["success"] is True
    assert (shown["has_build"], shown["state"]) == (False, None)
    assert written["success"] is False
    assert f"it cannot be read ({kind_said(value)}" in written["message"]
    assert build_state.read_bytes() == damaged


@UNREADABLE_VALUES
@pytest.mark.asyncio
async def test_an_unreadable_flag_reads_as_no_workflow_and_is_kept(bgp_tool, value):
    tool_fn, state_dir = bgp_tool
    damaged = b"workflow: " + value
    flag = state_dir / "active-workflow"
    flag.write_bytes(damaged)

    shown = await tool_fn(action="get", protocol="bgp")
    appended = await _append(tool_fn)

    assert (shown["success"], shown["active"]) == (True, False), shown
    assert "workflow" not in shown
    assert appended["success"] is True, appended
    [row] = yaml.safe_load(_journal(state_dir).read_text())
    assert (row["workflow"], row["phase"]) == (None, None)
    assert flag.read_bytes() == damaged


@UNREADABLE_VALUES
@pytest.mark.asyncio
async def test_a_set_writes_over_an_unreadable_flag(bgp_tool, value):
    """No end is recorded: the file does not say which workflow it named."""
    tool_fn, state_dir = bgp_tool
    damaged = b"workflow: " + value
    flag = state_dir / "active-workflow"
    flag.write_bytes(damaged)

    result = await tool_fn(action="set", workflow="build", phase="2", protocol="bgp")

    assert result["success"] is True, result
    assert result["phase_transition"] is None
    assert yaml.safe_load(flag.read_text())["workflow"] == "build"
    assert [p.name for p in state_dir.iterdir()] == ["active-workflow"]


@UNREADABLE_VALUES
@pytest.mark.asyncio
async def test_a_clear_removes_an_unreadable_flag(bgp_tool, value):
    tool_fn, state_dir = bgp_tool
    (state_dir / "active-workflow").write_bytes(b"workflow: " + value)

    result = await tool_fn(action="clear", outcome="abandoned", protocol="bgp")

    assert result["success"] is True, result
    assert (result["ended"], result["journal_event_ids"]) == (False, [])
    assert list(state_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# a journal nested too deep loads, but YAML cannot write it back
# ---------------------------------------------------------------------------

#: The loader and the dumper each recurse once per level; the dumper runs out first.
_TOO_DEEP_TO_WRITE = 360


def _too_deep_to_write() -> str:
    return "- payload: " + "[" * _TOO_DEEP_TO_WRITE + "]" * _TOO_DEEP_TO_WRITE + "\n"


async def _assert_still_read(tool_fn, rows: int = 1) -> None:
    shown = await tool_fn(action="get_journal", protocol="bgp")
    assert (shown["success"], shown["total"]) == (True, rows), shown


@pytest.mark.parametrize("write", ["an append", "a phase change"])
@pytest.mark.asyncio
async def test_a_write_moves_a_journal_it_cannot_write_back_aside(bgp_tool, write):
    tool_fn, state_dir = bgp_tool
    # The deep row is not the last one: rows written after it could be written back.
    deep = _too_deep_to_write() + yaml.safe_dump([_entry(1)])
    await tool_fn(action="set", workflow="refine", phase="1", protocol="bgp")
    _journal(state_dir).write_text(deep)
    await _assert_still_read(tool_fn, rows=2)

    if write == "an append":
        result = await _append(tool_fn)
        assert (result["journal_size"], result["rotated"]) == (1, False), result
    else:
        result = await tool_fn(
            action="set", workflow="refine", phase="2", protocol="bgp"
        )

    _assert_moved_aside(state_dir, deep.encode(), result)
    [warning] = result["warnings"]
    assert warning.startswith(
        f"[ivy-journal] journal at {_journal(state_dir)} nests too deep to be "
        "written back: maximum recursion depth exceeded"
    )
    assert warning.endswith(" and started a fresh journal -- recover it by hand")


def _failed_on_its_depth(result) -> bool:
    """Whether the call answers with the fault of a row that nests too deep."""
    if not isinstance(result, CallToolResult):
        return False
    [block] = result.content
    assert result.isError and "maximum recursion depth exceeded" in block.text, block
    return True


@pytest.mark.asyncio
async def test_a_row_too_deep_to_write_leaves_the_journal_in_place(bgp_tool):
    """The fault is the new row's: a journal that can be written back stays."""
    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_text(yaml.safe_dump([_entry(1)]))
    before = _journal(state_dir).read_bytes()
    deep: list = []
    for _ in range(_TOO_DEEP_TO_WRITE):
        deep = [deep]

    result = await tool_fn(
        action="append_journal",
        event_type="progress",
        state={"detail": deep},
        protocol="bgp",
    )

    assert _failed_on_its_depth(result)
    assert _journal(state_dir).read_bytes() == before
    assert not list(state_dir.glob("workflow-journal.yaml.corrupt-*"))


@pytest.mark.parametrize("before", ["healthy", "none", "nested too deep"])
@pytest.mark.asyncio
async def test_a_deep_row_lands_or_leaves_the_journal_as_it_was(bgp_tool, before):
    """At every depth; and only a journal at fault itself is moved aside."""
    tool_fn, state_dir = bgp_tool
    journal = _journal(state_dir)
    text = {
        "healthy": yaml.safe_dump([_entry(i) for i in range(5)]),
        "none": "",
        "nested too deep": _too_deep_to_write(),
    }[before]
    kept = 5 if before == "healthy" else 0
    landed = set()
    for depth in range(280, 340):
        for left in state_dir.iterdir():
            left.unlink()
        if text:
            journal.write_text(text)
        detail: list = []
        for _ in range(depth):
            detail = [detail]

        result = await tool_fn(
            action="append_journal",
            event_type="progress",
            state={"detail": detail},
            protocol="bgp",
        )
        if _failed_on_its_depth(result):
            landed.add(False)
            assert not list(state_dir.glob("workflow-journal.yaml.corrupt-*")), depth
            assert (journal.read_text() if journal.exists() else "") == text, depth
        else:
            landed.add(True)
            assert result["journal_size"] == kept + 1, depth
            aside = list(state_dir.glob("workflow-journal.yaml.corrupt-*"))
            assert len(aside) == (before == "nested too deep"), depth
            # What landed can be written back: the next append moves nothing.
            assert (await _append(tool_fn))["journal_size"] == kept + 2, depth
    assert landed == {True, False}, "the depths must reach past the last that lands"


@pytest.mark.asyncio
async def test_a_rotation_that_cannot_write_the_kept_half_changes_nothing(
    bgp_tool, monkeypatch
):
    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_text(yaml.safe_dump([_entry(i) for i in range(200)]))
    real_dump = yaml.safe_dump

    def _kept_half_nests_too_deep(data, *args, **kwargs):
        if len(data) == 101:
            raise RecursionError("maximum recursion depth exceeded")
        return real_dump(data, *args, **kwargs)

    monkeypatch.setattr(yaml, "safe_dump", _kept_half_nests_too_deep)

    result = await _append(tool_fn)

    assert (result["success"], result["rotated"]) == (True, False), result
    assert result["journal_size"] == 201
    assert len(yaml.safe_load(_journal(state_dir).read_text())) == 201
    assert not (state_dir / "journal-archive").exists()
    [warning] = result["warnings"]
    assert warning.startswith(
        f"[ivy-journal] skipping rotation: the journal at {_journal(state_dir)} or "
    )


@pytest.mark.asyncio
async def test_a_rotation_onto_an_archive_it_cannot_write_back_is_skipped(bgp_tool):
    tool_fn, state_dir = bgp_tool
    entries = yaml.safe_dump([_entry(i) for i in range(200)])
    _journal(state_dir).write_text(entries)
    assert (await _append(tool_fn))["rotated"] is True
    [archive] = (state_dir / "journal-archive").iterdir()
    archive.write_text(_too_deep_to_write())
    _journal(state_dir).write_text(entries)

    result = await _append(tool_fn)

    assert (result["success"], result["rotated"]) == (True, False), result
    assert result["journal_size"] == 201
    assert archive.read_text() == _too_deep_to_write()
    [warning] = result["warnings"]
    assert warning.startswith(
        f"[ivy-journal] skipping rotation: the journal at {_journal(state_dir)} or "
        f"its archive {archive.name} nests too deep to be written back: "
    )


@pytest.mark.asyncio
async def test_an_empty_id_is_no_id_in_a_rotation(bgp_tool):
    """Two rows with an empty id are two rows; one equal to an archived row is it."""
    tool_fn, state_dir = bgp_tool
    held, other = (_entry(i) | {"event_id": ""} for i in range(2))
    named = [_entry(i) for i in range(2, 202)]
    # The append makes 201 rows, and the older hundred is archived.
    for rows in ([held, *named[:199]], [held, other, *named[:198]]):
        _journal(state_dir).write_text(yaml.safe_dump(rows))
        assert (await _append(tool_fn))["rotated"] is True

    [archive] = (state_dir / "journal-archive").iterdir()
    assert yaml.safe_load(archive.read_text()) == [held, *named[:99], other]


# ---------------------------------------------------------------------------
# a journal that cannot be reached, or a link that leads nowhere, is no missing file
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_journal_names_a_journal_it_cannot_reach(bgp_tool):
    tool_fn, state_dir = bgp_tool
    _journal(state_dir).symlink_to(_journal(state_dir))

    result = await tool_fn(action="get_journal", protocol="bgp")

    assert result["success"] is False, result
    assert result["message"].startswith(
        f"cannot read journal at {_journal(state_dir)}: "
    )


@pytest.mark.asyncio
async def test_no_journal_is_read_in_a_state_folder_reached_by_a_link(bgp_tool):
    """A store leads into itself alone, wherever else in the protocol the link goes."""
    tool_fn, state_dir = bgp_tool
    state_dir.symlink_to(state_dir.rename(state_dir.with_name("real")))

    result = await tool_fn(action="get_journal", protocol="bgp")

    assert result["success"] is False, result
    assert "leads out of the protocol's own .panther-ivy" in result["message"]


@pytest.mark.asyncio
async def test_no_append_lands_in_a_state_folder_reached_by_a_link(bgp_tool):
    tool_fn, state_dir = bgp_tool
    real = state_dir.rename(state_dir.with_name("real"))
    state_dir.symlink_to(real)

    result = await _append(tool_fn)

    assert result["success"] is False, result
    assert "put in its place what it leads to" in result["message"]
    assert state_dir.is_symlink()
    assert list(real.iterdir()) == []


@pytest.mark.asyncio
async def test_get_journal_names_a_journal_link_that_leads_nowhere(bgp_tool):
    tool_fn, state_dir = bgp_tool
    link = _journal(state_dir)
    link.symlink_to(link.with_name("gone"))

    result = await tool_fn(action="get_journal", protocol="bgp")

    assert result["success"] is False, result
    assert result["message"].startswith(
        f"cannot read journal at {_journal(state_dir)}: "
    )
    assert link.is_symlink()


@BROKEN_FOLDERS
@pytest.mark.parametrize(
    "call",
    [
        {"action": "set", "workflow": "build", "phase": "1"},
        {"action": "clear", "outcome": "completed"},
        {"action": "append_journal", "event_type": "progress", "state": "{}"},
        {"action": "set_build", "state": {"stage": "compiled"}},
        {
            "action": "record",
            "act": "open_ticket",
            "state": {"kind": "work", "text": "a ticket"},
        },
        {"action": "dossier"},
    ],
    ids=lambda call: call["action"],
)
@pytest.mark.asyncio
async def test_a_write_names_what_stands_in_the_state_folders_place(
    bgp_tool, call, shape, fault, remedy
):
    tool_fn, state_dir = bgp_tool
    state_dir.rmdir()
    broken_folder(state_dir, shape)
    before = sorted(state_dir.parent.iterdir())

    result = await tool_fn(protocol="bgp", **call)

    assert result["success"] is False, result
    assert result["message"] == (
        f"{state_dir} {fault}, so nothing can be filed in the home of protocol "
        f"'bgp'. {remedy}. Nothing was written."
    )
    assert sorted(state_dir.parent.iterdir()) == before


@pytest.mark.asyncio
async def test_a_build_state_link_that_leads_nowhere_is_not_written_over(bgp_tool):
    tool_fn, state_dir = bgp_tool
    link = state_dir / "build-state.yaml"
    link.symlink_to(state_dir / "gone.yaml")

    shown = await tool_fn(action="get_build", protocol="bgp")
    written = await tool_fn(
        action="set_build", state={"stage": "compiled"}, protocol="bgp"
    )

    assert (shown["success"], shown["has_build"]) == (True, False), shown
    assert written["success"] is False, written
    assert written["message"] == (
        f"set_build refuses to write over build-state.yaml: {link} is a link that "
        "leads nowhere, so the hand-kept blocks behind it would be lost. Repair or "
        "remove the link. Nothing was written."
    )
    assert link.readlink() == state_dir / "gone.yaml"
    assert list(state_dir.iterdir()) == [link]


@pytest.mark.asyncio
async def test_an_append_moves_a_journal_link_that_leads_nowhere_aside(bgp_tool):
    tool_fn, state_dir = bgp_tool
    gone = state_dir / "gone.yaml"
    _journal(state_dir).symlink_to(gone)

    result = await _append(tool_fn)

    assert result["success"] is True, result
    [kept] = state_dir.glob("workflow-journal.yaml.corrupt-*")
    assert kept.readlink() == gone
    assert not _journal(state_dir).is_symlink()
    assert len(yaml.safe_load(_journal(state_dir).read_text())) == 1
    assert any(kept.name in w for w in result["warnings"]), result


def _earlier_day(archive: Path, days: int) -> Path:
    """Rename today's *archive* to the day *days* before; its write time stays."""
    day = datetime.strptime(archive.stem, "%Y-%m-%d") - timedelta(days)
    return archive.rename(archive.with_name(f"{day:%Y-%m-%d}.yaml"))


async def _failed_rotation(tool_fn, state_dir: Path, monkeypatch, days: int) -> Path:
    """Append where the kept half cannot be written, *days* ago; return the archive."""
    journal, replace = _journal(state_dir), os.replace
    written = []

    def refused(src, dst, *args, **kwargs):
        # The first write of the journal is the append, the second the rotation's.
        if str(dst) == str(journal):
            written.append(dst)
            if len(written) == 2:
                raise OSError("no space left")
        return replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as broken:
        broken.setattr(os, "replace", refused)
        with contextlib.suppress(OSError):
            await _append(tool_fn)
    assert len(written) == 2
    archive = _earlier_day(max((state_dir / "journal-archive").iterdir()), days)
    # Written in the second of the append, on a file system that keeps whole seconds.
    appended = yaml.safe_load(journal.read_text())[-1]["ts"]
    seconds = int(datetime.fromisoformat(appended).timestamp())
    os.utime(archive, (seconds, seconds))
    return archive


def _ids(path: Path) -> list[str]:
    return [row["event_id"] for row in yaml.safe_load(path.read_text())]


@pytest.mark.parametrize("failed_days", [(1,), (3, 1)], ids=["one-day", "two-days"])
@pytest.mark.asyncio
async def test_a_rotation_on_a_later_day_archives_each_row_once(
    bgp_tool, monkeypatch, failed_days
):
    """An earlier day's archive holds the rows, and the journal still does."""
    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_text(yaml.safe_dump([_entry(i) for i in range(200)]))
    earlier = [
        await _failed_rotation(tool_fn, state_dir, monkeypatch, days)
        for days in failed_days
    ]
    rows = _ids(_journal(state_dir))

    result = await _append(tool_fn)

    assert result["rotated"] is True, result
    assert "warnings" not in result
    archives = sorted((state_dir / "journal-archive").iterdir())
    archived = [event_id for path in archives for event_id in _ids(path)]
    split_at = (len(rows) + 1) // 2
    assert archived == rows[:split_at]
    assert _ids(_journal(state_dir))[:-1] == rows[split_at:]
    assert set(earlier) <= set(archives)


@pytest.fixture
def west_of_utc(monkeypatch):
    """A local time five hours behind UTC."""
    with monkeypatch.context() as zone:
        zone.setenv("TZ", "EST5")
        time.tzset()
        yield
    time.tzset()


@pytest.mark.parametrize("ts", ["not a time", None], ids=["no-time", "no-time-zone"])
@pytest.mark.usefixtures("west_of_utc")
@pytest.mark.asyncio
async def test_a_failed_rotation_shows_by_a_newest_row_with(bgp_tool, monkeypatch, ts):
    """The row that tells the age has a ``ts`` written by hand; no row is doubled."""
    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_text(yaml.safe_dump([_entry(i) for i in range(200)]))
    await _failed_rotation(tool_fn, state_dir, monkeypatch, 1)
    rows = yaml.safe_load(_journal(state_dir).read_text())
    rows[-1]["ts"] = ts or rows[-1]["ts"].removesuffix("+00:00")
    _journal(state_dir).write_text(yaml.safe_dump(rows))

    assert (await _append(tool_fn))["rotated"] is True

    archives = sorted((state_dir / "journal-archive").iterdir())
    archived = [event_id for path in archives for event_id in _ids(path)]
    assert archived == [row["event_id"] for row in rows[: (len(rows) + 1) // 2]]


@pytest.mark.asyncio
async def test_a_rotation_with_nothing_left_to_archive_writes_no_archive(
    bgp_tool, monkeypatch
):
    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_text(yaml.safe_dump([_entry(i) for i in range(201)]))
    archive = await _failed_rotation(tool_fn, state_dir, monkeypatch, 1)
    held = _ids(archive)
    # The last row goes by hand, so the older half is what the archive holds.
    rows = yaml.safe_load(_journal(state_dir).read_text())[:-1]
    _journal(state_dir).write_text(yaml.safe_dump(rows))

    assert (await _append(tool_fn))["rotated"] is True

    assert list((state_dir / "journal-archive").iterdir()) == [archive]
    assert _ids(archive) == held


@pytest.mark.parametrize("failed", [False, True], ids=["whole", "failed"])
@pytest.mark.asyncio
async def test_a_rotation_reads_an_earlier_archive_only_after_a_failed_one(
    bgp_tool, monkeypatch, failed
):
    """The earlier archive cannot be read, so a warning shows that it was tried."""
    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_text(yaml.safe_dump([_entry(i) for i in range(200)]))
    if failed:
        earlier = await _failed_rotation(tool_fn, state_dir, monkeypatch, 1)
    else:
        assert (await _append(tool_fn))["rotated"] is True
        (archive,) = (state_dir / "journal-archive").iterdir()
        earlier = _earlier_day(archive, 1)
        now = datetime.now(timezone.utc)
        # Older than the rows added since, and younger than the rows it left behind.
        os.utime(earlier, (now.timestamp() - 3, now.timestamp() - 3))
        rows = yaml.safe_load(_journal(state_dir).read_text())
        rows += [_entry(i) | {"ts": now.isoformat()} for i in range(300, 399)]
        _journal(state_dir).write_text(yaml.safe_dump(rows))
    written = earlier.stat()
    earlier.write_text(_CORRUPT)
    os.utime(earlier, ns=(written.st_atime_ns, written.st_mtime_ns))

    result = await _append(tool_fn)

    assert result["rotated"] is True, result
    assert earlier.read_text() == _CORRUPT
    assert [str(earlier) in warning for warning in result.get("warnings", [])] == (
        [True] if failed else []
    )


@pytest.mark.asyncio
async def test_a_rotation_goes_on_where_no_earlier_archive_can_be_listed(
    bgp_tool, monkeypatch
):
    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_text(yaml.safe_dump([_entry(i) for i in range(200)]))
    folder = state_dir / "journal-archive"
    folder.mkdir()
    deny_listing(monkeypatch, folder)

    result = await _append(tool_fn)

    assert result["rotated"] is True, result
    (warning,) = result["warnings"]
    assert warning.startswith("[ivy-journal] earlier archives not compared: ")


@pytest.mark.parametrize("linked", ["archive", "folder"])
@pytest.mark.asyncio
async def test_an_append_leaves_an_archive_link_that_leads_nowhere(bgp_tool, linked):
    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_text(yaml.safe_dump([_entry(i) for i in range(200)]))
    archive_dir = state_dir / "journal-archive"
    links = [archive_dir]
    if linked == "archive":
        archive_dir.mkdir()
        # Tomorrow's too: the day may change before the append reads it.
        today = datetime.now(timezone.utc)
        days = (today, today + timedelta(1))
        links = [archive_dir / f"{day:%Y-%m-%d}.yaml" for day in days]
    for link in links:
        link.symlink_to(link.with_name("gone"))

    result = await _append(tool_fn)

    assert result["success"] is True, result
    assert (result["journal_size"], result["rotated"]) == (201, False)
    assert any("skipping rotation" in w for w in result["warnings"]), result
    assert all(link.is_symlink() for link in links)
    assert not any(link.exists() for link in links)


@pytest.mark.asyncio
async def test_the_three_state_files_are_read_as_utf_8(bgp_tool, monkeypatch):
    """Whatever the locale: here every other text file is opened as Latin-1."""
    import ivy_lsp.mcp.tools.workflow_state as ws

    def _latin_1_open(file, mode="r", **kwargs):
        if "b" not in mode:
            kwargs.setdefault("encoding", "latin-1")
        return open(file, mode, **kwargs)

    tool_fn, state_dir = bgp_tool
    _journal(state_dir).write_bytes("- type: café\n".encode())
    (state_dir / "build-state.yaml").write_bytes("stage: café\n".encode())
    (state_dir / "active-workflow").write_bytes("workflow: café\n".encode())
    monkeypatch.setattr(ws, "open", _latin_1_open, raising=False)

    journal = await tool_fn(action="get_journal", protocol="bgp")
    build = await tool_fn(action="get_build", protocol="bgp")
    flag = await tool_fn(action="get", protocol="bgp")
    await _append(tool_fn)

    assert journal["entries"] == [{"type": "café"}]
    assert build["state"] == {"stage": "café"}
    assert flag["workflow"] == "café"
    assert yaml.safe_load(_journal(state_dir).read_text())[-1]["workflow"] == "café"


# ---------------------------------------------------------------------------
# A state folder the system keeps closed, and a read of one that is broken
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("made", [True, False], ids=["folder", "home"])
@pytest.mark.parametrize(
    "call",
    [
        {"action": "set", "workflow": "build", "phase": "1"},
        {"action": "clear", "outcome": "completed"},
        {"action": "append_journal", "event_type": "progress", "state": "{}"},
        {"action": "set_build", "state": {"stage": "compiled"}},
        {
            "action": "record",
            "act": "open_effort",
            "state": {"goal": "a goal", "by": "user", "record_id": "q-1"},
        },
        {"action": "dossier"},
    ],
    ids=lambda call: call["action"],
)
@pytest.mark.asyncio
async def test_a_write_names_the_folder_it_may_not_write_in(
    bgp_tool, monkeypatch, call, made
):
    tool_fn, state_dir = bgp_tool
    folder = state_dir if made else state_dir.parent
    if not made:
        state_dir.rmdir()
    deny_writing(monkeypatch, folder)

    result = await tool_fn(protocol="bgp", **call)

    assert result["success"] is False, result
    assert result["message"] == (
        f"{folder} cannot be written to, so nothing can be filed in the home of "
        "protocol 'bgp'. Change its permissions or unlock it. Nothing was written."
    )
    assert list(state_dir.parent.rglob("*")) == ([state_dir] if made else [])


@BROKEN_FOLDERS
@pytest.mark.parametrize("action", ["get", "get_build", "get_journal"])
@pytest.mark.asyncio
async def test_a_read_names_what_stands_in_the_state_folders_place(
    bgp_tool, action, shape, fault, remedy
):
    tool_fn, state_dir = bgp_tool
    state_dir.rmdir()
    broken_folder(state_dir, shape)

    result = await tool_fn(action=action, protocol="bgp")

    assert result["success"] is False, result
    assert result["message"] == (
        f"{state_dir} {fault}, so nothing in the home of protocol 'bgp' can be read. "
        f"{remedy}."
    )


@pytest.mark.parametrize("closed", ["folder", "home"])
@pytest.mark.parametrize("action", ["get", "get_build", "get_journal", "standing"])
@pytest.mark.asyncio
async def test_a_read_names_the_folder_it_may_not_enter(
    bgp_tool, monkeypatch, action, closed
):
    tool_fn, state_dir = bgp_tool
    (state_dir / "active-workflow").write_text("workflow: build\n")
    (state_dir / "build-state.yaml").write_text("stage: compiled\n")
    folder = state_dir if closed == "folder" else state_dir.parent
    deny_entering(monkeypatch, folder)

    result = await tool_fn(action=action, protocol="bgp")

    assert result["success"] is False, result
    assert result["message"] == (
        f"{folder} cannot be entered, so nothing in the home of protocol 'bgp' "
        "can be read. Change its permissions."
    )


@pytest.mark.parametrize("action", ["get", "get_build", "get_journal"])
@pytest.mark.asyncio
async def test_a_read_without_a_protocol_names_the_workspaces_home(tmp_path, action):
    home = tmp_path / "protocol-testing" / "bgp"
    home.mkdir(parents=True)
    broken_folder(home / ".panther-ivy", "a file")
    workspace = MagicMock(active_group="bgp")
    tool_fn = _register_and_capture(MockToolContext(str(tmp_path), workspace))

    result = await tool_fn(action=action)

    assert result["success"] is False, result
    assert "nothing in the home of protocol 'bgp' can be read" in result["message"]


@pytest.mark.asyncio
async def test_a_home_with_no_state_folder_is_read_as_one_with_nothing_in_it(bgp_tool):
    tool_fn, state_dir = bgp_tool
    state_dir.rmdir()

    flag = await tool_fn(action="get", protocol="bgp")
    build = await tool_fn(action="get_build", protocol="bgp")

    assert (flag["success"], flag["active"]) == (True, False)
    assert (build["success"], build["has_build"]) == (True, False)
    assert not state_dir.exists()
