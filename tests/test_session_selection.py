"""A session's workspace selection: its file, the starting workspace, and a start's restore.

Each session keeps its own selection in ``workspace.json`` at the top level of
its Session folder. A start reads that file; a session with no file never
chose, and starts from the starting workspace (``IVY_STARTING_WORKSPACE``, then
the plugin option ``starting_workspace``), resolved against the workspace
root's groups; with none set, no workspace. The root-wide
``.ivy-workspace-state.json`` has no reader.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from ivy_lsp.core.workspace.active_workspace import (
    SELECTION_FILE_NAME,
    ActiveWorkspace,
    restore_session_selection,
    selection_file_path,
)
from ivy_lsp.infra.config import starting_workspace
from tests.helpers.session_rows import enable_session_rows, read_rows, rows_of

pytestmark = pytest.mark.unit

FIXTURE = Path(__file__).parent / "fixtures" / "selection-file-paths.json"

GROUPS = {"bgp": ["bgp_stack", "bgp_tests"], "apt": ["apt_stack"]}
VARIABLE = "IVY_STARTING_WORKSPACE"
OPTION = "CLAUDE_PLUGIN_OPTION_STARTING_WORKSPACE"
BY_OPTION = "the plugin option starting_workspace"


@pytest.fixture(autouse=True)
def _no_inherited_roots(monkeypatch):
    """A test's own arguments decide every path: nothing comes from the shell."""
    for name in ("IVY_OBSERVABILITY_DIR", "IVY_WORKSPACE_ROOT", VARIABLE, OPTION):
        monkeypatch.delenv(name, raising=False)


def _saved(root: Path, session_id: str, ws: ActiveWorkspace) -> Path:
    path = selection_file_path(session_id, str(root))
    path.parent.mkdir(parents=True, exist_ok=True)
    ws.save(str(path))
    return path


def _explicit(group: str) -> ActiveWorkspace:
    return ActiveWorkspace(
        active_group=group,
        active_layers=set(GROUPS[group]),
        active_tests=[],
        granularity="protocol",
        set_by="explicit",
    )


# --- the path, pinned by the fixture both sides read ---------------------------


def test_the_file_is_named_workspace_json():
    assert SELECTION_FILE_NAME == "workspace.json"


def _fixture_rows() -> list[dict]:
    return json.loads(FIXTURE.read_text())["rows"]


@pytest.mark.parametrize("row", _fixture_rows(), ids=lambda r: r["case"])
def test_the_path_is_the_fixtures(row, monkeypatch):
    """Every row: the session, the redirect if any, the root -> the expected path."""
    if row["observability_dir"] is not None:
        monkeypatch.setenv("IVY_OBSERVABILITY_DIR", row["observability_dir"])
    path = selection_file_path(row["session_id"], row["workspace_root"])
    assert str(path) == row["expected"]


def test_the_fixture_has_a_row_for_each_way_a_folder_is_found():
    cases = {row["case"] for row in _fixture_rows()}
    assert {"under the workspace root", "under the observability redirect"} <= cases


# --- the engine's reader of the option -----------------------------------------


@pytest.mark.parametrize(
    ("variable", "option", "expected"),
    [
        (None, None, ("", "")),
        (None, "bgp", ("bgp", BY_OPTION)),
        ("apt", None, ("apt", VARIABLE)),
        ("apt", "bgp", ("apt", VARIABLE)),
        (" \t\n", "bgp", ("bgp", BY_OPTION)),
        (None, " \r\f\v ", ("", "")),
        ("  apt \n", None, ("apt", VARIABLE)),
        (" apt ", None, (" apt ", VARIABLE)),
        (None, " bgp ", (" bgp ", BY_OPTION)),
    ],
)
def test_the_variable_decides_before_the_option(variable, option, expected):
    env = {}
    if variable is not None:
        env[VARIABLE] = variable
    if option is not None:
        env[OPTION] = option
    assert starting_workspace(env) == expected


def test_the_reader_takes_the_process_environment_by_default(monkeypatch):
    monkeypatch.setenv(OPTION, "bgp")
    assert starting_workspace() == ("bgp", BY_OPTION)


# --- the file's three states ------------------------------------------------------


def test_no_file_is_never_chose(tmp_path):
    assert ActiveWorkspace.load(str(tmp_path / SELECTION_FILE_NAME)) is None


def test_a_cleared_file_is_none_chosen(tmp_path):
    path = tmp_path / SELECTION_FILE_NAME
    ActiveWorkspace.cleared().save(str(path))
    loaded = ActiveWorkspace.load(str(path))
    assert loaded is not None
    assert loaded.set_by == "cleared"
    assert not loaded.is_set()


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", '{"active_layers": 7}'])
def test_an_unreadable_file_is_never_chose_and_warned(tmp_path, caplog, content):
    path = tmp_path / SELECTION_FILE_NAME
    path.write_text(content)
    with caplog.at_level(logging.WARNING):
        assert ActiveWorkspace.load(str(path)) is None
    assert str(path) in caplog.text


# --- a start's restore ------------------------------------------------------------


def test_a_start_restores_the_sessions_own_file(tmp_path, monkeypatch):
    monkeypatch.setenv(OPTION, "bgp")
    _saved(tmp_path, "s1", _explicit("apt"))
    ws = restore_session_selection(str(tmp_path), GROUPS, "s1")
    assert (ws.active_group, ws.set_by) == ("apt", "explicit")


def test_a_cleared_file_stays_cleared_whatever_the_starting_workspace(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(OPTION, "bgp")
    _saved(tmp_path, "s1", ActiveWorkspace.cleared())
    ws = restore_session_selection(str(tmp_path), GROUPS, "s1")
    assert ws.set_by == "cleared"
    assert not ws.is_set()


def test_with_no_file_the_session_takes_the_starting_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv(OPTION, "bgp")
    ws = restore_session_selection(str(tmp_path), GROUPS, "s1")
    assert ws.active_group == "bgp"
    assert ws.active_layers == set(GROUPS["bgp"])
    assert ws.granularity == "protocol"
    assert ws.set_by == "starting_workspace"
    assert ws.source == BY_OPTION
    # Taking the starting workspace is not a choice: nothing is written.
    assert not selection_file_path("s1", str(tmp_path)).exists()


def test_another_sessions_file_is_not_read(tmp_path, monkeypatch):
    monkeypatch.setenv(OPTION, "bgp")
    _saved(tmp_path, "other", _explicit("apt"))
    ws = restore_session_selection(str(tmp_path), GROUPS, "s1")
    assert ws.active_group == "bgp"


def test_an_unreadable_file_takes_the_starting_workspace(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(OPTION, "bgp")
    path = selection_file_path("s1", str(tmp_path))
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    with caplog.at_level(logging.WARNING):
        ws = restore_session_selection(str(tmp_path), GROUPS, "s1")
    assert ws.active_group == "bgp"
    assert str(path) in caplog.text


def test_an_unknown_group_is_none_and_warned(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(VARIABLE, "xyz")
    with caplog.at_level(logging.WARNING):
        ws = restore_session_selection(str(tmp_path), GROUPS, "s1")
    assert ws.active_group is None
    assert not ws.is_set()
    assert ws.set_by == "starting_workspace"
    assert ws.source == VARIABLE
    assert ws.note == (
        "The starting workspace 'xyz' names no group of this workspace root, "
        "so no workspace is selected."
    )
    assert "'xyz'" in caplog.text and VARIABLE in caplog.text


def test_with_nothing_set_there_is_no_workspace(tmp_path):
    ws = restore_session_selection(str(tmp_path), GROUPS, "s1")
    assert ws.active_group is None
    assert not ws.is_set()
    assert ws.set_by == "starting_workspace"
    assert ws.source == ""
    assert "starting_workspace" in ws.note


def test_with_no_session_the_starting_workspace_is_taken(tmp_path, monkeypatch):
    monkeypatch.setenv(OPTION, "bgp")
    _saved(tmp_path, "s1", _explicit("apt"))
    ws = restore_session_selection(str(tmp_path), GROUPS, None)
    assert ws.active_group == "bgp"


def test_the_root_file_is_never_read(tmp_path, monkeypatch):
    (tmp_path / ".ivy-workspace-state.json").write_text(
        json.dumps(
            {
                "active_group": "apt",
                "active_layers": ["apt_stack"],
                "granularity": "protocol",
                "set_by": "explicit",
            }
        )
    )
    ws = restore_session_selection(str(tmp_path), GROUPS, "s1")
    assert ws.active_group is None
    ws = restore_session_selection(str(tmp_path), GROUPS, None)
    assert ws.active_group is None


def test_the_starting_workspace_fields_are_never_saved(tmp_path, monkeypatch):
    monkeypatch.setenv(OPTION, "bgp")
    ws = restore_session_selection(str(tmp_path), GROUPS, "s1")
    path = tmp_path / SELECTION_FILE_NAME
    ws.save(str(path))
    data = json.loads(path.read_text())
    assert "source" not in data and "note" not in data


# --- the MCP server's start -------------------------------------------------------


def _boot(tmp_path, monkeypatch, session_id, caplog):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from ivy_lsp.mcp import startup

    monkeypatch.setattr(
        "ivy_lsp.infra.observability.session.pinned_session_id", lambda: session_id
    )
    ctx = SimpleNamespace(
        workspace_groups=GROUPS, include_resolver=MagicMock(), active_workspace=None
    )
    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.startup"):
        startup._restore_workspace_at_boot(ctx, str(tmp_path))
    return ctx


def test_the_mcp_start_restores_the_sessions_file(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(OPTION, "bgp")
    _saved(tmp_path, "s1", _explicit("apt"))
    ctx = _boot(tmp_path, monkeypatch, "s1", caplog)
    assert ctx.active_workspace.active_group == "apt"
    ctx.include_resolver.set_active_workspace.assert_called_once_with({"apt_stack"})
    assert (
        "[MCP-WORKSPACE] Workspace selection at start: apt, this session's own choice"
        in caplog.text
    )


def test_the_mcp_start_names_the_selection_it_took_on_a_phase_row(
    tmp_path, monkeypatch, caplog
):
    # ivy-lsp-performance 04, R4's G16: a start-up row names the selection.
    enable_session_rows(monkeypatch, tmp_path / "rows")
    monkeypatch.setenv(OPTION, "bgp")
    _saved(tmp_path, "s1", _explicit("apt"))

    _boot(tmp_path, monkeypatch, "s1", caplog)

    rows = [
        row
        for events in (tmp_path / "rows" / "obs" / "sessions").glob("*/events.jsonl")
        for row in read_rows(events)
    ]
    ends = [
        r for r in rows_of(rows, "phase", "restore_workspace") if r["status"] != "start"
    ]
    assert [r["payload"]["active_workspace"] for r in ends] == [
        {"group": "apt", "layers": ["apt_stack"]}
    ]


def test_the_mcp_start_takes_the_starting_workspace(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(OPTION, "bgp")
    ctx = _boot(tmp_path, monkeypatch, "s1", caplog)
    assert ctx.active_workspace.set_by == "starting_workspace"
    ctx.include_resolver.set_active_workspace.assert_called_once_with(
        set(GROUPS["bgp"])
    )
    assert (
        "Workspace selection at start: bgp, the starting workspace from the plugin "
        "option starting_workspace; this session has chosen none" in caplog.text
    )


def test_the_mcp_start_with_a_cleared_file_filters_nothing(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv(OPTION, "bgp")
    _saved(tmp_path, "s1", ActiveWorkspace.cleared())
    ctx = _boot(tmp_path, monkeypatch, "s1", caplog)
    assert ctx.active_workspace.set_by == "cleared"
    ctx.include_resolver.set_active_workspace.assert_not_called()
    assert "start: none, this session's own choice" in caplog.text


def test_the_mcp_start_with_no_session_says_memory_only(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(OPTION, "bgp")
    ctx = _boot(tmp_path, monkeypatch, None, caplog)
    assert ctx.active_workspace.active_group == "bgp"
    assert "No session resolved, so a choice made now is kept in memory only." in (
        caplog.text
    )


def test_the_start_line_is_not_the_launchers_line(tmp_path, monkeypatch):
    """The launchers say ``Starting workspace: …``; a server says what it took."""
    from ivy_lsp.core.workspace.active_workspace import selection_at_start

    monkeypatch.setenv(OPTION, "bgp")
    ws = restore_session_selection(str(tmp_path), GROUPS, "s1")
    assert not selection_at_start(ws, "s1").startswith("Starting workspace")
