"""The Language Server's start: its session's selection, else the starting workspace.

``WorkspaceContext.load_active_workspace(session_id)`` restores the selection
file in the session's own Session folder under this workspace root; with no
file the session never chose, and takes the starting workspace resolved
against this root's groups. The root-wide ``.ivy-workspace-state.json`` is
never read.
"""

from __future__ import annotations

import json

import pytest

from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace, selection_file_path
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig

GROUPS = {"quic": ["quic", "quic_tests"], "bgp": ["bgp", "bgp_tests"]}
OPTION = "CLAUDE_PLUGIN_OPTION_STARTING_WORKSPACE"


@pytest.fixture(autouse=True)
def _no_inherited_roots(monkeypatch):
    """The test's own root decides every path: nothing comes from the shell."""
    for name in (
        "IVY_OBSERVABILITY_DIR",
        "IVY_WORKSPACE_ROOT",
        "IVY_STARTING_WORKSPACE",
        OPTION,
    ):
        monkeypatch.delenv(name, raising=False)


def _make_workspace_context(tmp_path, groups: dict | None = None) -> WorkspaceContext:
    """Create a minimal WorkspaceContext (without loading any index)."""
    ws_root = str(tmp_path)
    return WorkspaceContext(
        workspace_root=ws_root,
        project_type="fallback",
        workspace_config=WorkspaceConfig(
            workspace_root=ws_root,
            detected_by="fallback",
            workspace_groups=dict(groups or {}),
        ),
    )


def _save(tmp_path, session_id: str, ws: ActiveWorkspace) -> None:
    path = selection_file_path(session_id, str(tmp_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    ws.save(str(path))


def _explicit(group: str) -> ActiveWorkspace:
    return ActiveWorkspace(
        active_group=group,
        active_layers=set(GROUPS[group]),
        active_tests=[],
        granularity="protocol",
        set_by="explicit",
    )


class TestWorkspaceContextHasActiveWorkspace:
    """WorkspaceContext.__init__ always populates active_workspace as cleared."""

    def test_default_is_cleared(self, tmp_path):
        """A freshly constructed WorkspaceContext has active_workspace = cleared()."""
        ctx = _make_workspace_context(tmp_path)

        assert hasattr(ctx, "active_workspace")
        assert isinstance(ctx.active_workspace, ActiveWorkspace)
        assert ctx.active_workspace.is_set() is False
        assert ctx.active_workspace.set_by == "cleared"

    def test_active_workspace_attribute_exists_after_load(self, tmp_path, monkeypatch):
        """WorkspaceContext.load() produces a context with active_workspace set."""
        # Place a .ivyworkspace marker so detection doesn't wander
        marker = {
            "version": 3,
            "workspace_layers": [{"id": "default", "include_paths": []}],
        }
        (tmp_path / ".ivyworkspace").write_text(json.dumps(marker))
        monkeypatch.delenv("IVY_LSP_WORKSPACE_HINT", raising=False)

        ctx = WorkspaceContext.load(str(tmp_path))

        assert hasattr(ctx, "active_workspace")
        assert isinstance(ctx.active_workspace, ActiveWorkspace)


class TestTheSessionsOwnSelection:
    def test_the_sessions_file_is_restored(self, tmp_path, monkeypatch):
        monkeypatch.setenv(OPTION, "bgp")
        _save(tmp_path, "s1", _explicit("quic"))
        ctx = _make_workspace_context(tmp_path, GROUPS)

        ctx.load_active_workspace("s1")

        assert ctx.active_workspace.active_group == "quic"
        assert ctx.active_workspace.set_by == "explicit"

    def test_a_cleared_file_stays_cleared(self, tmp_path, monkeypatch):
        monkeypatch.setenv(OPTION, "bgp")
        _save(tmp_path, "s1", ActiveWorkspace.cleared())
        ctx = _make_workspace_context(tmp_path, GROUPS)

        ctx.load_active_workspace("s1")

        assert ctx.active_workspace.is_set() is False
        assert ctx.active_workspace.set_by == "cleared"

    def test_another_sessions_file_is_not_read(self, tmp_path):
        _save(tmp_path, "other", _explicit("quic"))
        ctx = _make_workspace_context(tmp_path, GROUPS)

        ctx.load_active_workspace("s1")

        assert ctx.active_workspace.is_set() is False


class TestTheStartingWorkspace:
    def test_with_no_file_the_root_groups_resolve_it(self, tmp_path, monkeypatch):
        monkeypatch.setenv(OPTION, "bgp")
        ctx = _make_workspace_context(tmp_path, GROUPS)

        ctx.load_active_workspace("s1")

        assert ctx.active_workspace.active_group == "bgp"
        assert ctx.active_workspace.active_layers == {"bgp", "bgp_tests"}
        assert ctx.active_workspace.set_by == "starting_workspace"

    def test_a_group_this_root_lacks_is_none(self, tmp_path, monkeypatch):
        monkeypatch.setenv(OPTION, "bgp")
        ctx = _make_workspace_context(tmp_path, {"quic": GROUPS["quic"]})

        ctx.load_active_workspace("s1")

        assert ctx.active_workspace.is_set() is False

    def test_with_no_session_it_is_taken(self, tmp_path, monkeypatch):
        monkeypatch.setenv(OPTION, "bgp")
        ctx = _make_workspace_context(tmp_path, GROUPS)

        ctx.load_active_workspace(None)

        assert ctx.active_workspace.active_group == "bgp"

    def test_the_root_file_is_never_read(self, tmp_path):
        (tmp_path / ".ivy-workspace-state.json").write_text(
            json.dumps(
                {
                    "active_group": "quic",
                    "active_layers": ["quic", "quic_tests"],
                    "granularity": "protocol",
                    "set_by": "explicit",
                }
            )
        )
        ctx = _make_workspace_context(tmp_path, GROUPS)

        ctx.load_active_workspace("s1")

        assert ctx.active_workspace.is_set() is False
