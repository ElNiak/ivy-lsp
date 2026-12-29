"""Tests for the ivy_workspace MCP tool.

Covers:
- set workspace at protocol level
- set workspace with unknown group -> error with available groups
- get workspace returns current state
- list workspaces returns available groups
- clear workspace resets state
- set workspace persists state file to disk
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.helpers.workflow_state_tool import MockToolContext

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

ROOT_STATE_FILENAME = ".ivy-workspace-state.json"
SESSION = "s1"
OPTION = "CLAUDE_PLUGIN_OPTION_STARTING_WORKSPACE"


@pytest.fixture(autouse=True)
def _pinned_session(monkeypatch):
    """Every test runs as session ``s1``, with no root or option from the shell."""
    from ivy_lsp.infra.observability.session import pin_session_id, reset_session_pin

    for name in (
        "IVY_OBSERVABILITY_DIR",
        "IVY_WORKSPACE_ROOT",
        "IVY_STARTING_WORKSPACE",
        OPTION,
    ):
        monkeypatch.delenv(name, raising=False)
    pin_session_id(SESSION, source="test")
    yield
    reset_session_pin()


def _session_file(tmp_path: Path, session_id: str = SESSION) -> Path:
    from ivy_lsp.core.workspace.active_workspace import selection_file_path

    return selection_file_path(session_id, str(tmp_path))


def _make_ctx(tmp_path: Path, groups: dict | None = None) -> MockToolContext:
    """Create a MockToolContext rooted at tmp_path with optional groups."""
    resolver = MagicMock()
    resolver.file_to_layer = {}
    ctx = MockToolContext(
        root=str(tmp_path),
        workspace_groups=groups or {},
        include_resolver=resolver,
    )
    return ctx


def _register_and_capture(ctx: MockToolContext):
    """Register workspace tools on a mock MCP and return the captured tool function."""
    from ivy_lsp.mcp.tools.workspace import register_workspace_tools

    mcp = MagicMock()
    tool_fn = None

    def capture_tool():
        def decorator(fn):
            nonlocal tool_fn
            tool_fn = fn
            return fn

        return decorator

    mcp.tool = capture_tool
    register_workspace_tools(mcp, ctx)
    assert tool_fn is not None, "ivy_workspace tool was not registered"
    return tool_fn


@pytest.fixture
def make_workspace_tool(tmp_path):
    """Factory fixture: create a MockToolContext and register the workspace tool."""

    def _factory(groups: dict | None = None):
        ctx = _make_ctx(tmp_path, groups)
        tool_fn = _register_and_capture(ctx)
        return tool_fn, ctx

    return _factory


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_workspace_protocol(make_workspace_tool):
    """Setting a workspace by protocol name activates the group's layers."""
    groups = {
        "quic": ["quic_stack", "quic_tests", "tls_stack"],
        "minip": ["minip_stack", "minip_tests"],
    }
    tool_fn, ctx = make_workspace_tool(groups)

    result = await tool_fn(action="set", group="quic")

    assert result["success"] is True
    assert set(result["active_layers"]) == {"quic_stack", "quic_tests", "tls_stack"}
    assert "files_in_scope" in result
    # Verify ctx was mutated (canonical source of truth for active_group/granularity)
    assert ctx.active_workspace is not None
    assert ctx.active_workspace.active_group == "quic"
    assert ctx.active_workspace.granularity == "protocol"


@pytest.mark.asyncio
async def test_set_workspace_unknown_group(make_workspace_tool):
    """Setting an unknown group returns an error listing available groups."""
    groups = {"quic": ["quic_stack"], "minip": ["minip_stack"]}
    tool_fn, ctx = make_workspace_tool(groups)

    result = await tool_fn(action="set", group="coap")

    assert result["success"] is False
    assert "coap" in result["message"]
    # Should list available groups
    assert "quic" in result["message"]
    assert "minip" in result["message"]
    assert result["outcome"]["reason"] == "invalid_argument"


@pytest.mark.asyncio
async def test_a_group_in_a_workspace_with_none_names_what_it_lacks(
    make_workspace_tool,
):
    """No other name would do, so the refusal is not the argument's."""
    tool_fn, ctx = make_workspace_tool({})

    result = await tool_fn(action="set", group="coap")

    assert result["success"] is False
    outcome = result["outcome"]
    assert (outcome["status"], outcome["reason"]) == ("ERROR", "environment_missing")
    assert outcome["detail"] == result["message"]
    for named in (
        "'coap'",
        "has no groups",
        "workspace_groups in .ivyworkspace",
        "protocol-testing/ is the group of the layers that lie in it",
    ):
        assert named in result["message"]
    assert ctx.active_workspace is None


@pytest.mark.asyncio
async def test_get_workspace(make_workspace_tool):
    """Get action returns current workspace state."""
    groups = {"quic": ["quic_stack", "quic_tests"]}
    tool_fn, ctx = make_workspace_tool(groups)

    # First set a workspace
    await tool_fn(action="set", group="quic")

    # Then get it
    result = await tool_fn(action="get")

    assert result["success"] is True
    assert result["active_group"] == "quic"
    assert set(result["active_layers"]) == {"quic_stack", "quic_tests"}
    assert result["granularity"] == "protocol"


@pytest.mark.asyncio
async def test_get_workspace_not_set(make_workspace_tool):
    """Get action when no workspace is set returns appropriate message."""
    tool_fn, ctx = make_workspace_tool()

    result = await tool_fn(action="get")

    assert result["success"] is True
    assert result["active_group"] is None
    assert result["granularity"] == "none"


@pytest.mark.asyncio
async def test_list_workspaces(make_workspace_tool):
    """List action returns available groups and current workspace."""
    groups = {
        "quic": ["quic_stack", "quic_tests"],
        "minip": ["minip_stack"],
    }
    tool_fn, ctx = make_workspace_tool(groups)

    # Set quic first
    await tool_fn(action="set", group="quic")

    # List
    result = await tool_fn(action="list")

    assert result["success"] is True
    assert result["active_group"] == "quic"
    assert "quic" in result["available_groups"]
    assert "minip" in result["available_groups"]
    assert set(result["available_groups"]["quic"]) == {"quic_stack", "quic_tests"}


@pytest.mark.asyncio
async def test_clear_workspace(make_workspace_tool):
    """Clear action resets workspace state."""
    groups = {"quic": ["quic_stack", "quic_tests"]}
    tool_fn, ctx = make_workspace_tool(groups)

    # Set then clear
    await tool_fn(action="set", group="quic")
    assert ctx.active_workspace is not None
    assert ctx.active_workspace.active_group == "quic"

    result = await tool_fn(action="clear")

    assert result == {"success": True}
    # Canonical state lives on ctx, not the trimmed response
    assert ctx.active_workspace.active_group is None
    assert ctx.active_workspace.granularity == "none"
    # Resolver should have been called with empty set
    ctx.include_resolver.set_active_workspace.assert_called()
    last_call_arg = ctx.include_resolver.set_active_workspace.call_args[0][0]
    assert last_call_arg == set()


@pytest.mark.asyncio
async def test_set_workspace_persists(make_workspace_tool, tmp_path):
    """A set is saved in the session's own folder, and never at the root."""
    groups = {"quic": ["quic_stack", "quic_tests"]}
    tool_fn, ctx = make_workspace_tool(groups)

    result = await tool_fn(action="set", group="quic")

    state_path = _session_file(tmp_path)
    assert state_path.exists(), "The session's selection file was not written"
    assert state_path.name == "workspace.json"
    assert not (tmp_path / ROOT_STATE_FILENAME).exists()
    assert "note" not in result

    data = json.loads(state_path.read_text())
    assert data["active_group"] == "quic"
    assert set(data["active_layers"]) == {"quic_stack", "quic_tests"}
    assert data["granularity"] == "protocol"
    assert data["set_by"] == "explicit"


@pytest.mark.asyncio
async def test_a_clear_is_kept_as_the_sessions_choice(make_workspace_tool, tmp_path):
    groups = {"quic": ["quic_stack"]}
    tool_fn, ctx = make_workspace_tool(groups)
    await tool_fn(action="set", group="quic")

    assert await tool_fn(action="clear") == {"success": True}

    data = json.loads(_session_file(tmp_path).read_text())
    assert data["set_by"] == "cleared"
    assert data["active_layers"] == []
    assert not (tmp_path / ROOT_STATE_FILENAME).exists()


@pytest.mark.asyncio
async def test_with_no_session_a_choice_is_kept_in_memory_only(
    make_workspace_tool, tmp_path
):
    from ivy_lsp.infra.observability.session import pin_session_id

    pin_session_id(None)
    groups = {"quic": ["quic_stack"]}
    tool_fn, ctx = make_workspace_tool(groups)

    set_reply = await tool_fn(action="set", group="quic")
    clear_reply = await tool_fn(action="clear")

    memory_only = "No session resolved, so this choice is kept in memory only."
    assert set_reply["note"] == memory_only
    assert clear_reply == {"success": True, "note": memory_only}
    assert ctx.active_workspace.set_by == "cleared"
    written = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert written == []


@pytest.mark.asyncio
async def test_a_set_never_writes_another_sessions_file(make_workspace_tool, tmp_path):
    tool_fn, ctx = make_workspace_tool({"quic": ["quic_stack"]})
    await tool_fn(action="set", group="quic")
    assert not _session_file(tmp_path, "other").exists()


class TestGetSaysWhereTheSelectionCameFrom:
    """A session that has chosen none reads as the starting workspace."""

    async def _get(self, tmp_path, groups):
        ctx = _make_ctx(tmp_path, groups)
        ctx.active_workspace = None
        return await _register_and_capture(ctx)(action="get"), ctx

    @pytest.mark.asyncio
    async def test_the_starting_workspace_taken(self, tmp_path, monkeypatch):
        monkeypatch.setenv(OPTION, "quic")
        result, ctx = await self._get(tmp_path, {"quic": ["quic_stack", "quic_tests"]})

        assert result["active_group"] == "quic"
        assert result["set_by"] == "starting_workspace"
        assert result["source"] == "the plugin option starting_workspace"
        assert "note" not in result
        assert ctx.build_context_metadata()["set_by"] == "starting_workspace"
        ctx.include_resolver.set_active_workspace.assert_called_with(
            {"quic_stack", "quic_tests"}
        )

    @pytest.mark.asyncio
    async def test_a_starting_workspace_naming_no_group(self, tmp_path, monkeypatch):
        monkeypatch.setenv("IVY_STARTING_WORKSPACE", "xyz")
        result, ctx = await self._get(tmp_path, {"quic": ["quic_stack"]})

        assert result["active_group"] is None
        assert result["active_layers"] == []
        assert result["set_by"] == "starting_workspace"
        assert result["source"] == "IVY_STARTING_WORKSPACE"
        assert result["note"] == (
            "The starting workspace 'xyz' names no group of this workspace "
            "root, so no workspace is selected."
        )
        assert ctx.build_context_metadata() == {}

    @pytest.mark.asyncio
    async def test_no_starting_workspace_set(self, tmp_path):
        result, ctx = await self._get(tmp_path, {"quic": ["quic_stack"]})

        assert result["active_group"] is None
        assert result["set_by"] == "starting_workspace"
        assert result["source"] == ""
        assert "starting_workspace" in result["note"]

    @pytest.mark.asyncio
    async def test_the_sessions_own_choice_carries_no_source(
        self, tmp_path, monkeypatch
    ):
        from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace

        monkeypatch.setenv(OPTION, "quic")
        path = _session_file(tmp_path)
        path.parent.mkdir(parents=True)
        ActiveWorkspace.cleared().save(str(path))

        result, ctx = await self._get(tmp_path, {"quic": ["quic_stack"]})

        assert result["set_by"] == "cleared"
        assert "source" not in result and "note" not in result


def test_the_real_context_metadata_copies_set_by():
    from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace
    from ivy_lsp.mcp.context import ToolContext

    ctx = ToolContext.__new__(ToolContext)
    ctx.active_workspace = ActiveWorkspace(
        active_group="quic",
        active_layers={"quic_stack"},
        active_tests=[],
        granularity="protocol",
        set_by="starting_workspace",
        source="the plugin option starting_workspace",
    )
    ctx.include_resolver = None
    meta = ctx.build_context_metadata()
    assert meta["set_by"] == "starting_workspace"
    assert "source" not in meta


@pytest.mark.asyncio
async def test_set_workspace_with_roles(make_workspace_tool):
    """Setting workspace with roles filters to role_pair granularity."""
    groups = {"quic": ["quic_stack", "quic_tests", "tls_stack"]}
    tool_fn, ctx = make_workspace_tool(groups)

    result = await tool_fn(action="set", group="quic", roles="client,server")

    assert result["success"] is True
    # Canonical state lives on ctx; response does not echo input group; it carries
    # the interim roles line only when roles were given
    assert ctx.active_workspace.active_group == "quic"
    assert ctx.active_workspace.granularity == "role_pair"


@pytest.mark.asyncio
@pytest.mark.parametrize("roles", [",", " , "])
async def test_set_refuses_roles_that_name_none(make_workspace_tool, roles):
    """A separator alone is no role, and is not read as no filter."""
    tool_fn, ctx = make_workspace_tool({"quic": ["quic_stack"]})

    result = await tool_fn(action="set", group="quic", roles=roles)

    outcome = result["outcome"]
    assert (outcome["status"], outcome["reason"]) == ("ERROR", "invalid_argument")
    assert "'roles'" in outcome["detail"]
    assert ctx.active_workspace is None


@pytest.mark.asyncio
async def test_set_test_file_with_roles_errors_loudly(make_workspace_tool):
    """`roles` is rejected alongside `relative_path` (no defined semantics).

    Regression for the silent-drop contract bug: `from_test_file` ignored the
    `roles` kwarg, so callers expecting role_pair scoping silently received
    workspace-wide diagnostics. Now the combination errors loudly with a
    message guiding the caller toward a supported invocation.
    """
    groups = {"quic": ["quic_stack", "quic_tests", "tls_stack"]}
    tool_fn, _ctx = make_workspace_tool(groups)

    result = await tool_fn(
        action="set",
        relative_path="protocol-testing/quic/quic_tests/quic_test_handshake.ivy",
        roles="client,server",
    )

    assert result["success"] is False
    msg = result["message"]
    assert "roles" in msg
    assert ".ivy" in msg
    assert "not supported" in msg


@pytest.mark.asyncio
async def test_set_rejects_group_and_relative_path_together(make_workspace_tool):
    """The two scope names are mutually exclusive, and saying so is the point.

    They were one `target` parameter routed by a ".ivy" suffix check, so this
    combination could not be expressed, let alone refused. Now that a caller
    can name both, naming both has to be an error rather than a silent
    precedence rule nobody would remember.
    """
    groups = {"quic": ["quic_stack", "quic_tests", "tls_stack"]}
    tool_fn, _ctx = make_workspace_tool(groups)

    result = await tool_fn(
        action="set",
        group="quic",
        relative_path="protocol-testing/quic/quic_tests/quic_test_handshake.ivy",
    )

    assert result["success"] is False
    assert "not both" in result["message"]


@pytest.mark.asyncio
async def test_set_requires_one_of_group_or_relative_path(make_workspace_tool):
    """action='set' with neither scope named is an error, not a silent no-op."""
    tool_fn, _ctx = make_workspace_tool({"quic": ["quic_stack"]})

    result = await tool_fn(action="set")

    assert result["success"] is False
    assert "group" in result["message"]
    assert "relative_path" in result["message"]


@pytest.mark.asyncio
async def test_invalid_action(make_workspace_tool):
    """An unrecognized action returns an error."""
    tool_fn, ctx = make_workspace_tool()

    result = await tool_fn(action="destroy")

    assert result["success"] is False
    assert "destroy" in result["message"]


# ---------------------------------------------------------------------------
# Tests: get falls back to persisted state
# ---------------------------------------------------------------------------


class TestHandleGetFallbackToPersisted:
    """A get restores the session's own file when in-memory is None."""

    @pytest.mark.asyncio
    async def test_get_returns_persisted_explicit_state(self, tmp_path):
        """Restore persisted explicit state when in-memory is None."""
        from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace

        state_file = _session_file(tmp_path)
        state_file.parent.mkdir(parents=True)
        ws = ActiveWorkspace(
            active_group="quic",
            active_layers={"quic", "quic_tests"},
            active_tests=[],
            granularity="protocol",
            set_by="explicit",
        )
        ws.save(str(state_file))

        ctx = _make_ctx(tmp_path)
        ctx.active_workspace = None
        result = await _register_and_capture(ctx)(action="get")

        assert result["success"] is True
        assert result["active_group"] == "quic"
        assert result["set_by"] == "explicit"
        assert ctx.active_workspace is not None
        assert ctx.active_workspace.active_group == "quic"

    @pytest.mark.asyncio
    async def test_get_never_reads_the_root_file(self, tmp_path):
        """A root-wide state file is not this session's choice."""
        from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace

        ActiveWorkspace(
            active_group="quic",
            active_layers={"quic"},
            active_tests=[],
            granularity="protocol",
            set_by="explicit",
        ).save(str(tmp_path / ROOT_STATE_FILENAME))
        ctx = _make_ctx(tmp_path)
        ctx.active_workspace = None
        result = await _register_and_capture(ctx)(action="get")

        assert result["active_group"] is None
        assert result["set_by"] == "starting_workspace"

    @pytest.mark.asyncio
    async def test_get_returns_cleared_when_persisted_is_cleared(self, tmp_path):
        """When persisted state is also cleared, return cleared."""
        from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace

        state_file = _session_file(tmp_path)
        state_file.parent.mkdir(parents=True)
        ws = ActiveWorkspace.cleared()
        ws.save(str(state_file))

        ctx = _make_ctx(tmp_path)
        ctx.active_workspace = None
        result = await _register_and_capture(ctx)(action="get")

        assert result["active_group"] is None
        assert result["set_by"] == "cleared"


ROLES_LINE = (
    "recorded, not applied (client, server): "
    "the active workspace does not narrow by role until task 31"
)


@pytest.mark.asyncio
async def test_set_with_roles_says_recorded_not_applied(make_workspace_tool):
    """46 ruling 3: ``roles=`` is stored, and the reply says it is not applied."""
    tool_fn, ctx = make_workspace_tool({"quic": ["quic_stack", "quic_tests"]})

    result = await tool_fn(action="set", group="quic", roles="client,server")

    assert result["success"] is True
    assert result["roles"] == ROLES_LINE
    assert ctx.active_workspace.active_tests == ["role:client", "role:server"]

    got = await tool_fn(action="get")
    assert got["roles"] == ROLES_LINE


@pytest.mark.asyncio
async def test_set_and_get_without_roles_carry_no_roles_key(make_workspace_tool):
    """46 ruling 3: no roles, no ``roles`` line."""
    tool_fn, _ctx = make_workspace_tool({"quic": ["quic_stack", "quic_tests"]})

    result = await tool_fn(action="set", group="quic")
    assert "roles" not in result

    got = await tool_fn(action="get")
    assert "roles" not in got
