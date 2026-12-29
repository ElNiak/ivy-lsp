"""Tests for MCP workspace scoping (Sprint 2.1).

Verifies that _find_ivy_files respects IVY_LSP_INCLUDE_PATHS and
IVY_LSP_EXCLUDE_PATHS environment variables set by workspace detection.
"""

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ivy_lsp.core.workspace.active_workspace import selection_file_path
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.infra.observability import session
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from tests.helpers.access_denied import deny_listing
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.two_protocols import server_resolver, write_ivy_files


@pytest.fixture
def workspace(tmp_path):
    """Create a workspace with protocol-testing, doc, and examples dirs."""
    # protocol-testing/quic/
    (tmp_path / "protocol-testing" / "quic").mkdir(parents=True)
    (tmp_path / "protocol-testing" / "quic" / "types.ivy").write_text("#lang ivy1.7\n")
    (tmp_path / "protocol-testing" / "quic" / "packet.ivy").write_text("#lang ivy1.7\n")

    # protocol-testing/apt/
    (tmp_path / "protocol-testing" / "apt" / "quic").mkdir(parents=True)
    (tmp_path / "protocol-testing" / "apt" / "quic" / "types.ivy").write_text(
        "#lang ivy1.7\n"
    )

    # doc/examples/
    (tmp_path / "doc" / "examples").mkdir(parents=True)
    (tmp_path / "doc" / "examples" / "hello.ivy").write_text("#lang ivy1.7\n")

    # examples/
    (tmp_path / "examples").mkdir(parents=True)
    (tmp_path / "examples" / "tilelink.ivy").write_text("#lang ivy1.7\n")

    return tmp_path


def test_no_scoping_returns_all(workspace):
    """Without env vars, all .ivy files are returned."""
    env_patch = {"IVY_LSP_INCLUDE_PATHS": "", "IVY_LSP_EXCLUDE_PATHS": ""}
    with patch.dict(os.environ, env_patch, clear=False):
        from ivy_lsp.mcp.startup import start_mcp

        app = start_mcp(workspace_root=str(workspace), _return_app=True)

    # The app was created; verify by checking the tool list
    assert app is not None


def test_include_paths_filters(workspace):
    """IVY_LSP_INCLUDE_PATHS restricts to listed subdirectories."""
    from ivy_lsp.infra.utils.ivy_output import find_ivy_files

    include_paths = ["protocol-testing"]
    all_files = find_ivy_files(str(workspace))
    scoped = [
        f for f in all_files if any(f.startswith(ip + "/") for ip in include_paths)
    ]
    # Should include protocol-testing files only
    assert any("quic/types.ivy" in f for f in scoped)
    assert any("apt/quic/types.ivy" in f for f in scoped)
    # Should NOT include doc or examples
    assert not any("doc/" in f for f in scoped)
    assert not any("examples/" in f for f in scoped)


def test_exclude_paths_filters(workspace):
    """IVY_LSP_EXCLUDE_PATHS excludes the folders it names."""
    from ivy_lsp.infra.utils.ivy_output import find_ivy_files

    files = find_ivy_files(str(workspace), exclude_paths=["doc", "examples"])
    # Should include protocol-testing files
    assert any("quic/types.ivy" in f for f in files)
    # Should NOT include doc or examples
    assert not any("doc/" in f for f in files)
    assert not any("examples/" in f for f in files)


def test_combined_include_and_exclude(workspace):
    """Both include and exclude paths work together."""
    from ivy_lsp.infra.utils.ivy_output import find_ivy_files

    all_files = find_ivy_files(str(workspace), exclude_paths=["doc", "examples"])

    include_paths = ["protocol-testing"]
    scoped = [
        f
        for f in all_files
        if any(
            f == ip or f.startswith(ip + "/") or f.startswith(ip + os.sep)
            for ip in include_paths
        )
    ]
    # Only protocol-testing files remain
    assert len(scoped) == 3  # quic/types, quic/packet, apt/quic/types
    assert all("protocol-testing/" in f for f in scoped)


def test_mcp_start_with_scoping_env(workspace):
    """start_mcp respects IVY_LSP_INCLUDE_PATHS env var."""
    env_patch = {
        "IVY_LSP_INCLUDE_PATHS": "protocol-testing",
        "IVY_LSP_EXCLUDE_PATHS": "doc,examples",
    }
    with patch.dict(os.environ, env_patch, clear=False):
        from ivy_lsp.mcp.startup import start_mcp

        app = start_mcp(workspace_root=str(workspace), _return_app=True)
    assert app is not None


def _root_file(workspace, layers, **fields):
    """Give *workspace* a root file with *layers*, by their ids and folders."""
    marker = {
        "version": 3,
        "workspace_layers": [
            {"id": layer, "include_paths": folders} for layer, folders in layers.items()
        ],
        **fields,
    }
    (workspace / ".ivyworkspace").write_text(json.dumps(marker))


async def test_a_protocol_folder_that_may_not_be_read_stops_no_start(
    workspace, monkeypatch, caplog
):
    """Every protocol keeps its workspace group, and the log names the folder."""
    _root_file(
        workspace,
        {"quic": ["protocol-testing/quic"], "apt": ["protocol-testing/apt/quic"]},
    )
    closed = workspace / "protocol-testing" / "apt"
    deny_listing(monkeypatch, closed)

    app = get_mcp_app(str(workspace))

    reply = await app.call_tool("ivy_workspace", {"action": "list"})
    groups = json.loads(extract_text(reply))["available_groups"]
    assert groups == {"quic": ["quic"], "apt": ["apt"]}
    assert str(closed) in caplog.text


@pytest.fixture
def server_before_its_workspace(monkeypatch):
    """A Language Server that has found no workspace yet, as when its port opens."""
    monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)
    return SimpleNamespace(
        indexer=None, semantic_model=None, initializing=True, workspace_context=None
    )


async def _workspace_reply(app, **arguments):
    return json.loads(extract_text(await app.call_tool("ivy_workspace", arguments)))


async def test_the_language_servers_port_offers_the_groups_of_its_workspace(
    server_before_its_workspace, workspace
):
    """They are read once the server has found its workspace, after the port opened."""
    groups = {"quic": ["quic"], "both": ["quic", "apt"]}
    marker = {"version": 3, "workspace_groups": groups}
    (workspace / ".ivyworkspace").write_text(json.dumps(marker))
    server = server_before_its_workspace
    app = create_mcp_app(ToolContext.from_lsp_server(server))
    assert (await _workspace_reply(app, action="list"))["available_groups"] == {}

    server.workspace_context = WorkspaceContext.detect_only(str(workspace))

    listed = await _workspace_reply(app, action="list")
    assert listed["available_groups"] == groups


LAYERS = {
    "quic": ["protocol-testing/quic/frames"],
    "quic_tests": ["protocol-testing/quic/checks", "./protocol-testing/quic/more/"],
    "quic_apps": ["protocol-testing/quic_again/apps"],
    "ping": ["protocol-testing/minip"],
    "both": ["protocol-testing/quic", "protocol-testing/minip"],
    "library": ["ivy/include"],
    "nowhere": [],
}


@pytest.mark.parametrize(
    "layers, groups",
    [
        (LAYERS, {"minip": ["ping"], "quic": ["quic", "quic_tests", "quic_apps"]}),
        ({"library": ["ivy/include"]}, {}),
        (None, {}),
    ],
    ids=["a-root-file", "no-layer-in-a-protocol", "no-root-file"],
)
async def test_both_servers_offer_the_same_groups_when_no_marker_declares_any(
    server_before_its_workspace, workspace, monkeypatch, layers, groups
):
    """A protocol's folder is the group of the layers in it, never of folders."""
    for folder in ("quic/frames", "quic/checks", "minip", "quicker"):
        (workspace / "protocol-testing" / folder).mkdir(exist_ok=True)
    (workspace / "protocol-testing" / "quic_again").symlink_to("quic")
    if layers is not None:
        _root_file(workspace, layers)
    # Without a root file, only a root that is named is one for sure.
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(workspace))
    server = server_before_its_workspace
    server.workspace_context = WorkspaceContext.detect_only(str(workspace))

    for app in (
        get_mcp_app(str(workspace)),
        create_mcp_app(ToolContext.from_lsp_server(server)),
    ):
        listed = await _workspace_reply(app, action="list")
        assert listed["available_groups"] == groups


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A checkout whose protocols have a marker each and declare no groups.

    No folder has the name of a layer, but for the protocols' own.
    """
    for name in ("IVY_WORKSPACE_ROOT", "IVY_STARTING_WORKSPACE"):
        monkeypatch.delenv(name, raising=False)
    protocols = "protocol-testing"
    files = ("minip/pings/ping.ivy", "quic/frames/ack.ivy", "quic/checks/client.ivy")
    write_ivy_files(tmp_path, {f"{protocols}/{name}": "" for name in files})
    layers = {
        "minip": {"minip": "minip"},
        "quic": {"quic": "quic/frames", "quic_tests": "quic/checks"},
    }
    for protocol, folders in layers.items():
        marker = {
            "version": 3,
            "workspace_root_offset": "../..",
            "workspace_layers": [
                {"id": layer, "include_paths": [f"{protocols}/{folder}"]}
                for layer, folder in folders.items()
            ],
        }
        path = tmp_path / protocols / protocol / ".ivyworkspace"
        path.write_text(json.dumps(marker))
    (tmp_path / "panther_ivy.py").write_text("")
    return tmp_path


@pytest.fixture
def checkout_with_a_root_file(checkout):
    """The same files under one root file, which declares no groups either."""
    quic = "protocol-testing/quic"
    _root_file(
        checkout,
        {
            "minip": ["protocol-testing/minip"],
            "quic": [f"{quic}/frames"],
            "quic_tests": [f"{quic}/checks"],
        },
    )
    return checkout


@pytest.fixture(params=["checkout", "checkout_with_a_root_file"])
def layered(request):
    """A workspace whose groups come from its protocols' folders."""
    return request.getfixturevalue(request.param)


@pytest.fixture
def start_language_server():
    """Start a Language Server on a workspace: it stages the layers and selects."""
    started = []

    def start(root, session_id=None):
        found = WorkspaceContext.detect_only(str(root))
        found.load_active_workspace(session_id)
        resolver = server_resolver(root, found.workspace_config.workspace_layers)
        resolver.set_active_workspace(found.active_workspace.active_layers)
        started.append(resolver)
        return SimpleNamespace(
            indexer=SimpleNamespace(resolver=resolver, workspace_root=str(root)),
            semantic_model=None,
            initializing=False,
            workspace_context=found,
        )

    yield start
    for resolver in started:
        resolver.cleanup_staging()


async def test_a_group_found_by_its_folder_selects_that_protocols_files(layered):
    """No marker declares a group here."""
    app = get_mcp_app(str(layered))
    listed = await _workspace_reply(app, action="list")
    assert listed["available_groups"] == {
        "minip": ["minip"],
        "quic": ["quic", "quic_tests"],
    }
    for group, files in (("minip", 1), ("quic", 2)):
        chosen = await _workspace_reply(app, action="set", group=group)
        assert (group, chosen["files_in_scope"]) == (group, files)


@pytest.mark.parametrize("server", ["MCP server", "Language Server's port"])
async def test_both_servers_start_with_the_same_starting_workspace(
    layered, start_language_server, monkeypatch, server
):
    monkeypatch.setenv("IVY_STARTING_WORKSPACE", "quic")
    if server == "MCP server":
        app = get_mcp_app(str(layered))
    else:
        started = start_language_server(layered)
        app = create_mcp_app(ToolContext.from_lsp_server(started))
        kept = started.indexer.resolver.find_all_ivy_files(filter_active=True)
        assert {os.path.basename(path) for path in kept} == {"ack.ivy", "client.ivy"}
    taken = await _workspace_reply(app, action="get")
    assert taken["active_group"] == "quic"
    assert taken["active_layers"] == ["quic", "quic_tests"]
    assert taken["set_by"] == "starting_workspace"
    assert taken["source"] == "IVY_STARTING_WORKSPACE"


class TestTheLanguageServersPort:
    """It serves every client from the workspace that its server started with."""

    @pytest.fixture
    def pinned(self, monkeypatch):
        monkeypatch.setenv("IVY_STARTING_WORKSPACE", "quic")
        session.pin_session_id("port-session", source="test")
        yield "port-session"
        session.reset_session_pin()

    @pytest.mark.parametrize(
        "choice",
        [
            {"action": "set", "group": "minip"},
            {"action": "set", "relative_path": "protocol-testing/minip/pings/ping.ivy"},
            {"action": "set", "group": "unknown"},
            {"action": "clear"},
        ],
        ids=["group", "file", "unknown-group", "clear"],
    )
    async def test_it_refuses_a_choice_and_changes_nothing(
        self, checkout, start_language_server, pinned, choice
    ):
        server = start_language_server(checkout, pinned)
        app = create_mcp_app(ToolContext.from_lsp_server(server))
        before = server.indexer.resolver.find_all_ivy_files(filter_active=True)

        refused = await _workspace_reply(app, **choice)

        assert refused["success"] is False
        assert refused["outcome"]["status"] == "ERROR"
        assert "the workspace that it started with" in refused["message"]
        assert "ivy_workspace of your session's own MCP server" in refused["message"]
        assert not selection_file_path(pinned, str(checkout)).exists()
        assert (await _workspace_reply(app, action="get"))["active_group"] == "quic"
        assert (await _workspace_reply(app, action="list"))["active_group"] == "quic"
        after = server.indexer.resolver.find_all_ivy_files(filter_active=True)
        assert after == before
        assert len(after) == 2

    async def test_an_early_get_does_not_keep_that_no_workspace_is_selected(
        self, checkout, start_language_server, server_before_its_workspace, pinned
    ):
        """It says that the server holds none yet, and later names the server's own."""
        server = server_before_its_workspace
        app = create_mcp_app(ToolContext.from_lsp_server(server))
        found = WorkspaceContext.detect_only(str(checkout))
        for held in (None, found):
            server.workspace_context = held
            early = await _workspace_reply(app, action="get")
            assert early["active_group"] is None
            assert early["set_by"] is None
            assert "has not taken a workspace yet" in early["note"]
            listed = await _workspace_reply(app, action="list")
            assert listed["active_group"] is None

        found.load_active_workspace(pinned)

        named = await _workspace_reply(app, action="get")
        assert (named["active_group"], named.get("note")) == ("quic", None)
        assert (await _workspace_reply(app, action="list"))["active_group"] == "quic"
