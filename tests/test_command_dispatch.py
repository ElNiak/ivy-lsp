"""Tests for CodeLens command dispatch in commands.py."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pygls.workspace import Workspace


def _register_commands(server_mock=None):
    """Register command handlers and return (server, features, commands)."""
    from ivy_lsp.lsp.commands import register

    server = server_mock or MagicMock()
    features = {}
    commands = {}

    def fake_feature(method, options=None):
        def decorator(fn):
            features[method] = fn
            return fn

        return decorator

    def fake_command(name):
        def decorator(fn):
            commands[name] = fn
            return fn

        return decorator

    server.feature = fake_feature
    server.command = fake_command
    register(server)
    return server, features, commands


LENS_COMMANDS = [
    "ivy.showActionRequirements",
    "ivy.showPropertyDetails",
    "ivy.navigateToInclude",
    "ivy.showRfcDetails",
    "ivy.noop",
]


class TestExecuteCommandDispatch:
    """Verify CodeLens commands are registered via server.feature()."""

    def _get_feature_handler(self, cmd_name):
        server, features, _ = _register_commands()
        server.indexer = None  # triggers early "No indexer" return
        return server, features.get(cmd_name)

    @pytest.mark.asyncio
    async def test_known_command_dispatches(self):
        _, handler = self._get_feature_handler("ivy.showActionRequirements")
        assert handler is not None
        result = await handler(["quic.send"])
        assert isinstance(result, dict)
        assert "error" in result  # "No indexer available"

    @pytest.mark.asyncio
    async def test_noop_command_returns_none(self):
        _, handler = self._get_feature_handler("ivy.noop")
        assert handler is not None
        result = await handler()
        assert result is None

    def test_all_lens_commands_registered_as_features(self):
        """Every CodeLens command must be registered via server.feature()."""
        _, features, _ = _register_commands()

        for cmd in LENS_COMMANDS:
            assert cmd in features, f"{cmd} not registered via server.feature()"

    def test_lens_commands_not_in_execute_command_provider(self):
        """CodeLens commands must NOT be in server.command() (double registration)."""
        _, _, commands = _register_commands()

        for cmd in LENS_COMMANDS:
            assert cmd not in commands, (
                f"{cmd} registered via server.command() — will cause "
                f"duplicate VS Code command registration"
            )


class TestNavigateToInclude:
    """The command answers with the address the client has for the included file."""

    @staticmethod
    async def _navigate(root, resolved, *params, opened=None):
        """Ask for an include of the workspace *root*, *opened* by that path or a link.

        The include resolver answers *resolved*.
        """
        asked = []

        def resolve(name, from_file):
            asked.append((name, from_file))
            return resolved

        server = MagicMock(workspace_root=str(root))
        server.workspace = Workspace((opened or root).as_uri())
        server.indexer = SimpleNamespace(
            workspace_root=str(root), resolver=SimpleNamespace(resolve=resolve)
        )
        _, features, _ = _register_commands(server)
        return await features["ivy.navigateToInclude"](list(params)), asked

    async def test_an_include_outside_the_workspace_is_refused(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()

        reply, _ = await self._navigate(root, str(tmp_path / "away.ivy"), "away")

        assert reply == {"error": "Resolved path escapes workspace boundary"}

    async def test_an_include_with_no_file_is_resolved_from_the_root(self, tmp_path):
        found = str(tmp_path / "m.ivy")

        reply, asked = await self._navigate(tmp_path, found, "m")

        assert reply == {"resolved": found, "uri": f"file://{found}"}
        assert asked == [("m", str(tmp_path))]

    @pytest.mark.parametrize("nested", [False, True], ids=["flat", "nested"])
    @pytest.mark.parametrize("document", [None, "protocol-testing/p", "specs/p src"])
    async def test_a_file_behind_a_link_has_the_clients_address(
        self, tmp_path, document, nested
    ):
        """The link to the workspace and the link of the protocol's folder.

        A document that the client has open by the folder's real path gets its
        includes there.
        """
        root = tmp_path.resolve() / "ws"
        found = root / "specs/p src/m.ivy"
        found.parent.mkdir(parents=True)
        found.write_text("#lang ivy1.7\n")
        (root / "protocol-testing").mkdir()
        (root / "protocol-testing/p").symlink_to(found.parent)
        opened = tmp_path.resolve() / "link"
        opened.symlink_to(root)
        asks = ["m"] if document is None else ["m", (opened / document / "k.ivy")]
        asks[1:] = [asked.as_uri() for asked in asks[1:]]

        reply, _ = await self._navigate(
            root, str(found), *([asks] if nested else asks), opened=opened
        )

        address = opened / (document or "protocol-testing/p") / "m.ivy"
        assert reply == {"resolved": str(address), "uri": address.as_uri()}

    @pytest.mark.parametrize("included", ["loose.ivy", "q/m.ivy"])
    @pytest.mark.parametrize("document", [None, "protocol-testing/p", "specs/pt/p"])
    async def test_a_file_behind_the_link_of_every_protocol_has_the_clients_address(
        self, tmp_path, document, included
    ):
        """Such a file may belong to no protocol, or to another than the document's."""
        root = tmp_path.resolve() / "ws"
        found = root / "specs/pt" / included
        for folder in (found.parent, root / "specs/pt/p"):
            folder.mkdir(parents=True, exist_ok=True)
        found.write_text("#lang ivy1.7\n")
        (root / "protocol-testing").symlink_to(root / "specs/pt")
        asks = ["m"] + ([(root / document / "k.ivy").as_uri()] if document else [])

        reply, _ = await self._navigate(root, str(found), *asks)

        opened = "specs/pt" if document == "specs/pt/p" else "protocol-testing"
        address = root / opened / included
        assert reply == {"resolved": str(address), "uri": address.as_uri()}
