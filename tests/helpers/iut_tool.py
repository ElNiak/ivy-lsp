"""``ivy_iut_test``'s handler, and a PANTHER folder made for it to run in.

``tests/conftest.py`` names this module in ``pytest_plugins``, so every test file sees
its fixture, ``no_panther_on_path``.
"""

from __future__ import annotations

import shutil
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def no_panther_on_path(monkeypatch):
    """Hide a real ``panther`` on PATH from the tool, which looks there last.

    Without this, a tool that no longer finds the test's own ``panther`` would start
    the real one. With it, the tool refuses. Every other command is still found.
    """
    find = shutil.which

    def find_but_panther(command, *args, **kwargs):
        return None if command == "panther" else find(command, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", find_but_panther)


def panther_root_with_protocols(tmp_path):
    """A fake PANTHER root whose ``client_server/`` holds two protocols plus noise.

    Args:
        tmp_path: The folder it is made in.

    Returns:
        The root.
    """
    root = tmp_path / "repo"
    base = root / "panther" / "plugins" / "protocols" / "client_server"
    for name in ("bgp", "quic", "__pycache__"):
        (base / name).mkdir(parents=True)
    (base / "__init__.py").write_text("")
    (base / "client_server.py").write_text("")
    return root


class _RootContext:
    """A tool context that only knows its root."""

    def __init__(self, root: str):
        self.root = root


def iut_test_tool(root: str):
    """Create the tool function by calling register_iut_testing_tools.

    Patches safe_tool to be a no-op so we test the tool logic directly
    without needing the full MCP infrastructure (sidecar, config, etc.).

    Args:
        root: The tool's workspace root.

    Returns:
        The tool function.
    """
    from ivy_lsp.mcp.tools.iut_testing import register_iut_testing_tools

    mock_mcp = MagicMock()
    captured_fn = None

    def capture_tool():
        def decorator(fn):
            nonlocal captured_fn
            captured_fn = fn
            return fn

        return decorator

    mock_mcp.tool = capture_tool
    ctx = _RootContext(root)

    def noop_safe_tool(**_kwargs):
        def passthrough(fn):
            return fn

        return passthrough

    with patch("ivy_lsp.mcp.tools.iut_testing.safe_tool", noop_safe_tool, create=True):
        with patch("ivy_lsp.mcp.tools.safe_tool", noop_safe_tool):
            register_iut_testing_tools(mock_mcp, ctx)
    return captured_fn


def panther_root(tmp_path, panther_script: str | None = None):
    """A fake PANTHER root: bgp, one IUT, the tester submodule, optionally a CLI.

    Args:
        tmp_path: The folder it is made in.
        panther_script: The text of the root's ``panther`` command; None makes none.

    Returns:
        ``(root, submodule)``. The tool's workspace root is ``submodule``, as in
        production, so anything joined onto it instead of ``root`` misses.
    """
    root = panther_root_with_protocols(tmp_path)
    (root / "panther" / "plugins" / "services" / "iut" / "bgp" / "frr_bgp").mkdir(
        parents=True
    )
    submodule = root / "panther" / "plugins" / "services" / "testers" / "panther_ivy"
    submodule.mkdir(parents=True)
    if panther_script is not None:
        script = root / ".venv" / "bin" / "panther"
        script.parent.mkdir(parents=True)
        script.write_text(panther_script)
        script.chmod(0o755)
    return root, submodule
