"""Integration test for the lazy bridge lifecycle.

Tests the full cycle:
1. MCP starts standalone (no sidecar)
2. Sidecar port file appears
3. Monitor detects and upgrades
4. Tool calls are delegated
5. Sidecar goes away
6. Tool calls revert to local
"""

import os
from unittest.mock import patch

import pytest

from ivy_lsp.infra.observability.session import workspace_hash
from ivy_lsp.mcp import client as sidecar_client


@pytest.mark.asyncio
async def test_full_upgrade_downgrade_cycle(tmp_path, monkeypatch):
    """Simulate: standalone -> upgrade -> downgrade -> standalone."""
    from ivy_lsp.mcp.server import _sidecar_monitor

    root = "/workspace"
    port_file = tmp_path / f"ivy-mcp-{workspace_hash(root)}.port"
    answering: dict[int, dict] = {}

    async def _fetch_health(port):
        return answering.get(port)

    monkeypatch.setattr(sidecar_client, "_runtime_dir", lambda: str(tmp_path))
    monkeypatch.setattr(sidecar_client, "_fetch_health", _fetch_health)
    # An empty Claude Code config dir: this process's parent has no record
    # there, so the monitor reads no session slot and no machine file.
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-config"))

    async def _poll_once():
        await _sidecar_monitor(
            root, _poll_interval=0.01, _held_interval=0.01, _max_iterations=2
        )

    old_client = sidecar_client.get_sidecar_client()
    old_route = sidecar_client.get_sidecar_route()
    try:
        # Start clean
        sidecar_client.set_sidecar_client(None)
        sidecar_client.set_sidecar_port(None)
        assert sidecar_client.get_sidecar_port() is None

        # Phase 1: No port file -> stays standalone
        await _poll_once()
        assert sidecar_client.get_sidecar_port() is None  # Still standalone

        # Phase 2: Port file appears -> port stored (lazy connection)
        port_file.write_text("19847")
        answering[19847] = {"workspace_root": root}
        await _poll_once()
        assert sidecar_client.get_sidecar_port() == 19847  # Port stored!

        # Phase 3: Downgrade (sidecar goes away, the port is dropped)
        del answering[19847]
        await _poll_once()
        assert sidecar_client.get_sidecar_port() is None  # Back to standalone
    finally:
        sidecar_client.set_sidecar_client(old_client)
        sidecar_client.set_sidecar_route(old_route)


@pytest.mark.asyncio
async def test_disable_upgrade_env_var():
    """IVY_MCP_DISABLE_UPGRADE=1 prevents monitor from running."""
    from ivy_lsp.mcp.server import _sidecar_monitor

    old_port = sidecar_client.get_sidecar_port()
    try:
        sidecar_client.set_sidecar_port(None)

        with patch.dict(os.environ, {"IVY_MCP_DISABLE_UPGRADE": "1"}):
            await _sidecar_monitor("/workspace")

        assert sidecar_client.get_sidecar_port() is None
    finally:
        sidecar_client.set_sidecar_port(old_port)
