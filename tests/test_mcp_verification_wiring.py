"""The MCP server starts with a staging root."""

import pytest


@pytest.mark.asyncio
async def test_start_mcp_accepts_staging_dir(tmp_path):
    """start_mcp accepts staging_dir parameter without error."""
    from ivy_lsp.mcp.startup import start_mcp

    app = start_mcp(
        workspace_root=str(tmp_path),
        staging_dir=str(tmp_path / "staging"),
        _return_app=True,
    )
    assert app is not None
