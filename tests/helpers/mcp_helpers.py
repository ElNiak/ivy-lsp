"""Shared MCP test helpers — consolidated from test_tools_*.py."""

from __future__ import annotations

import json


def get_mcp_app(workspace_root: str | None = None, requirement_graph=None):
    """Create a FastMCP app for testing.

    Uses start_mcp(_return_app=True) from ivy_lsp.mcp.server.

    Args:
        workspace_root: The app's root; None takes a path no test writes.
        requirement_graph: The graph the app serves; None serves none.

    Returns:
        The app.
    """
    from ivy_lsp.mcp.startup import start_mcp

    root = workspace_root or "/tmp/test-workspace"
    return start_mcp(
        workspace_root=root, requirement_graph=requirement_graph, _return_app=True
    )


def extract_text(result) -> str:
    """Normalize MCP tool response to a plain text string.

    Handles multiple response shapes:
    - direct string
    - dict with 'result' key (returns the result value)
    - dict with 'content' key containing TextContent blocks
    - other dict (json.dumps fallback)
    - tuple (content_list, ...) with optional result in second element
    - list of content blocks
    """
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        if "result" in result:
            return result["result"]
        if "content" in result:
            result = result["content"]
        else:
            return json.dumps(result)
    if isinstance(result, tuple):
        content_blocks = result[0]
        if len(result) > 1 and isinstance(result[1], dict) and "result" in result[1]:
            return result[1]["result"]
        result = content_blocks
    if isinstance(result, list):
        parts = []
        for item in result:
            if hasattr(item, "text"):
                parts.append(item.text)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(result)


def create_protocol_workspace(tmp_path, protocol="minip"):
    """Create a minimal protocol workspace for quality gate testing.

    Args:
        tmp_path: The workspace root.
        protocol: The protocol's name, which its folder and its three files carry.

    Returns:
        *tmp_path*.
    """
    prot_dir = tmp_path / "protocol-testing" / protocol / f"{protocol}_stack"
    prot_dir.mkdir(parents=True)

    # File 1: valid with #lang header
    (prot_dir / f"{protocol}_types.ivy").write_text(
        "#lang ivy1.7\n\ntype cid\ntype pkt_num\n"
    )
    # File 2: valid with include
    (prot_dir / f"{protocol}_conn.ivy").write_text(
        f"#lang ivy1.7\n\ninclude {protocol}_types\n\n"
        "relation connected(X:cid, Y:cid)\n"
    )
    # File 3: valid test file with export and monitor
    (prot_dir / f"{protocol}_test_basic.ivy").write_text(
        "#lang ivy1.7\n\n"
        f"include {protocol}_types\n"
        f"include {protocol}_conn\n\n"
        "action send(src:cid, dst:cid)\n"
        "export action send\n\n"
        "before send {\n"
        "    require src ~= dst;\n"
        "}\n"
    )
    return tmp_path


class CapturingMcp:
    """An MCP server that keeps the handlers registered on it.

    Attributes:
        tools: Each handler, by its function's name.
    """

    def __init__(self) -> None:
        self.tools: dict = {}

    def tool(self, *args, **kwargs):
        def _decorator(fn):
            self.tools[fn.__name__] = fn
            return fn

        return _decorator
