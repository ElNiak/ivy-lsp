"""``ivy_diagnostics`` called on a hand-built server, for tests of its reply.

Two servers: the standalone MCP server, with or without an include resolver, and a
stand-in for a Language Server whose analysis pipeline has analysed nothing yet.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.mcp.context import ToolContext
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.null_parser import NullParserAdapter

TAGGED_SOURCE = (
    "#lang ivy1.7\n"
    "before send_pkt {\n"
    "    require y > 0;  # [rfc9000:99.99]\n"
    "}\n"
)


class SpyResolver:
    """A resolver that records every ``resolve`` call and answers nothing.

    It knows no module either, so nothing is suggested for an include.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def resolve(self, name: str, from_file: str) -> str | None:
        self.calls.append((name, from_file))
        return None

    def workspace_modules(self) -> frozenset:
        return frozenset()

    def stdlib_modules(self) -> frozenset:
        return frozenset()


def standalone_context(root: Path, resolver: Any = None):
    """Make a standalone server's ToolContext, with or without a resolver.

    Args:
        root: The workspace root.
        resolver: The include resolver; None leaves the server without one.

    Returns:
        ``(server state, ctx)``.
    """
    from ivy_lsp.mcp.server import McpServerState

    state = McpServerState(root=str(root), resolver=resolver)
    return state, state.build_tool_context()


async def diagnostics_reply(ctx, **args: Any) -> dict[str, Any]:
    """Call ``ivy_diagnostics`` through the MCP app and return its raw JSON result.

    Args:
        ctx: The ToolContext the app is made on.
        **args: The tool's arguments.

    Returns:
        The result.
    """
    from ivy_lsp.mcp.server import create_mcp_app

    result = await create_mcp_app(ctx).call_tool("ivy_diagnostics", args)
    return json.loads(extract_text(result))


def language_server_stand_in(root, model):
    """A Language Server's sidecar context over *root*, its model ready.

    The server's analysis pipeline starts with nothing on record and its
    resolver discovers the ``.ivy`` files under *root*.

    Args:
        root: The workspace root.
        model: The semantic model the server holds.

    Returns:
        ``(ctx, pipeline, server)``.
    """
    pipeline = AnalysisPipeline(
        model=SemanticModel(),
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )
    server = MagicMock()
    server.indexer = SimpleNamespace(
        resolver=IncludeResolver(str(root)),
        workspace_root=str(root),
        get_deep_index_progress=lambda: {
            "running": False,
            "total_test_files": 0,
            "completed_test_files": 0,
            "current_file": None,
            "started_at": 1.0,
            "file_status_count": 0,
            "file_statuses": {},
        },
    )
    server.semantic_model = model
    server.workspace_context = None
    server.analysis_pipeline = pipeline
    return ToolContext.from_lsp_server(server), pipeline, server


async def semantic_layer(ctx, relative_path) -> dict:
    """Run ``ivy_diagnostics``' semantic layer alone on *relative_path*.

    Args:
        ctx: The ToolContext the tool reads.
        relative_path: The file, as a caller names it.

    Returns:
        The tool's result.
    """
    from ivy_lsp.mcp.tools.diagnostics_tool import register_diagnostic_tools

    tools = {}
    mcp = MagicMock()

    def capture_tool():
        def decorator(fn):
            tools[fn.__name__] = fn
            return fn

        return decorator

    mcp.tool = capture_tool
    register_diagnostic_tools(mcp, ctx, dict)
    return await tools["ivy_diagnostics"].__wrapped__(
        relative_path=relative_path, mode="full", layers=["semantic"]
    )


def in_a_workspace(group, covered=()):
    """Start the server with workspace *group* active, its passes covering *covered*.

    Args:
        group: The active workspace group; None selects none.
        covered: The files the server's analysis passes cover.

    Returns:
        A function that takes ``(ctx, pipeline, server, path)`` and sets this up.
    """

    def setup(ctx, _pipeline, server, _path):
        server.indexer.covered_files = lambda: list(covered)
        server.workspace_context = SimpleNamespace(
            active_workspace=SimpleNamespace(active_group=group)
        )
        ctx.discovery_filtered_to_active = lambda: True

    return setup
