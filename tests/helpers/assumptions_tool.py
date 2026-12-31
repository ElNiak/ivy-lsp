"""``ivy_assumptions`` called over a server state, and the managers it compiles with."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from ivy_lsp.core.compilation.ir import CompiledModuleIR
from tests.helpers.mcp_helpers import extract_text

# BGP's order axioms over its identifiers.
IRREFLEXIVITY = "forall X. ~bgp_id_lt(X, X)"
TOTALITY = "forall X, Y. bgp_id_lt(X,Y) | bgp_id_lt(Y,X) | X = Y"
TRANSITIVITY = "forall X, Y, Z. bgp_id_lt(X,Y) & bgp_id_lt(Y,Z) -> bgp_id_lt(X,Z)"


def state_and_context(root: Path, **state_kwargs):
    """A standalone-server state and the tool context it builds.

    Args:
        root: The workspace root.
        **state_kwargs: The state's other arguments.

    Returns:
        ``(state, context)``.
    """
    from ivy_lsp.mcp.server import McpServerState

    state = McpServerState(root=str(root), **state_kwargs)
    return state, state.build_tool_context()


async def assumptions(ctx, **args) -> dict:
    """Call ``ivy_assumptions`` through a real FastMCP app over *ctx*."""
    from ivy_lsp.mcp.server import create_mcp_app

    result = await create_mcp_app(ctx).call_tool("ivy_assumptions", args)
    return json.loads(extract_text(result))


class RecordingManager:
    """A compiler manager that records each compile's thread and path."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def compile_sync(self, source, filepath, cancelled=None) -> CompiledModuleIR:
        self.calls.append((threading.current_thread().name, filepath))
        return CompiledModuleIR(success=True, source_file=filepath)


class OneResultManager:
    def __init__(self, ir: CompiledModuleIR) -> None:
        self.ir = ir

    def compile_sync(self, source, filepath, cancelled=None) -> CompiledModuleIR:
        return self.ir


class OSErrorManager:
    def compile_sync(self, source, filepath, cancelled=None) -> CompiledModuleIR:
        raise OSError(24, "Too many open files")
