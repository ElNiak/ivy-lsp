"""``ivy_analysis(mode="scope")`` called over seven files and four test scopes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from tests.helpers.mcp_helpers import extract_text

_DEMO = "protocol-testing/demo"


# test file, kind, role, the files its test scope holds, its exports. The
# includer sorts before the base it includes, so a "first holder by path" rule
# would hand the base the includer's figures.
SCOPES = (
    (
        "aaa_includer",
        "entry_point",
        "client",
        ("aaa_includer", "zzz_base", "stack_two"),
        ("a.send",),
    ),
    ("zzz_base", "entry_point", "server", ("zzz_base", "stack_two"), ("z.recv",)),
    ("lone_test", "entry_point", "mim", ("lone_test", "stack_one"), ("l.relay",)),
    ("harness", "harness", "unknown", ("harness",), ()),
)


_FILES = (
    "aaa_includer",
    "zzz_base",
    "stack_two",
    "lone_test",
    "stack_one",
    "harness",
    "orphan",
)


def demo_path(name: str) -> str:
    """Return the path of the demo file *name*, relative to the workspace."""
    return f"{_DEMO}/{name}.ivy"


def demo_workspace(tmp_path: Path) -> tuple[Path, ScopedRequirementModel]:
    """A workspace of seven files and the graph of its four test scopes.

    The root is resolved because the tool resolves every path it is given, and
    both graph lookups are keyed by the path a scope was registered under.

    Args:
        tmp_path: The folder the workspace is made in.

    Returns:
        ``(root, graph)``.
    """
    root = tmp_path.resolve() / "workspace"
    demo = root / _DEMO
    demo.mkdir(parents=True)
    for name in _FILES:
        (demo / f"{name}.ivy").write_text("#lang ivy1.7\n")
    graph = ScopedRequirementModel()
    for test, kind, role, held, exports in SCOPES:
        graph.register_test_scope(
            TestScope(
                test_file=str(demo / f"{test}.ivy"),
                include_closure=frozenset(str(demo / f"{n}.ivy") for n in held),
                exported_actions=frozenset(exports),
                imported_actions=frozenset(),
                tester_role=role,
                kind=kind,
            )
        )
    return root, graph


def graph_context(root: Path, graph: Any) -> Any:
    """A server's tool context whose graph is *graph*.

    Args:
        root: The workspace root.
        graph: The graph every call reads; None reads as no graph.

    Returns:
        The context.
    """
    from ivy_lsp.mcp.server import McpServerState

    ctx = McpServerState(root=str(root)).build_tool_context()

    async def _graph(timeout: float = 0.0) -> Any:
        return graph

    ctx.get_req_graph_or_none = _graph
    return ctx


async def analysed_scope(ctx: Any, relative_path: str) -> dict[str, Any]:
    """Call the tool's scope mode.

    Args:
        ctx: The tool context.
        relative_path: The path asked about.

    Returns:
        The raw JSON result.
    """
    from ivy_lsp.mcp.server import create_mcp_app

    result = await create_mcp_app(ctx).call_tool(
        "ivy_analysis", {"mode": "scope", "relative_path": relative_path}
    )
    return json.loads(extract_text(result))
