"""What ``ivy_analysis(mode="scope")`` reports for each kind of path.

A path with its own test scope reports that scope's figures, never another
test's, and names the scope in ``test_scope``. A path with no test scope of its
own (a stack file, a library file) gets the tests that hold it and each one's
role in ``mirror_roles``, and none of a single test's figures. With no
requirement graph the mode refuses: an empty ``endpoint_mirrors`` must mean that
no test scope holds the path, never that nothing was looked at.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.mcp import outcome as oc
from tests.helpers.mcp_helpers import extract_text

pytestmark = pytest.mark.unit

_DEMO = "protocol-testing/demo"
_FIGURES = (
    "tester_role",
    "include_closure",
    "include_closure_size",
    "exported_actions",
    "imported_actions",
)

# test file, kind, role, the files its test scope holds, its exports. The
# includer sorts before the base it includes, so a "first holder by path" rule
# would hand the base the includer's figures.
_SCOPES = (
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


def _rel(name: str) -> str:
    return f"{_DEMO}/{name}.ivy"


def _workspace(tmp_path: Path) -> tuple[Path, ScopedRequirementModel]:
    """A workspace of seven files and the graph of its four test scopes.

    The root is resolved because the tool resolves every path it is given, and
    both graph lookups are keyed by the path a scope was registered under.
    """
    root = tmp_path.resolve() / "workspace"
    demo = root / _DEMO
    demo.mkdir(parents=True)
    for name in _FILES:
        (demo / f"{name}.ivy").write_text("#lang ivy1.7\n")
    graph = ScopedRequirementModel()
    for test, kind, role, held, exports in _SCOPES:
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


def _context(root: Path, graph: Any) -> Any:
    from ivy_lsp.mcp.server import McpServerState

    ctx = McpServerState(root=str(root)).build_tool_context()

    async def _graph(timeout: float = 0.0) -> Any:
        return graph

    ctx.get_req_graph_or_none = _graph
    return ctx


async def _scope(ctx: Any, relative_path: str) -> dict[str, Any]:
    from ivy_lsp.mcp.server import create_mcp_app

    result = await create_mcp_app(ctx).call_tool(
        "ivy_analysis", {"mode": "scope", "relative_path": relative_path}
    )
    return json.loads(extract_text(result))


async def _reply(tmp_path: Path, name: str) -> dict[str, Any]:
    root, graph = _workspace(tmp_path)
    return await _scope(_context(root, graph), _rel(name))


class TestAPathWithItsOwnTestScope:
    @pytest.mark.asyncio
    async def test_a_test_base_reports_its_own_figures_not_its_includers(
        self, tmp_path: Path
    ):
        data = await _reply(tmp_path, "zzz_base")
        assert data["test_scope"] == {"path": _rel("zzz_base"), "kind": "entry_point"}
        assert data["tester_role"] == "server"
        assert data["include_closure_size"] == 2
        assert data["include_closure"] == [_rel("stack_two"), _rel("zzz_base")]
        assert data["exported_actions"] == ["z.recv"]
        assert data["imported_actions"] == []
        assert data["endpoint_mirrors"] == [_rel("aaa_includer"), _rel("zzz_base")]
        assert data["mirror_roles"] == {
            _rel("aaa_includer"): "client",
            _rel("zzz_base"): "server",
        }

    @pytest.mark.asyncio
    async def test_a_test_only_itself_holds_lists_its_own_role(self, tmp_path: Path):
        data = await _reply(tmp_path, "lone_test")
        assert data["test_scope"] == {"path": _rel("lone_test"), "kind": "entry_point"}
        assert data["tester_role"] == "mim"
        assert data["include_closure_size"] == 2
        assert data["endpoint_mirrors"] == [_rel("lone_test")]
        assert data["mirror_roles"] == {_rel("lone_test"): "mim"}

    @pytest.mark.asyncio
    async def test_a_harness_names_its_kind(self, tmp_path: Path):
        data = await _reply(tmp_path, "harness")
        assert data["test_scope"] == {"path": _rel("harness"), "kind": "harness"}
        assert data["tester_role"] == "unknown"
        assert data["include_closure_size"] == 1


class TestAPathWithNoTestScopeOfItsOwn:
    @pytest.mark.asyncio
    async def test_a_stack_file_two_tests_hold_gets_both_roles_and_no_figures(
        self, tmp_path: Path
    ):
        data = await _reply(tmp_path, "stack_two")
        assert data["test_scope"] is None
        assert not set(_FIGURES) & set(data)
        assert data["endpoint_mirrors"] == [_rel("aaa_includer"), _rel("zzz_base")]
        assert data["endpoint_mirror_count"] == 2
        assert data["mirror_roles"] == {
            _rel("aaa_includer"): "client",
            _rel("zzz_base"): "server",
        }

    @pytest.mark.asyncio
    async def test_a_stack_file_one_test_holds_gets_its_role_and_no_figures(
        self, tmp_path: Path
    ):
        data = await _reply(tmp_path, "stack_one")
        assert data["test_scope"] is None
        assert not set(_FIGURES) & set(data)
        assert data["endpoint_mirrors"] == [_rel("lone_test")]
        assert data["mirror_roles"] == {_rel("lone_test"): "mim"}

    @pytest.mark.asyncio
    async def test_a_path_no_test_holds_has_an_empty_list_and_no_roles(
        self, tmp_path: Path
    ):
        data = await _reply(tmp_path, "orphan")
        assert data["test_scope"] is None
        assert data["endpoint_mirrors"] == []
        assert data["endpoint_mirror_count"] == 0
        assert "mirror_roles" not in data
        assert not set(_FIGURES) & set(data)


class TestNoRequirementGraph:
    """An empty list in a success shape would claim no test scope holds the path."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("graph", [None, object()], ids=["none", "no_scope_layer"])
    async def test_the_mode_refuses_model_not_ready(self, tmp_path: Path, graph: Any):
        root, _ = _workspace(tmp_path)
        ctx = _context(root, graph)
        if graph is None:
            # No graph because its build failed; a build still running answers
            # INCOMPLETE instead (test_graph_build_status.py).
            ctx.get_req_graph_status = lambda: {
                "state": "failed",
                "error": "boom",
                "retry_in_seconds": 12,
            }
        data = await _scope(ctx, _rel("stack_two"))
        assert data["success"] is False
        assert data["outcome"]["tool"] == "ivy_analysis"
        assert data["outcome"]["status"] == oc.ERROR
        assert data["outcome"]["reason"] == "model_not_ready"
        # Running ivy_index changes nothing the next call reads here.
        assert "ivy_index" not in data["message"]
        assert "endpoint_mirrors" not in data
        assert "test_scope" not in data


class TestTheMarkdown:
    @staticmethod
    def _markdown(data: dict[str, Any]) -> str:
        from ivy_lsp.mcp.tools.formatters import format_tool_result

        return format_tool_result("ivy_analysis", {**data, "mode": "scope"})

    @staticmethod
    def _line_with(md: str, needle: str) -> str:
        lines = [line for line in md.splitlines() if needle in line]
        assert len(lines) == 1, (needle, md)
        return lines[0]

    @pytest.mark.asyncio
    async def test_a_test_shows_its_test_scope_and_figures(self, tmp_path: Path):
        md = self._markdown(await _reply(tmp_path, "zzz_base"))
        scope_line = self._line_with(md, "Test scope")
        assert "zzz_base.ivy" in scope_line and "entry_point" in scope_line
        assert "server" in self._line_with(md, "Tester role")
        assert "Include closure" in md

    @pytest.mark.asyncio
    async def test_a_stack_file_shows_each_test_with_its_role_and_no_figures(
        self, tmp_path: Path
    ):
        md = self._markdown(await _reply(tmp_path, "stack_two"))
        assert "client" in self._line_with(md, "aaa_includer.ivy")
        assert "server" in self._line_with(md, "zzz_base.ivy")
        assert "Test scope" in md
        for absent in ("Tester role", "Include closure", "Exported Actions"):
            assert absent not in md

    @pytest.mark.asyncio
    async def test_a_path_no_test_holds_says_so(self, tmp_path: Path):
        md = self._markdown(await _reply(tmp_path, "orphan"))
        assert "No test scope holds this file" in md
        assert "Tester role" not in md


class TestTheDescription:
    @pytest.mark.asyncio
    async def test_the_scope_line_names_the_keys_the_reply_builds(self, tmp_path: Path):
        from ivy_lsp.mcp.server import create_mcp_app

        root, graph = _workspace(tmp_path)
        tools = {
            t.name: t for t in await create_mcp_app(_context(root, graph)).list_tools()
        }
        scope_line = next(
            line
            for line in tools["ivy_analysis"].description.splitlines()
            if line.lstrip().startswith("- scope:")
        )
        for key in ("test_scope", "endpoint_mirrors", "mirror_roles", "partition"):
            assert key in scope_line
        assert "include closure" not in scope_line.lower()
