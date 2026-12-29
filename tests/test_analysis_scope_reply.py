"""What ``ivy_analysis(mode="scope")`` reports for each kind of path.

A path with its own test scope reports that scope's figures, never another
test's, and names the scope in ``test_scope``. A path with no test scope of its
own (a stack file, a library file) gets the tests that hold it and each one's
role in ``mirror_roles``, and none of a single test's figures. With no
requirement graph the mode refuses: an empty ``endpoint_mirrors`` must mean that
no test scope holds the path, never that nothing was looked at.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.mcp import outcome as oc
from tests.helpers.scope_analysis import (
    analysed_scope,
    demo_path,
    demo_workspace,
    graph_context,
)

pytestmark = pytest.mark.unit

_FIGURES = (
    "tester_role",
    "include_closure",
    "include_closure_size",
    "exported_actions",
    "imported_actions",
)


async def _reply(tmp_path: Path, name: str) -> dict[str, Any]:
    root, graph = demo_workspace(tmp_path)
    return await analysed_scope(graph_context(root, graph), demo_path(name))


class TestAPathWithItsOwnTestScope:
    @pytest.mark.asyncio
    async def test_a_test_base_reports_its_own_figures_not_its_includers(
        self, tmp_path: Path
    ):
        data = await _reply(tmp_path, "zzz_base")
        assert data["test_scope"] == {
            "path": demo_path("zzz_base"),
            "kind": "entry_point",
        }
        assert data["tester_role"] == "server"
        assert data["include_closure_size"] == 2
        assert data["include_closure"] == [
            demo_path("stack_two"),
            demo_path("zzz_base"),
        ]
        assert data["exported_actions"] == ["z.recv"]
        assert data["imported_actions"] == []
        assert data["endpoint_mirrors"] == [
            demo_path("aaa_includer"),
            demo_path("zzz_base"),
        ]
        assert data["mirror_roles"] == {
            demo_path("aaa_includer"): "client",
            demo_path("zzz_base"): "server",
        }

    @pytest.mark.asyncio
    async def test_a_test_only_itself_holds_lists_its_own_role(self, tmp_path: Path):
        data = await _reply(tmp_path, "lone_test")
        assert data["test_scope"] == {
            "path": demo_path("lone_test"),
            "kind": "entry_point",
        }
        assert data["tester_role"] == "mim"
        assert data["include_closure_size"] == 2
        assert data["endpoint_mirrors"] == [demo_path("lone_test")]
        assert data["mirror_roles"] == {demo_path("lone_test"): "mim"}

    @pytest.mark.asyncio
    async def test_a_harness_names_its_kind(self, tmp_path: Path):
        data = await _reply(tmp_path, "harness")
        assert data["test_scope"] == {"path": demo_path("harness"), "kind": "harness"}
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
        assert data["endpoint_mirrors"] == [
            demo_path("aaa_includer"),
            demo_path("zzz_base"),
        ]
        assert data["endpoint_mirror_count"] == 2
        assert data["mirror_roles"] == {
            demo_path("aaa_includer"): "client",
            demo_path("zzz_base"): "server",
        }

    @pytest.mark.asyncio
    async def test_a_stack_file_one_test_holds_gets_its_role_and_no_figures(
        self, tmp_path: Path
    ):
        data = await _reply(tmp_path, "stack_one")
        assert data["test_scope"] is None
        assert not set(_FIGURES) & set(data)
        assert data["endpoint_mirrors"] == [demo_path("lone_test")]
        assert data["mirror_roles"] == {demo_path("lone_test"): "mim"}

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


class TestTheNamesOfTheFiles:
    """As the other tools name them: from the workspace root, by a protocol's link."""

    @pytest.fixture
    def root(self, tmp_path: Path) -> Path:
        """A protocol in ``specs/`` that a link names, and a library elsewhere."""
        root = tmp_path.resolve() / "workspace"
        specs = root / "specs" / "demo_src"
        for name in ("a_test", "stack", "deep/stack"):
            (specs / f"{name}.ivy").parent.mkdir(parents=True, exist_ok=True)
            (specs / f"{name}.ivy").write_text("#lang ivy1.7\n")
        (root / "protocol-testing").mkdir()
        (root / "protocol-testing/demo").symlink_to(specs)
        (tmp_path / "library.ivy").write_text("#lang ivy1.7\n")
        return root

    @pytest.mark.asyncio
    @pytest.mark.parametrize("folder", ["protocol-testing/demo", "specs/demo_src"])
    async def test_each_is_named_by_the_link(self, root: Path, folder: str):
        specs = root / "specs" / "demo_src"
        library = str(root.parent / "library.ivy")
        test, stack, deep = (
            str(specs / f"{name}.ivy") for name in ("a_test", "stack", "deep/stack")
        )
        graph = ScopedRequirementModel()
        graph.register_test_scope(
            TestScope(
                test_file=test,
                include_closure=frozenset({test, stack, library}),
                exported_actions=frozenset(),
                imported_actions=frozenset(),
                tester_role="client",
                kind="entry_point",
            )
        )
        ctx = graph_context(root, graph)
        ctx.include_resolver = SimpleNamespace(
            get_partition_for_file=lambda _path: None,
            collision_map={"stack.ivy": [stack, deep]},
        )

        of_test = await analysed_scope(ctx, f"{folder}/a_test.ivy")
        of_stack = await analysed_scope(ctx, f"{folder}/stack.ivy")

        assert of_test["test_scope"]["path"] == demo_path("a_test")
        # A file outside the workspace keeps its full path.
        assert of_test["include_closure"] == [
            library,
            demo_path("a_test"),
            demo_path("stack"),
        ]
        for data in (of_test, of_stack):
            assert data["endpoint_mirrors"] == [demo_path("a_test")]
            assert data["mirror_roles"] == {demo_path("a_test"): "client"}
        assert of_stack["collision_report"]["variants"] == [
            demo_path("stack"),
            demo_path("deep/stack"),
        ]


class TestNoRequirementGraph:
    """An empty list in a success shape would claim no test scope holds the path."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("graph", [None, object()], ids=["none", "no_scope_layer"])
    async def test_the_mode_refuses_model_not_ready(self, tmp_path: Path, graph: Any):
        root, _ = demo_workspace(tmp_path)
        ctx = graph_context(root, graph)
        if graph is None:
            # No graph because its build failed; a build still running answers
            # INCOMPLETE instead (test_graph_build_status.py).
            ctx.get_req_graph_status = lambda: {
                "state": "failed",
                "error": "boom",
                "retry_in_seconds": 12,
            }
        data = await analysed_scope(ctx, demo_path("stack_two"))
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

        root, graph = demo_workspace(tmp_path)
        tools = {
            t.name: t
            for t in await create_mcp_app(graph_context(root, graph)).list_tools()
        }
        scope_line = next(
            line
            for line in tools["ivy_analysis"].description.splitlines()
            if line.lstrip().startswith("- scope:")
        )
        for key in ("test_scope", "endpoint_mirrors", "mirror_roles", "partition"):
            assert key in scope_line
        assert "include closure" not in scope_line.lower()
