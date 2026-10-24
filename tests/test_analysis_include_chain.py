"""One include chain for the analysis tools (Engine Landing 24, task 3).

``ivy_analysis(mode="includes")`` answers ``resolved_path`` from
``IncludeResolver.resolve`` (never a path-proximity guess over the basename
cache), ``mode="scope"`` reads ``partition`` / ``collision_report`` from the
context's resolver and awaits ``get_req_graph``, and ``ivy_status`` health
reports the resolver's presence under ``server.include_resolver``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.workspace.detection import WorkspaceLayer
from ivy_lsp.mcp import outcome as oc
from tests._silent_handlers import find_silent_broad_handlers
from tests.helpers.mcp_helpers import extract_text

pytestmark = pytest.mark.unit

_APT_TEST = "protocol-testing/apt_tests/apt_test.ivy"
_QUIC_COPY = "protocol-testing/quic/random_value.ivy"
_BGP_COPY = "protocol-testing/bgp/random_value.ivy"


def _layered_workspace(tmp_path: Path) -> tuple[Path, IncludeResolver]:
    """Both quic and bgp own ``random_value``; apt_tests -> apt -> quic."""
    ws = tmp_path / "workspace"
    spec: dict[str, tuple[list[str], dict[str, str]]] = {
        "bgp": ([], {"random_value.ivy": "#lang ivy1.7\n# bgp copy\n"}),
        "quic": ([], {"random_value.ivy": "#lang ivy1.7\n# quic copy\n"}),
        "apt": (
            ["quic"],
            {"apt_model.ivy": "#lang ivy1.7\ninclude random_value\n"},
        ),
        "apt_tests": (
            ["apt"],
            {"apt_test.ivy": "#lang ivy1.7\ninclude apt_model\ninclude random_value\n"},
        ),
    }
    layers = []
    for priority, (layer_id, (deps, files)) in enumerate(spec.items(), start=1):
        layer_dir = ws / "protocol-testing" / layer_id
        layer_dir.mkdir(parents=True)
        for name, text in files.items():
            (layer_dir / name).write_text(text)
        layers.append(
            WorkspaceLayer(
                id=layer_id,
                include_paths=[f"protocol-testing/{layer_id}"],
                priority=priority,
                depends_on=list(deps),
            )
        )
    resolver = IncludeResolver(str(ws), workspace_layers=layers)
    resolver.create_staging_directory()
    resolver.build_layered_staging()
    return ws, resolver


def _context(root: Path, resolver: Any = None):
    """A standalone-server ToolContext, with or without a resolver."""
    from ivy_lsp.mcp.server import McpServerState

    state = McpServerState(root=str(root), resolver=resolver)
    return state.build_tool_context()


async def _call(ctx, tool: str, **args: Any) -> dict[str, Any]:
    from ivy_lsp.mcp.server import create_mcp_app

    result = await create_mcp_app(ctx).call_tool(tool, args)
    return json.loads(extract_text(result))


class TestIncludesResolveThroughResolve:
    @pytest.mark.asyncio
    async def test_resolved_path_is_the_quic_copy_never_bgps(self, tmp_path: Path):
        ws, resolver = _layered_workspace(tmp_path)
        try:
            ctx = _context(ws, resolver)
            data = await _call(
                ctx, "ivy_analysis", mode="includes", relative_path=_APT_TEST
            )
            by_module = {e["module"]: e for e in data["includes"]}
            assert by_module["random_value"]["resolved_path"] == _QUIC_COPY
        finally:
            resolver.cleanup_staging()

    @pytest.mark.asyncio
    async def test_candidates_stay_the_shadowing_set(self, tmp_path: Path):
        ws, resolver = _layered_workspace(tmp_path)
        try:
            ctx = _context(ws, resolver)
            data = await _call(
                ctx, "ivy_analysis", mode="includes", relative_path=_APT_TEST
            )
            entry = next(e for e in data["includes"] if e["module"] == "random_value")
            assert sorted(entry["candidates"]) == [_BGP_COPY, _QUIC_COPY]
            assert entry["resolved_path"] not in (None, _BGP_COPY)
            single = next(e for e in data["includes"] if e["module"] == "apt_model")
            assert "candidates" not in single
        finally:
            resolver.cleanup_staging()

    @pytest.mark.asyncio
    async def test_transitive_walk_resolves_from_the_includer(self, tmp_path: Path):
        ws, resolver = _layered_workspace(tmp_path)
        calls: list[tuple[str, str]] = []
        real_resolve = resolver.resolve

        def spy(name: str, from_file: str):
            calls.append((name, from_file))
            return real_resolve(name, from_file)

        resolver.resolve = spy  # type: ignore[method-assign]
        # random_value is reached only through apt_model, so the walk must ask
        # for it from apt_model's path.
        (ws / _APT_TEST).write_text("#lang ivy1.7\ninclude apt_model\n")
        try:
            ctx = _context(ws, resolver)
            data = await _call(
                ctx, "ivy_analysis", mode="includes", relative_path=_APT_TEST
            )
            assert data["transitive_includes"] == ["apt_model", "random_value"]
            apt_model = os.path.realpath(
                str(ws / "protocol-testing" / "apt" / "apt_model.ivy")
            )
            assert ("random_value", apt_model) in [
                (n, os.path.realpath(f)) for n, f in calls
            ]
        finally:
            resolver.cleanup_staging()

    @pytest.mark.asyncio
    async def test_no_resolver_is_incomplete_and_guesses_nothing(self, tmp_path: Path):
        ws, resolver = _layered_workspace(tmp_path)
        resolver.cleanup_staging()
        ctx = _context(ws)
        data = await _call(
            ctx, "ivy_analysis", mode="includes", relative_path=_APT_TEST
        )
        assert data["success"] is False
        assert data["includes_unchecked"] == 2
        assert data["outcome"]["status"] == oc.INCOMPLETE
        assert data["outcome"]["reason"] == "resolver_unavailable"
        assert "resolved_path" not in json.dumps(data)

    @pytest.mark.asyncio
    async def test_workspace_wide_summary_needs_no_resolver(self, tmp_path: Path):
        ws, resolver = _layered_workspace(tmp_path)
        resolver.cleanup_staging()
        ctx = _context(ws)
        data = await _call(ctx, "ivy_analysis", mode="includes")
        assert data.get("success", True) is not False
        assert data["total_files"] == 4


class TestAbsoluteDiscoveryPaths:
    @pytest.mark.asyncio
    async def test_sidecar_style_absolute_discovery_still_keys_the_graph(
        self, tmp_path: Path
    ):
        ws, resolver = _layered_workspace(tmp_path)
        try:
            ctx = _context(ws, resolver)
            real_find = ctx.find_ivy_files
            ctx.find_ivy_files = lambda root: [
                os.path.join(ctx.root, p) if not os.path.isabs(p) else p
                for p in real_find(root)
            ]
            assert all(os.path.isabs(p) for p in ctx.find_ivy_files(ctx.root))
            data = await _call(
                ctx, "ivy_analysis", mode="includes", relative_path=_APT_TEST
            )
            by_module = {e["module"]: e for e in data["includes"]}
            assert set(by_module) == {"apt_model", "random_value"}
            assert by_module["random_value"]["resolved_path"] == _QUIC_COPY
            assert data["transitive_includes"] == ["apt_model", "random_value"]
        finally:
            resolver.cleanup_staging()


class TestIncludeCounterMatchesTheSkippedCheck:
    @staticmethod
    def _enumerated_by_the_check(source: str) -> list[str]:
        from ivy_lsp.core.structural_lint import check_unresolved_includes_raw

        seen: list[str] = []

        def resolve(name: str, from_file: str):
            seen.append(name)
            return "/x"

        check_unresolved_includes_raw(source, "/f.ivy", resolve)
        return seen

    def test_hash_commented_include_is_neither_counted_nor_checked(self):
        from ivy_lsp.mcp.tools._helpers import mark_includes_unchecked

        source = "#lang ivy1.7\ninclude a\n# include b\ninclude c\n"
        payload: dict[str, Any] = {}
        mark_includes_unchecked(payload, source, "ivy_analysis")

        assert self._enumerated_by_the_check(source) == ["a", "c"]
        assert payload["includes_unchecked"] == 2
        assert payload["outcome"]["tool"] == "ivy_analysis"

    def test_include_inside_a_native_block_is_counted_as_the_check_would(self):
        """``INCLUDE_RE`` runs on the raw text: a native block's line counts.

        Counting on comment-masked source would give 1 here, because masking
        blanks the ``<<< ... >>>`` body, while the skipped check enumerates 2.
        """
        from ivy_lsp.core.patterns import INCLUDE_RE
        from ivy_lsp.infra.utils.source_masking import mask_non_code
        from ivy_lsp.mcp.tools._helpers import mark_includes_unchecked

        source = "#lang ivy1.7\ninclude a\n<<<\ninclude x\n>>>\n"
        assert len(list(INCLUDE_RE.finditer(source))) == 2
        assert len(list(INCLUDE_RE.finditer(mask_non_code(source)))) == 1

        payload: dict[str, Any] = {}
        mark_includes_unchecked(payload, source, "ivy_analysis")

        assert self._enumerated_by_the_check(source) == ["a", "x"]
        assert payload["includes_unchecked"] == 2


def _graph_with_apt_test(ws: Path):
    """A requirement graph whose one test scope, apt_test's, holds quic's copy.

    The workspace must be resolved: the tool resolves the path it is given, and
    the graph is keyed by the paths the scope was registered under.
    """
    from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
    from ivy_lsp.core.analysis.test_scope import TestScope as _TestScope

    graph = ScopedRequirementModel()
    graph.register_test_scope(
        _TestScope(
            test_file=str(ws / _APT_TEST),
            include_closure=frozenset({str(ws / _APT_TEST), str(ws / _QUIC_COPY)}),
            exported_actions=frozenset({"send"}),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
    )
    return graph


def _empty_graph():
    """A requirement graph holding no test scope, so the scope mode answers."""
    from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel

    return ScopedRequirementModel()


class TestScope:
    @pytest.mark.asyncio
    async def test_partition_and_collision_report_are_live(self, tmp_path: Path):
        ws, resolver = _layered_workspace(tmp_path)
        try:
            ctx = _context(ws, resolver)
            ctx.get_req_graph = _empty_graph
            data = await _call(
                ctx, "ivy_analysis", mode="scope", relative_path=_QUIC_COPY
            )
            assert data["partition"] == "quic"
            assert data["collision_report"]["basename"] == "random_value.ivy"
            assert sorted(data["collision_report"]["variants"]) == [
                _BGP_COPY,
                _QUIC_COPY,
            ]
        finally:
            resolver.cleanup_staging()

    @pytest.mark.asyncio
    async def test_resolver_without_a_staging_dir_still_reports(self, tmp_path: Path):
        ws, resolver = _layered_workspace(tmp_path)
        try:
            ctx = _context(ws, resolver)
            ctx.get_req_graph = _empty_graph
            ctx.staging_dir = None
            ctx._include_resolver_value = resolver
            resolver._staging_dir = None
            assert not ctx.staging_dir
            data = await _call(
                ctx, "ivy_analysis", mode="scope", relative_path=_QUIC_COPY
            )
            assert data["partition"] == "quic"
        finally:
            resolver.cleanup_staging()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("awaitable", [True, False])
    async def test_endpoint_mirrors_with_async_or_plain_req_graph(
        self, tmp_path: Path, awaitable: bool
    ):
        ws, resolver = _layered_workspace(tmp_path.resolve())
        try:
            ctx = _context(ws, resolver)
            graph = _graph_with_apt_test(ws)
            if awaitable:

                async def _get():
                    return graph

                ctx.get_req_graph = _get
            else:
                ctx.get_req_graph = lambda: graph
            data = await _call(
                ctx, "ivy_analysis", mode="scope", relative_path=_QUIC_COPY
            )
            assert data["endpoint_mirrors"] == [_APT_TEST]
            assert data["endpoint_mirror_count"] == 1
            # quic's copy is a stack file: its test's role, never its figures.
            assert data["mirror_roles"] == {_APT_TEST: "client"}
            assert data["test_scope"] is None
            assert "tester_role" not in data
        finally:
            resolver.cleanup_staging()


class TestHealthIncludeResolver:
    @pytest.mark.asyncio
    async def test_present_resolver_reports_the_three_staging_counts(
        self, tmp_path: Path
    ):
        ws, resolver = _layered_workspace(tmp_path)
        try:
            ctx = _context(ws, resolver)
            data = await _call(ctx, "ivy_status", mode="health")
            sh = resolver.staging_health()
            assert data["server"]["include_resolver"] == {
                "available": True,
                "layer_count": sh["layer_count"],
                "files_mapped_to_layers": sh["files_mapped_to_layers"],
                "symlink_failures": sh["symlink_failures"],
            }
            assert "total_staged" not in data["server"]["include_resolver"]
        finally:
            resolver.cleanup_staging()

    @pytest.mark.asyncio
    async def test_absent_resolver_says_why(self, tmp_path: Path):
        ctx = _context(tmp_path)
        data = await _call(ctx, "ivy_status", mode="health")
        assert data["server"]["include_resolver"] == {
            "available": False,
            "reason": "resolver_unavailable",
        }

    @pytest.mark.asyncio
    async def test_a_raising_staging_health_is_named_not_hidden(
        self, tmp_path: Path, caplog
    ):
        def _boom():
            raise RuntimeError("symlink scan failed")

        resolver = SimpleNamespace(staging_health=_boom, _staging_dir=None)
        ctx = _context(tmp_path, resolver)
        with caplog.at_level("WARNING"):
            data = await _call(ctx, "ivy_status", mode="health")
        assert data["server"]["include_resolver"] == {
            "available": True,
            "error": "RuntimeError: symlink scan failed",
        }
        assert any("staging_health" in r.getMessage() for r in caplog.records)


class TestFormattersRenderTheNewKeys:
    def test_incomplete_includes_says_so(self):
        from ivy_lsp.mcp.tools.formatters import format_tool_result

        text = format_tool_result(
            "ivy_analysis",
            {
                "mode": "includes",
                "file": "a.ivy",
                "success": False,
                "includes_unchecked": 3,
                "note": "no include resolver in this process; 3 includes unchecked",
                "includes": [{"module": "m"}],
            },
        )
        assert "INCOMPLETE" in text and "3 includes unchecked" in text
        assert "unresolved" not in text
        assert text.count("3 includes") == 1

    def test_the_diagnostics_formatter_never_calls_incomplete_a_clean_pass(self):
        from ivy_lsp.mcp.tools.formatters import format_tool_result

        text = format_tool_result(
            "ivy_diagnostics",
            {
                "mode": "structural",
                "file": "a.ivy",
                "success": False,
                "diagnostics": [],
                "includes_unchecked": 2,
                "note": "no include resolver in this process; 2 includes unchecked",
            },
        )
        assert "No issues found" not in text
        assert "INCOMPLETE" in text and "2 includes unchecked" in text

    def test_the_diagnostics_formatter_still_reports_a_clean_pass(self):
        from ivy_lsp.mcp.tools.formatters import format_tool_result

        text = format_tool_result(
            "ivy_diagnostics",
            {"mode": "structural", "file": "a.ivy", "diagnostics": []},
        )
        assert "No issues found." in text

    @pytest.mark.parametrize(
        "resolver, expected",
        [
            ({"available": False, "reason": "resolver_unavailable"}, "unavailable"),
            ({"available": True, "error": "RuntimeError: x"}, "RuntimeError: x"),
            (
                {
                    "available": True,
                    "layer_count": 4,
                    "files_mapped_to_layers": 9,
                    "symlink_failures": 0,
                },
                "4 layers, 9 files mapped",
            ),
        ],
    )
    def test_health_renders_the_resolver(self, resolver, expected):
        from ivy_lsp.mcp.tools.formatters import format_tool_result

        text = format_tool_result(
            "ivy_status",
            {
                "mode": "health",
                "server": {"workspace": "/w", "include_resolver": resolver},
            },
        )
        assert "Include resolver" in text and expected in text


_TOUCHED = [
    "ivy_lsp/mcp/outcome.py",
    "ivy_lsp/core/indexer/include_resolver.py",
    "ivy_lsp/core/structural_lint.py",
    "ivy_lsp/lsp/diagnostics/compute.py",
    "ivy_lsp/mcp/server.py",
    "ivy_lsp/mcp/context.py",
    "ivy_lsp/mcp/model_builder.py",
    "ivy_lsp/core/semantic/model_builder.py",
    "ivy_lsp/mcp/tools/analysis.py",
    "ivy_lsp/mcp/tools/diagnostics_tool.py",
    "ivy_lsp/mcp/tools/workflow_state.py",
    "ivy_lsp/mcp/tools/_helpers.py",
    "ivy_lsp/mcp/tools/formatters/visualization.py",
]


@pytest.mark.parametrize("path", _TOUCHED)
def test_no_silent_broad_handler_remains(path):
    assert find_silent_broad_handlers(path) == []
