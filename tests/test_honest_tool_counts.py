"""Engine Landing ticket 20, task 4: MCP tools stop passing over zero files.

Map #9 ticket 20 rulings 7 and 8, ticket 54 rulings 1, 5 and 6, plan-time ruling P2:

- ``ivy_quality`` (gate) and ``ivy_patterns`` (check) filter discovery by
  ``protocol-testing/<protocol>/``; sidecar discovery is ABSOLUTE, so the filter
  matched nothing and every check passed over zero files. Both now compare
  root-relative paths, and an empty set is ERROR ``no_files_matched``, never a
  computed result.
- ``exclude_paths`` is one prefix rule (``is_excluded_path``) shared by the
  resolver's walk and the ``workspace_files`` / ``protocols[*].files`` counts, and
  the health payload names the basis of the count.
- ``index_freshness`` is read from the on-disk manifest at call time.
"""

from __future__ import annotations

import json
import logging
import os
import time
from unittest.mock import MagicMock

import pytest
from _silent_handlers import find_silent_broad_handlers

from ivy_lsp.core.indexer.include_resolver import IncludeResolver, is_excluded_path
from ivy_lsp.infra.utils.ivy_output import find_ivy_files
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState, create_mcp_app
from ivy_lsp.mcp.tools import workflow_state
from ivy_lsp.mcp.tools._helpers import protocol_files_or_no_match
from ivy_lsp.mcp.tools.formatters.visualization import _format_ivy_health_check
from ivy_lsp.mcp.tools.traceability import _index_freshness
from tests.helpers.mcp_helpers import extract_text

pytestmark = pytest.mark.unit

SOURCE = "#lang ivy1.7\ntype t\n"
DNS = "protocol-testing/apt/apt_protocols/dns"
HTTP = "protocol-testing/apt/apt_protocols/http"


def _write(root, rel: str, text: str = SOURCE) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def tree(tmp_path):
    """Three bgp files (one a test spec) plus apt with path-shaped exclusions."""
    _write(tmp_path, "protocol-testing/bgp/bgp_types.ivy")
    _write(tmp_path, "protocol-testing/bgp/bgp_frame.ivy")
    _write(tmp_path, "protocol-testing/bgp/bgp_test_open.ivy")
    _write(tmp_path, "protocol-testing/apt/apt_core.ivy")
    _write(tmp_path, f"{DNS}/dns_a.ivy")
    _write(tmp_path, f"{DNS}/nested/dns_b.ivy")
    _write(tmp_path, f"{HTTP}/http_a.ivy")
    _write(tmp_path, "protocol-testing/apt/apt_protocols/dnsx/dnsx_a.ivy")
    return tmp_path


def _relative(root: str) -> list[str]:
    return find_ivy_files(root)


def _absolute(root: str) -> list[str]:
    return [os.path.join(root, p) for p in find_ivy_files(root)]


SHAPES = pytest.mark.parametrize(
    "finder", [_relative, _absolute], ids=["standalone-relative", "sidecar-absolute"]
)


def _ctx(root, finder, excludes: tuple[str, ...] = ()) -> ToolContext:
    ctx = ToolContext(root=str(root), staging_dir=None, executor=None, base_path=None)
    ctx.find_ivy_files = finder
    ctx.get_exclude_paths = lambda: excludes
    return ctx


async def _call(ctx, tool: str, args: dict) -> dict:
    result = await create_mcp_app(ctx).call_tool(tool, args)
    return json.loads(extract_text(result))


# ---------------------------------------------------------------------------
# 4a. the zero-file ERROR
# ---------------------------------------------------------------------------


class TestQualityGate:
    @SHAPES
    async def test_matches_files_in_either_path_shape(self, tree, finder):
        data = await _call(
            _ctx(tree, finder), "ivy_quality", {"mode": "gate", "protocol": "bgp"}
        )

        by_check = {c["check"]: c for c in data["checks"]}
        assert by_check["minimum_files"]["detail"] == "3 .ivy files found"
        assert by_check["lang_header"]["passed"] is True

    @SHAPES
    async def test_zero_matches_under_an_existing_directory_is_no_files_matched(
        self, tree, finder
    ):
        (tree / "protocol-testing" / "ghost").mkdir()
        data = await _call(
            _ctx(tree, finder), "ivy_quality", {"mode": "gate", "protocol": "ghost"}
        )

        assert data["success"] is False
        assert "checks" not in data
        outcome = data["outcome"]
        assert outcome["status"] == oc.ERROR
        assert outcome["reason"] == "no_files_matched"
        assert outcome["tool"] == "ivy_quality"
        assert str(tree) in outcome["detail"]
        assert "protocol-testing/ghost/" in outcome["detail"]
        assert "discovery returned 8" in outcome["detail"]
        oc.validate(outcome)


class TestPatternsCheck:
    @SHAPES
    async def test_matches_files_in_either_path_shape(self, tree, finder):
        data = await _call(
            _ctx(tree, finder), "ivy_patterns", {"protocol": "bgp", "mode": "check"}
        )

        assert data["total_ivy_files"] == 3
        assert data["layers_present"]

    @SHAPES
    async def test_zero_matches_is_no_files_matched(self, tree, finder):
        (tree / "protocol-testing" / "ghost").mkdir()
        data = await _call(
            _ctx(tree, finder), "ivy_patterns", {"protocol": "ghost", "mode": "check"}
        )

        assert data["success"] is False
        assert "layers_present" not in data
        outcome = data["outcome"]
        assert outcome["status"] == oc.ERROR
        assert outcome["reason"] == "no_files_matched"
        assert outcome["tool"] == "ivy_patterns"
        assert str(tree) in outcome["detail"]
        assert "protocol-testing/ghost/" in outcome["detail"]
        assert "discovery returned 8" in outcome["detail"]
        oc.validate(outcome)

    async def test_an_empty_discovery_is_no_files_matched(self, tree):
        data = await _call(
            _ctx(tree, lambda _root: []),
            "ivy_patterns",
            {"protocol": "bgp", "mode": "check"},
        )

        assert data["outcome"]["reason"] == "no_files_matched"
        assert "discovery returned 0" in data["outcome"]["detail"]


class TestNoMatchNamesTheActiveWorkspaceFilter:
    """The detail says so when discovery was narrowed to the active workspace."""

    @pytest.mark.parametrize(
        "tool, args",
        [
            ("ivy_quality", {"mode": "gate", "protocol": "ghost"}),
            ("ivy_patterns", {"protocol": "ghost", "mode": "check"}),
        ],
    )
    @pytest.mark.parametrize("filtered", [True, False])
    async def test_the_detail_names_the_filter_only_when_it_applied(
        self, tree, tool, args, filtered
    ):
        (tree / "protocol-testing" / "ghost").mkdir()
        ctx = _ctx(tree, _absolute)
        ctx.discovery_filtered_to_active = lambda: filtered

        outcome = (await _call(ctx, tool, args))["outcome"]

        assert outcome["reason"] == "no_files_matched"
        assert "discovery returned 8 files" in outcome["detail"]
        assert ("filtered to the active workspace" in outcome["detail"]) is filtered
        oc.validate(outcome)

    def test_a_context_without_the_route_is_unfiltered(self, tree):
        class _Bare:
            root = str(tree)
            find_ivy_files = staticmethod(_relative)

        files, response = protocol_files_or_no_match(_Bare(), "ivy_quality", "ghost")

        assert files == []
        assert "filtered" not in response["outcome"]["detail"]

    @pytest.mark.parametrize(
        "file_to_layer, active_layers, expected",
        [
            ({"/w/protocol-testing/bgp/a.ivy": "bgp"}, {"bgp"}, True),
            ({"/w/protocol-testing/bgp/a.ivy": "bgp"}, set(), False),
            # No layer map: the resolver ignores filter_active and walks everything.
            ({}, {"bgp"}, False),
        ],
        ids=["layers-and-active", "no-active-layers", "no-layer-map"],
    )
    def test_sidecar_context_reads_the_resolvers_narrowing(
        self, tmp_path, file_to_layer, active_layers, expected
    ):
        server = MagicMock()
        server._workspace_context = None
        server._indexer._workspace_root = str(tmp_path)
        server._indexer.resolver._file_to_layer = file_to_layer
        server._indexer.resolver._active_layers = active_layers

        ctx = ToolContext.from_lsp_server(server)

        assert ctx.discovery_filtered_to_active() is expected

    def test_the_default_is_unfiltered(self):
        ctx = ToolContext(root="/w", staging_dir=None, executor=None, base_path=None)
        assert ctx.discovery_filtered_to_active() is False


# ---------------------------------------------------------------------------
# 4b. the reason in both homes
# ---------------------------------------------------------------------------


def test_no_files_matched_is_an_error_reason_and_never_partial():
    assert "no_files_matched" in oc.REASONS_BY_STATUS[oc.ERROR]
    assert oc.is_partial("no_files_matched") is False


def test_journal_vocabulary_carries_no_files_matched():
    reasons = workflow_state._EVENT_VALUE_ENUMS["verify_result"]["reason"]
    assert "no_files_matched" in reasons
    assert reasons == frozenset().union(*oc.REASONS_BY_STATUS.values())


# ---------------------------------------------------------------------------
# 4c. one basis per count
# ---------------------------------------------------------------------------


class TestIsExcludedPath:
    def test_exact_match(self):
        assert is_excluded_path("a/b", ["a/b"]) is True

    def test_a_descendant_matches(self):
        assert is_excluded_path("a/b/c/d.ivy", ["a/b"]) is True

    def test_a_sibling_sharing_a_name_prefix_does_not_match(self):
        assert is_excluded_path("a/bx/c.ivy", ["a/b"]) is False

    def test_a_parent_is_not_excluded_by_its_child(self):
        assert is_excluded_path("a", ["a/b"]) is False

    def test_no_exclusions_excludes_nothing(self):
        assert is_excluded_path("a/b", []) is False


def test_prune_walk_dirs_still_prunes_by_the_shared_rule(tmp_path):
    resolver = IncludeResolver(str(tmp_path), exclude_paths=["skip/me"])
    dirnames = ["keep", "me"]

    pruned = resolver._prune_walk_dirs(str(tmp_path / "skip" / "me"), dirnames)
    assert pruned is True
    assert dirnames == []

    dirnames = ["keep"]
    assert resolver._prune_walk_dirs(str(tmp_path / "skip" / "meat"), dirnames) is False
    assert dirnames == ["keep"]


class TestWorkspaceFilesBasis:
    @SHAPES
    async def test_workspace_files_honours_path_shaped_excludes(self, tree, finder):
        discovered = finder(str(tree))
        assert len(discovered) == 8  # the walk excludes by basename only
        ctx = _ctx(tree, finder, excludes=(DNS, HTTP))

        health = await _call(ctx, "ivy_status", {"mode": "health"})

        # dns_a, dns_b, http_a are excluded; dnsx (a sibling name) stays.
        assert health["workspace_files"] == 5
        assert health["workspace_files_basis"] == "discovered, exclude_paths honoured"

    async def test_the_basis_is_present_even_when_nothing_is_excluded(self, tree):
        health = await _call(_ctx(tree, _relative), "ivy_status", {"mode": "health"})

        assert health["workspace_files"] == 8
        assert health["workspace_files_basis"] == "discovered, exclude_paths honoured"

    async def test_a_failed_count_is_minus_one_and_still_names_the_basis(self, tree):
        def _boom(_root):
            raise RuntimeError("boom")

        health = await _call(_ctx(tree, _boom), "ivy_status", {"mode": "health"})

        assert health["workspace_files"] == -1
        assert health["workspace_files_basis"] == "discovered, exclude_paths honoured"

    @SHAPES
    async def test_protocols_files_are_path_excluded(self, tree, finder):
        ctx = _ctx(tree, finder, excludes=(DNS, HTTP))

        health = await _call(ctx, "ivy_status", {"mode": "health"})

        assert health["protocols"]["apt"]["files"] == 2  # apt_core + dnsx_a
        assert health["protocols"]["bgp"]["files"] == 3

    async def test_a_context_without_the_exclude_route_counts_everything(self, tree):
        from ivy_lsp.mcp.tools.workspace import protocols_summary

        class _Bare:
            root = str(tree)
            find_ivy_files = staticmethod(_relative)

        assert protocols_summary(_Bare())["apt"]["files"] == 5


class TestExcludePathsRoute:
    def test_standalone_context_exposes_the_configured_excludes(self, tmp_path):
        state = McpServerState(
            root=str(tmp_path), exclude_dirs=frozenset({DNS + "/", "build"})
        )
        try:
            ctx = state.build_tool_context()
            assert sorted(ctx.get_exclude_paths()) == ["build", DNS]
        finally:
            state._tool_executor.shutdown(wait=False)

    def test_sidecar_context_reads_the_live_resolvers_excludes(self, tmp_path):
        server = MagicMock()
        server._workspace_context = None
        server._indexer._workspace_root = str(tmp_path)
        server._indexer.resolver._exclude_paths = [DNS, HTTP]

        ctx = ToolContext.from_lsp_server(server)

        assert sorted(ctx.get_exclude_paths()) == [DNS, HTTP]

    def test_the_default_is_no_excludes(self):
        ctx = ToolContext(root="/w", staging_dir=None, executor=None, base_path=None)
        assert tuple(ctx.get_exclude_paths()) == ()


def test_health_formatter_renders_the_basis():
    text = _format_ivy_health_check(
        {
            "server": {"workspace": "/w"},
            "model_status": {"state": "ready"},
            "workspace_files": 646,
            "workspace_files_basis": "discovered, exclude_paths honoured",
        }
    )

    assert "Workspace files**: 646 (discovered, exclude_paths honoured)" in text


def test_health_formatter_without_a_basis_prints_the_bare_count():
    text = _format_ivy_health_check(
        {
            "server": {"workspace": "/w"},
            "model_status": {"state": "ready"},
            "workspace_files": 7,
        }
    )

    assert "Workspace files**: 7" in text
    assert "discovered" not in text


# ---------------------------------------------------------------------------
# 4d. index_freshness at call time
# ---------------------------------------------------------------------------


def _index(root, protocol: str) -> None:
    from ivy_lsp.lsp.index_builder import IndexBuilder

    proto_dir = root / "protocol-testing" / protocol
    index_dir = proto_dir / ".ivy-index"
    index_dir.mkdir()
    files = {
        p.name: {"mtime": os.path.getmtime(p), "size": p.stat().st_size}
        for p in proto_dir.glob("*.ivy")
    }
    (index_dir / "manifest.json").write_text(
        json.dumps({"version": 2, "protocol": protocol, "files": files})
    )
    assert IndexBuilder(str(root), None).check_status(str(proto_dir))["status"] == (
        "fresh"
    )


class TestIndexFreshnessAtCallTime:
    def test_reads_fresh_from_the_manifest(self, tree):
        _index(tree, "bgp")
        ctx = _ctx(tree, _relative)

        assert _index_freshness(ctx, "bgp") == "fresh"

    def test_an_edit_after_the_context_loaded_reads_stale(self, tree):
        _index(tree, "bgp")
        ctx = _ctx(tree, _relative)
        # The context captured "fresh" when it loaded; the disk moves on after.
        ctx.workspace_context = MagicMock()
        ctx.workspace_context.protocol_indexes = {
            "bgp": MagicMock(staleness=MagicMock(status="fresh"))
        }
        assert _index_freshness(ctx, "bgp") == "fresh"

        source = tree / "protocol-testing" / "bgp" / "bgp_types.ivy"
        source.write_text(SOURCE + "type u\n")
        os.utime(source, (time.time() + 60, time.time() + 60))

        assert _index_freshness(ctx, "bgp") in {"stale_minor", "stale_major"}

    def test_no_protocol_or_no_directory_is_unknown(self, tree):
        ctx = _ctx(tree, _relative)

        assert _index_freshness(ctx, None) == "unknown"
        assert _index_freshness(ctx, "nope") == "unknown"

    def test_a_failed_read_is_unknown_with_a_warning(self, tree, monkeypatch, caplog):
        from ivy_lsp.lsp.index_builder import IndexBuilder

        def _boom(self, protocol_dir):
            raise RuntimeError("status blew up")

        monkeypatch.setattr(IndexBuilder, "check_status", _boom)
        with caplog.at_level(logging.WARNING):
            assert _index_freshness(_ctx(tree, _relative), "bgp") == "unknown"

        assert any(
            r.levelno == logging.WARNING and "bgp" in r.getMessage()
            for r in caplog.records
        )


# ---------------------------------------------------------------------------
# Ticket 16 ruling 1: no silent broad handler in a touched file
# ---------------------------------------------------------------------------

_TOUCHED = [
    "ivy_lsp/core/indexer/include_resolver.py",
    "ivy_lsp/mcp/context.py",
    "ivy_lsp/mcp/outcome.py",
    "ivy_lsp/mcp/server.py",
    "ivy_lsp/mcp/tools/_helpers.py",
    "ivy_lsp/mcp/tools/analysis.py",
    "ivy_lsp/mcp/tools/formatters/visualization.py",
    "ivy_lsp/mcp/tools/patterns.py",
    "ivy_lsp/mcp/tools/quality.py",
    "ivy_lsp/mcp/tools/traceability.py",
    "ivy_lsp/mcp/tools/workflow_state.py",
    "ivy_lsp/mcp/tools/workspace.py",
]


@pytest.mark.parametrize("path", _TOUCHED)
def test_no_silent_broad_handler_remains(path):
    assert find_silent_broad_handlers(path) == []
