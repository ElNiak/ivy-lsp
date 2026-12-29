"""Engine Landing ticket 13 (ticket 49 rulings 4 and 6): the ``protocols`` map.

``ivy_workspace(action="list")`` and ``ivy_status(mode="health")`` both carry
``protocols: {<dir name>: {"files": <int>, "status": <str>}}`` for every
protocol's directory under ``protocol-testing/``. ``files`` counts the results of
``find_ivy_files(root)`` that fall under that directory (in sidecar mode those
come back absolute, so they are normalised against the root); ``status`` is a
live ``IndexBuilder.check_status`` at call time. A source-less directory is
listed ``empty``, never hidden; a directory with sources and no index reads
``stale_major``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

import pytest
from _protocol_tree import build_protocol_tree

from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.infra.utils.ivy_output import find_ivy_files
from ivy_lsp.lsp.index_builder import IndexBuilder
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools.formatters import format_tool_body
from tests.helpers.mcp_helpers import extract_text

pytestmark = pytest.mark.unit

EXPECTED = {
    "bgp": {"files": 1, "status": "fresh"},
    "http": {"files": 0, "status": "empty"},
    "patterns": {"files": 0, "status": "empty"},
    "quic": {"files": 2, "status": "stale_major"},
}


def _relative_finder(root: str) -> list[str]:
    return find_ivy_files(root)


def _absolute_finder(root: str) -> list[str]:
    return [os.path.join(root, p) for p in find_ivy_files(root)]


FINDERS = pytest.mark.parametrize(
    "finder", [_relative_finder, _absolute_finder], ids=["relative", "absolute"]
)


@pytest.fixture
def tree(tmp_path):
    return build_protocol_tree(tmp_path)


@dataclass
class _WorkspaceToolContext:
    """The fields ``ivy_workspace`` reads, and no ``find_ivy_files``."""

    root: str
    active_workspace: Any = None
    workspace_groups: dict = field(default_factory=dict)
    include_resolver: Any = field(default_factory=lambda: MagicMock(places_of_links={}))

    def build_context_metadata(self) -> dict:
        return {}


def _workspace_list_tool(ctx):
    from ivy_lsp.mcp.tools.workspace import register_workspace_tools

    captured = {}

    def capture_tool():
        def decorator(fn):
            captured["fn"] = fn
            return fn

        return decorator

    mcp = MagicMock()
    mcp.tool = capture_tool
    register_workspace_tools(mcp, ctx)
    return captured["fn"]


class TestWorkspaceList:
    @FINDERS
    async def test_list_carries_the_protocols_map(self, tree, finder):
        ctx = _WorkspaceToolContext(root=str(tree), workspace_groups={"quic": ["a"]})
        ctx.find_ivy_files = finder

        result = await _workspace_list_tool(ctx)(action="list")

        assert result.get("protocols") == EXPECTED
        assert result["available_groups"] == {"quic": ["a"]}
        assert result["active_group"] is None

    async def test_list_tolerates_a_context_without_find_ivy_files(self, tree):
        ctx = _WorkspaceToolContext(root=str(tree))

        result = await _workspace_list_tool(ctx)(action="list")

        assert result["success"] is True
        assert "protocols" in result
        assert result["protocols"] == {
            name: {"files": 0, "status": entry["status"]}
            for name, entry in EXPECTED.items()
        }

    async def test_an_empty_directory_is_listed_never_hidden(self, tree):
        ctx = _WorkspaceToolContext(root=str(tree))
        ctx.find_ivy_files = _relative_finder

        result = await _workspace_list_tool(ctx)(action="list")

        assert "protocols" in result
        assert result["protocols"]["patterns"] == {"files": 0, "status": "empty"}
        assert result["protocols"]["http"] == {"files": 0, "status": "empty"}

    async def test_a_directory_every_search_skips_is_not_a_protocol(self, tree):
        """``ivy_index`` builds it no index either, and no reader looks for one."""
        build = tree / "protocol-testing" / "build"
        build.mkdir()
        (build / "made.ivy").write_text("#lang ivy1.7\ntype t\n")
        ctx = _WorkspaceToolContext(root=str(tree))
        ctx.find_ivy_files = _relative_finder

        listed = (await _workspace_list_tool(ctx)(action="list"))["protocols"]
        config = WorkspaceConfig(workspace_root=str(tree))
        built = IndexBuilder(str(tree), config, fast=True, force=True).build_all()
        loaded = WorkspaceContext.load(str(tree)).protocol_indexes

        assert sorted(listed) == ["bgp", "http", "patterns", "quic"]
        assert sorted(s["protocol"] for s in built) == ["bgp", "quic"]
        assert sorted(loaded) == ["bgp", "quic"]
        assert not (build / ".ivy-index").exists()

    async def test_hidden_directories_and_stray_files_are_not_protocols(self, tree):
        ctx = _WorkspaceToolContext(root=str(tree))
        ctx.find_ivy_files = _relative_finder

        result = await _workspace_list_tool(ctx)(action="list")

        assert "protocols" in result
        assert sorted(result["protocols"]) == ["bgp", "http", "patterns", "quic"]


class TestHealth:
    @FINDERS
    async def test_health_carries_the_protocols_map(self, tree, finder):
        ctx = ToolContext(root=str(tree), staging_dir=None)
        ctx.find_ivy_files = finder

        result = await create_mcp_app(ctx).call_tool("ivy_status", {"mode": "health"})
        health = json.loads(extract_text(result))

        assert health.get("protocols") == EXPECTED

    async def test_health_still_reports_the_whole_workspace_file_count(self, tree):
        ctx = ToolContext(root=str(tree), staging_dir=None)
        ctx.find_ivy_files = _relative_finder

        result = await create_mcp_app(ctx).call_tool("ivy_status", {"mode": "health"})
        health = json.loads(extract_text(result))

        assert health["workspace_files"] == 3


class TestProtocolsSummaryFailures:
    def test_a_finder_that_raises_warns_and_omits_the_map(self, tree, caplog):
        from ivy_lsp.mcp.tools.workspace import protocols_summary

        def _broken(_root):
            raise RuntimeError("discovery blew up")

        ctx = _WorkspaceToolContext(root=str(tree))
        ctx.find_ivy_files = _broken
        with caplog.at_level(logging.WARNING):
            assert protocols_summary(ctx) is None

        assert any(
            r.levelno == logging.WARNING and str(tree) in r.getMessage()
            for r in caplog.records
        )

    def test_a_status_that_raises_warns_and_omits_that_directory(
        self, tree, caplog, monkeypatch
    ):
        from ivy_lsp.lsp.index_builder import IndexBuilder
        from ivy_lsp.mcp.tools.workspace import protocols_summary

        real = IndexBuilder.check_status

        def _flaky(self, protocol_dir):
            if os.path.basename(protocol_dir) == "quic":
                raise RuntimeError("status blew up")
            return real(self, protocol_dir)

        monkeypatch.setattr(IndexBuilder, "check_status", _flaky)
        ctx = _WorkspaceToolContext(root=str(tree))
        ctx.find_ivy_files = _relative_finder
        with caplog.at_level(logging.WARNING):
            summary = protocols_summary(ctx)

        assert sorted(summary) == ["bgp", "http", "patterns"]
        assert any(
            r.levelno == logging.WARNING and "quic" in r.getMessage()
            for r in caplog.records
        )


def test_rendered_health_text_names_each_protocol_and_its_status():
    text = format_tool_body(
        "ivy_status",
        {
            "mode": "health",
            "server": {"workspace": "/w"},
            "model_status": {"state": "ready"},
            "protocols": {
                "bgp": {"files": 51, "status": "fresh"},
                "patterns": {"files": 0, "status": "empty"},
                "quic": {"files": 7, "status": "stale_major"},
            },
        },
    )

    assert "Protocols" in text
    assert re.search(r"patterns\W+empty\W+0", text), text
    assert re.search(r"bgp\W+fresh\W+51", text), text
    assert re.search(r"quic\W+stale_major\W+7", text), text
