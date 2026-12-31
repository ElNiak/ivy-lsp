"""A Language Server's stored start holds every protocol's graph, or is not taken.

The stored start fills the indexer from each protocol's stored index instead of
scanning the workspace. Its requirement graph is every protocol's stored graph,
merged by the rule the stdio route uses: one protocol with no stored graph, or
one whose graph that rule refuses, leaves the stored start unusable. So does one
with sources and no stored index that was loaded. The server scans the workspace
exactly as it does when no stored index has loaded.
Nothing is filled before that decision, so a refused start leaves no stored row
or symbol behind.

The start is also taken only once the background load of the stored indexes has
returned: a check made while it is still running would see the protocols loaded
so far and start from them alone.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Set
from unittest.mock import Mock, patch

import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.analysis.requirement_graph import RequirementNode
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.parsing import tiered_extractor
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.workspace import context as stored
from ivy_lsp.core.workspace.context import StalenessInfo, WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceLayer
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION
from ivy_lsp.lsp.server import IvyLanguageServer
from tests.helpers.mcp_child import build_toy_workspace

pytestmark = pytest.mark.unit

# quic last: a start that swaps the graph once per protocol keeps quic's alone.
_PROTOCOLS = ("apt", "bgp", "quic")
_ACCEPTABLE_MANIFEST = {
    "version": INDEX_FORMAT_VERSION,
    "default_parse_tier": "ast",
    "tier1_available": True,
}
_NOT_TAKEN = "Stored start not taken"


class _Workspace:
    """Three protocols on disk, one module each, and a stored index for each.

    No stored index is on disk: the tests hand the context the stored indexes,
    so a scan of the workspace can never supply a stored row or symbol.
    """

    def __init__(self, base: Path) -> None:
        base = Path(os.path.realpath(base))
        self.root = str(base / "ws")
        std = base / "std"
        std.mkdir()
        (std / "collections.ivy").write_text("#lang ivy1.7\n")
        self.modules: Dict[str, str] = {}
        for proto in _PROTOCOLS:
            path = os.path.join(self.root, "protocol-testing", proto, self._rel(proto))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(f"#lang ivy1.7\naction {proto}_step\n")
            self.modules[proto] = path
        self.resolver = IncludeResolver(
            self.root,
            ivy_include_path=str(std),
            workspace_layers=[
                WorkspaceLayer(
                    id=proto, include_paths=[f"protocol-testing/{proto}"], priority=1
                )
                for proto in _PROTOCOLS
            ],
        )
        self.resolver.create_staging_directory()
        self.resolver.build_layered_staging()

    @staticmethod
    def _rel(proto: str) -> str:
        return f"{proto}_stack/{proto}_mod.ivy"

    def stored(
        self,
        proto: str,
        *,
        graph: bool = True,
        staleness: str = "fresh",
        manifest: Optional[dict] = None,
    ) -> SimpleNamespace:
        """A protocol's stored index: a row and symbol only a stored start supplies."""
        rel = self._rel(proto)
        requirement_graph = None
        if graph:
            requirement_graph = ScopedRequirementModel()
            requirement_graph.add_requirement(
                RequirementNode(
                    id=f"{rel}:2",
                    kind="require",
                    formula_text="true",
                    line=2,
                    start_col=0,
                    file=rel,
                    monitor_action=f"{proto}_step",
                    mixin_kind="before",
                    extraction_tier="ast",
                )
            )
        symbol = IvySymbol(
            name=f"stored_{proto}_only", kind=SymbolKind.Function, range=(1, 0, 1, 10)
        )
        return SimpleNamespace(
            index_dir=os.path.join(self.root, "protocol-testing", proto, ".ivy-index"),
            manifest=dict(_ACCEPTABLE_MANIFEST if manifest is None else manifest),
            staleness=StalenessInfo(staleness, 0, 0),
            symbols={rel: [symbol.to_dict()]},
            includes=SimpleNamespace(to_edges=dict),
            exports={},
            requirement_graph=requirement_graph,
            semantic_model=None,
        )

    def loaded_context(self, indexes: Dict[str, SimpleNamespace]) -> WorkspaceContext:
        """A context whose load of the stored indexes has returned, holding *indexes*.

        The workspace holds no stored index on disk, so the load finds none; the
        context then holds the ones the test hands it, in the order given.
        """
        context = WorkspaceContext.detect_only(self.root)
        context.load_indexes()
        context.protocol_indexes.update(indexes)
        return context

    def loading_context(self, indexes: Dict[str, SimpleNamespace]) -> WorkspaceContext:
        """A context whose load has not returned: what a check made mid-load sees."""
        context = WorkspaceContext.detect_only(self.root)
        context.protocol_indexes.update(indexes)
        return context

    def start(self, context: WorkspaceContext) -> IvyLanguageServer:
        """Run a Language Server's indexer start on *context*."""
        server = IvyLanguageServer()
        server._parser = FallbackOnlyParser()
        server._workspace_context = context
        with (
            patch.object(server, "make_progress_callback", return_value=None),
            patch.object(server, "window_log_message"),
            patch.object(server, "window_show_message"),
            patch.object(server, "_send_model_ready_notification"),
        ):
            assert server._create_indexer(self.root, self.resolver)
        return server

    def stored_row_files(self, server: IvyLanguageServer) -> Set[str]:
        """The files of the rows the server's graph holds."""
        graph = server._indexer.requirement_graph
        return {node.file for node in graph.requirements.values()}

    @staticmethod
    def symbol_names(server: IvyLanguageServer) -> Set[str]:
        return {symbol.name for symbol in server._indexer.lookup_all_symbols()}


@pytest.fixture
def ws(tmp_path, monkeypatch):
    # Pinned so a refused manifest reads the same wherever the suite runs.
    monkeypatch.setattr(tiered_extractor, "tier1_available", lambda: True)
    workspace = _Workspace(tmp_path)
    yield workspace
    workspace.resolver.cleanup_staging()


def _not_taken_lines(caplog) -> List[str]:
    return [r.getMessage() for r in caplog.records if _NOT_TAKEN in r.getMessage()]


def _raising(error: Exception) -> Mock:
    return Mock(side_effect=error)


class TestAStoredStartHoldsEveryProtocol:
    def test_every_protocols_rows_reach_the_indexers_graph(self, ws, caplog):
        caplog.set_level(logging.INFO)
        context = ws.loaded_context({p: ws.stored(p) for p in _PROTOCOLS})

        server = ws.start(context)

        assert ws.stored_row_files(server) == set(ws.modules.values())
        assert {f"stored_{p}_only" for p in _PROTOCOLS} <= ws.symbol_names(server)
        assert _not_taken_lines(caplog) == []

    def test_the_graph_is_none_of_the_stored_graph_objects(self, ws):
        context = ws.loaded_context({p: ws.stored(p) for p in _PROTOCOLS})

        server = ws.start(context)

        graph = server._indexer.requirement_graph
        assert all(
            graph is not index.requirement_graph
            for index in context.protocol_indexes.values()
        )


class TestAStoredStartThatCannotBeTakenWhole:
    """The server scans the workspace, and says why, leaving no stored data behind."""

    def test_a_check_made_while_the_stored_indexes_load_scans(self, ws, caplog):
        caplog.set_level(logging.INFO)
        context = ws.loading_context({"apt": ws.stored("apt")})

        server = ws.start(context)

        assert ws.stored_row_files(server) == set()
        assert "stored_apt_only" not in ws.symbol_names(server)
        lines = _not_taken_lines(caplog)
        assert len(lines) == 1, lines
        assert "still loading" in lines[0]

    @pytest.mark.parametrize(
        ("bgp_index", "reason"),
        [
            ({"graph": False}, "bgp(no graph)"),
            ({"staleness": "stale_major"}, "bgp(stale_major)"),
            (
                {
                    "manifest": dict(
                        _ACCEPTABLE_MANIFEST, version=INDEX_FORMAT_VERSION - 1
                    )
                },
                f"bgp(not a Tier 1 index of format {INDEX_FORMAT_VERSION})",
            ),
        ],
        ids=["no-graph", "stale", "other-format"],
    )
    def test_one_protocol_the_merge_refuses_scans(self, ws, caplog, bgp_index, reason):
        caplog.set_level(logging.INFO)
        indexes = {
            "apt": ws.stored("apt"),
            "bgp": ws.stored("bgp", **bgp_index),
            "quic": ws.stored("quic"),
        }
        context = ws.loaded_context(indexes)

        server = ws.start(context)

        assert ws.stored_row_files(server) == set()
        assert not {f"stored_{p}_only" for p in _PROTOCOLS} & ws.symbol_names(server)
        lines = _not_taken_lines(caplog)
        assert len(lines) == 1, lines
        assert reason in lines[0]

    def test_a_protocol_with_no_stored_index_scans(self, ws, caplog):
        """The scan reads it live; the line names it and the call that builds it."""
        caplog.set_level(logging.INFO)
        context = ws.loaded_context({p: ws.stored(p) for p in ("apt", "bgp")})

        server = ws.start(context)

        assert ws.stored_row_files(server) == set()
        assert not {f"stored_{p}_only" for p in _PROTOCOLS} & ws.symbol_names(server)
        assert "quic_step" in ws.symbol_names(server)
        lines = _not_taken_lines(caplog)
        assert len(lines) == 1, lines
        named = 'quic(no stored index; build it with ivy_index(protocol="quic"), or '
        assert named in lines[0]

    def test_a_protocol_with_a_faulty_marker_scans(self, ws, caplog):
        """One faulty marker does not end the start: the scan reads its protocol."""
        caplog.set_level(logging.INFO)
        faulty = Path(ws.root, "protocol-testing", "quic", ".ivyworkspace")
        faulty.write_text('{"version": 3, "exclude_paths": 7}')
        Path(ws.root, ".ivyworkspace").write_text('{"version": 3}')
        context = ws.loaded_context({p: ws.stored(p) for p in ("apt", "bgp")})

        server = ws.start(context)

        assert {f"{p}_step" for p in _PROTOCOLS} <= ws.symbol_names(server)
        assert ws.stored_row_files(server) == set()
        lines = _not_taken_lines(caplog)
        assert len(lines) == 1, lines
        assert "quic(no stored index; " in lines[0]
        levels = [r.levelname for r in caplog.records if str(faulty) in r.getMessage()]
        assert levels == ["WARNING"]
        assert "indexing failed" not in caplog.text

    def test_no_stored_index_scans_and_says_so(self, ws, caplog):
        caplog.set_level(logging.INFO)

        ws.start(ws.loaded_context({}))

        lines = _not_taken_lines(caplog)
        assert len(lines) == 1, lines
        for proto in _PROTOCOLS:
            assert f'ivy_index(protocol="{proto}")' in lines[0]

    def test_a_workspace_with_no_protocol_scans_and_says_so(self, ws, caplog):
        caplog.set_level(logging.INFO)
        for module in ws.modules.values():
            os.remove(module)

        ws.start(ws.loaded_context({}))

        lines = _not_taken_lines(caplog)
        assert len(lines) == 1, lines
        assert "(no stored index)" in lines[0]


class TestTheLoadOfTheStoredIndexesReturns:
    def test_not_before_the_load(self, tmp_path):
        assert WorkspaceContext.detect_only(str(tmp_path)).indexes_loaded() is False

    def test_once_the_load_has_returned(self, tmp_path):
        context = WorkspaceContext.detect_only(str(tmp_path))

        context.load_indexes()

        assert context.indexes_loaded() is True

    def test_not_when_the_load_raised(self, tmp_path, monkeypatch):
        context = WorkspaceContext.detect_only(str(tmp_path))
        monkeypatch.setattr(
            "ivy_lsp.core.workspace.context.protocol_directories",
            _raising(OSError("the disk went away")),
        )

        with pytest.raises(OSError):
            context.load_indexes()

        assert context.indexes_loaded() is False

    def test_a_protocol_whose_load_fails_takes_no_other_ones_index(
        self, tmp_path, monkeypatch, caplog
    ):
        root = build_toy_workspace(tmp_path / "ws", ("apt", "bgp", "quic"))
        look = stored.scan_for_ivy_sources

        def _look(folder):
            if os.path.basename(folder) == "bgp":
                raise RuntimeError("no such reader")
            return look(folder)

        context = WorkspaceContext.detect_only(str(root))
        monkeypatch.setattr(stored, "scan_for_ivy_sources", _look)

        with caplog.at_level(logging.WARNING, logger="ivy_lsp"):
            context.load_indexes()

        assert sorted(context.protocol_indexes) == ["apt", "quic"]
        assert context.index_refusals == {
            "bgp": "its load failed: RuntimeError: no such reader"
        }
        assert context.indexes_loaded() is True
        assert "Loading the stored index of protocol bgp failed" in caplog.text


class TestAMergeThatFails:
    def test_leaves_the_start_to_the_scan(self, ws, monkeypatch, caplog):
        """The scan needs nothing of what is stored."""
        monkeypatch.setattr(
            "ivy_lsp.mcp.model_builder.merge_stored_requirement_graphs",
            _raising(RuntimeError("no such reader")),
        )
        caplog.set_level(logging.INFO)

        server = ws.start(ws.loaded_context({}))

        assert server._indexer.get_deep_index_progress()["file_statuses"]
        [line] = _not_taken_lines(caplog)
        assert "(their merge failed: RuntimeError: no such reader)" in line
