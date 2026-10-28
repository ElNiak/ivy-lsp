"""The editor's Re-index and Clear cache read the workspace again from disk.

A re-index sees the files added or removed since the server started: an added
file is staged in its layer folder and its includes resolve; a removed file
leaves the file list, its layer folder, the indexes, the semantic model, the
compile cache and the editor's diagnostics. The staging folder keeps its path
and is re-linked in place, one name at a time. Clear cache does everything a
re-index does, then forgets every compile result the language server's
compiler manager holds.
"""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List

import pytest

from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import SymbolNode
from ivy_lsp.core.verification import staging_target_for
from ivy_lsp.core.workspace.detection import WorkspaceLayer
from ivy_lsp.lsp.diagnostics.publisher import DiagnosticCache
from ivy_lsp.lsp.ui.monitoring import handle_clear_cache, handle_reindex, register
from ivy_lsp.lsp.ui.status import ServerStateTracker

_TEST_TEXT = "#lang ivy1.7\n\ninclude proto_types\ninclude proto_old\n"


class _Workspace:
    """A one-layer workspace on disk, its resolver and its indexer."""

    def __init__(self, root: Path, layered: bool = True) -> None:
        self.ws = root / "ws"
        self.layer = self.ws / "protocol-testing" / "proto"
        (self.layer / "proto_stack").mkdir(parents=True)
        (self.layer / "proto_tests").mkdir()
        self.types = self._write("proto_stack/proto_types.ivy", "type proto_t\n")
        self.old = self._write("proto_stack/proto_old.ivy", "type proto_old_t\n")
        self.test = self._write("proto_tests/proto_test.ivy", _TEST_TEXT, lang=False)
        std = root / "std"
        std.mkdir()
        (std / "collections.ivy").write_text("#lang ivy1.7\n")
        layers = (
            [
                WorkspaceLayer(
                    id="proto", include_paths=["protocol-testing/proto"], priority=1
                )
            ]
            if layered
            else None
        )
        self.resolver = IncludeResolver(
            str(self.ws), ivy_include_path=str(std), workspace_layers=layers
        )
        self.resolver.create_staging_directory()
        if layered:
            self.resolver.build_layered_staging()
        self.root = self.resolver.to_config_dict()["staging_dir"]
        self.indexer = WorkspaceIndexer(
            str(self.ws), FallbackOnlyParser(), self.resolver
        )
        self.indexer.index_workspace()

    def _write(self, rel: str, body: str, lang: bool = True) -> str:
        path = self.layer / rel
        path.write_text(("#lang ivy1.7\n\n" if lang else "") + body)
        return str(path)

    def add(self, rel: str) -> str:
        """Add a module under the layer, and make the test include it."""
        path = self._write(rel, "type proto_extra_t\n")
        name = os.path.splitext(os.path.basename(rel))[0]
        Path(self.test).write_text(_TEST_TEXT + f"include {name}\n")
        return path

    def layer_folder(self) -> str:
        """The test's layer folder, read through the one staging lookup."""
        target, label = staging_target_for(self.test, self.root, self.resolver)
        assert label == "layer:proto", label
        return os.path.dirname(target)


@pytest.fixture
def workspace(tmp_path):
    ws = _Workspace(Path(os.path.realpath(tmp_path)))
    yield ws
    ws.resolver.cleanup_staging()


@pytest.fixture
def flat_workspace(tmp_path):
    ws = _Workspace(Path(os.path.realpath(tmp_path)), layered=False)
    yield ws
    ws.resolver.cleanup_staging()


class _Pipeline:
    """Records which files the analysis pipeline was told to analyse again."""

    def __init__(self) -> None:
        self.invalidated: List[set] = []

    def invalidate_files(self, filepaths: set) -> None:
        self.invalidated.append(set(filepaths))


def _server(ws: _Workspace) -> SimpleNamespace:
    """A server holding the real indexer, model, compiler manager and caches."""
    features: Dict[str, Callable] = {}

    def feature(name: str) -> Callable:
        def wrap(fn: Callable) -> Callable:
            features[name] = fn
            return fn

        return wrap

    return SimpleNamespace(
        indexer=ws.indexer,
        state_tracker=ServerStateTracker(),
        semantic_model=SemanticModel(),
        analysis_pipeline=_Pipeline(),
        compiler_manager=CompilerManager(staging_dir=ws.root, resolver=ws.resolver),
        diagnostic_cache=DiagnosticCache(),
        published=[],
        features=features,
        feature=feature,
        # The Re-index's Tier 1 sweep is tests/test_tier1_sweep.py's.
        start_tier1_sweep=lambda: None,
    )


@pytest.fixture
def server(workspace):
    srv = _server(workspace)
    srv.text_document_publish_diagnostics = srv.published.append
    yield srv
    srv.compiler_manager.shutdown()


class TestAnAddedFile:
    def test_a_reindex_lists_stages_and_resolves_it(self, workspace):
        extra = workspace.add("proto_stack/proto_extra.ivy")

        refresh = workspace.indexer.reindex()

        assert extra in workspace.resolver.find_all_ivy_files()
        target, label = staging_target_for(extra, workspace.root, workspace.resolver)
        assert label == "layer:proto"
        assert os.path.realpath(target) == extra
        assert workspace.resolver.resolve("proto_extra", workspace.test) == extra
        assert refresh.added == frozenset({extra})
        assert refresh.removed == frozenset()

    def test_the_staging_root_keeps_its_path_and_its_stdlib_links(self, workspace):
        workspace.add("proto_stack/proto_extra.ivy")

        workspace.indexer.reindex()

        assert workspace.resolver.to_config_dict()["staging_dir"] == workspace.root
        assert os.path.isdir(workspace.root)
        assert os.path.lexists(
            os.path.join(workspace.layer_folder(), "collections.ivy")
        )

    def test_an_unlayered_workspace_stages_it_in_the_root(self, flat_workspace):
        extra = flat_workspace.add("proto_stack/proto_extra.ivy")

        flat_workspace.indexer.reindex()

        assert extra in flat_workspace.resolver.find_all_ivy_files()
        staged = flat_workspace.resolver.get_staged_path(extra)
        assert staged == os.path.join(flat_workspace.root, "proto_extra.ivy")
        assert os.path.lexists(os.path.join(flat_workspace.root, "collections.ivy"))


class TestARemovedFile:
    def test_a_reindex_drops_it_from_the_list_the_layer_and_the_indexes(
        self, workspace
    ):
        layer_folder = workspace.layer_folder()
        assert workspace.old in workspace.resolver.find_all_ivy_files()
        assert os.path.lexists(os.path.join(layer_folder, "proto_old.ivy"))
        os.remove(workspace.old)

        refresh = workspace.indexer.reindex()

        assert workspace.old not in workspace.resolver.find_all_ivy_files()
        assert not os.path.lexists(os.path.join(layer_folder, "proto_old.ivy"))
        edges = workspace.indexer.include_graph.to_edges()
        assert workspace.old not in edges
        assert all(workspace.old not in targets for targets in edges.values())
        assert not workspace.indexer.requirement_graph.get_tests_for_file(workspace.old)
        assert refresh.removed == frozenset({workspace.old})

    def test_an_unlayered_workspace_unlinks_it_from_the_root(self, flat_workspace):
        os.remove(flat_workspace.old)

        flat_workspace.indexer.reindex()

        assert flat_workspace.old not in flat_workspace.resolver.find_all_ivy_files()
        assert flat_workspace.resolver.get_staged_path(flat_workspace.old) is None
        assert not os.path.lexists(os.path.join(flat_workspace.root, "proto_old.ivy"))

    def test_its_rows_compile_result_and_diagnostics_go(self, workspace, server):
        old = workspace.old
        uri = Path(old).as_uri()
        server.semantic_model.add_node(
            SymbolNode(
                id=f"{old}:3:proto_old_t",
                name="proto_old_t",
                qualified_name="proto_old_t",
                kind="type",
                file=old,
                line=3,
            )
        )
        server.compiler_manager._cache[old] = SimpleNamespace()
        server.diagnostic_cache.update_fast(uri, "text", [])
        os.remove(old)
        handed: List[str] = []

        result = handle_reindex(server, on_removed=handed.extend)

        assert result["success"] is True
        assert server.semantic_model.get_nodes_in_file(old) == []
        assert server.analysis_pipeline.invalidated == [{old}]
        assert server.compiler_manager.get_stats()["cachedFiles"] == 0
        assert server.diagnostic_cache.get(uri) is None
        assert handed == [old]

    def test_the_request_publishes_an_empty_list_for_it(self, workspace, server):
        register(server)
        os.remove(workspace.old)

        async def request() -> dict:
            result = await server.features["ivy/reindex"]()
            await asyncio.sleep(0)
            return result

        result = asyncio.run(request())

        assert result["success"] is True
        assert [(p.uri, p.diagnostics) for p in server.published] == [
            (Path(workspace.old).as_uri(), [])
        ]


class TestClearCache:
    def test_it_rebuilds_staging_in_place_and_forgets_every_compile_result(
        self, workspace, server
    ):
        mcp_manager = CompilerManager(staging_dir=workspace.root)
        try:
            mcp_manager._cache[workspace.test] = SimpleNamespace()
            server.compiler_manager._cache[workspace.test] = SimpleNamespace()

            result = handle_clear_cache(server)

            assert result["success"] is True
            assert workspace.resolver.to_config_dict()["staging_dir"] == workspace.root
            assert os.path.isdir(workspace.root)
            assert (
                workspace.resolver.resolve("proto_types", workspace.test)
                == workspace.types
            )
            assert server.compiler_manager.get_stats()["cachedFiles"] == 0
            assert mcp_manager.get_stats()["cachedFiles"] == 1
        finally:
            mcp_manager.shutdown()


def _misses_while(
    folder: Path,
    names: List[str],
    relink: Callable[[int], None],
    rounds: int,
    stop_early: bool = False,
) -> Dict[str, int]:
    """Count names found missing by a poller while *relink* runs *rounds* times.

    The poller checks every name in turn, over and over, from its own thread.
    With *stop_early*, the rounds end at the first round after a miss.
    """
    misses = 0
    polls = 0
    done = threading.Event()

    def poll() -> None:
        nonlocal misses, polls
        while not done.is_set():
            for name in names:
                if not os.path.lexists(folder / name):
                    misses += 1
            polls += 1

    poller = threading.Thread(target=poll, daemon=True)
    poller.start()
    ran = 0
    try:
        for i in range(rounds):
            relink(i)
            ran += 1
            if stop_early and misses:
                break
    finally:
        done.set()
        poller.join(timeout=10)
    return {"misses": misses, "polls": polls, "rounds": ran}


def _two_target_sets(tmp_path: Path, count: int):
    names = [f"m{i:03d}.ivy" for i in range(count)]
    sets = []
    for side in ("a", "b"):
        folder = tmp_path / side
        folder.mkdir()
        for name in names:
            (folder / name).write_text("#lang ivy1.7\n")
        sets.append({name: str(folder / name) for name in names})
    stage = tmp_path / "stage"
    stage.mkdir()
    return names, sets, stage


def _plain_relink(directory: str, links: Dict[str, str]) -> None:
    """A relink without renames: unlink every link, then link every name."""
    for entry in os.scandir(directory):
        if entry.is_symlink():
            os.unlink(entry.path)
    for name, target in links.items():
        os.symlink(target, os.path.join(directory, name))


class TestTheRelink:
    def test_a_poller_never_finds_a_name_missing(self, tmp_path):
        from ivy_lsp.core.staging.flat import relink_in_place

        names, (links_a, links_b), stage = _two_target_sets(tmp_path, 200)
        relink_in_place(str(stage), links_a)

        seen = _misses_while(
            stage,
            names,
            lambda i: relink_in_place(str(stage), links_b if i % 2 == 0 else links_a),
            rounds=40,
        )

        assert seen["polls"] > 0
        assert seen["misses"] == 0
        assert {os.readlink(stage / name) for name in names} == set(links_a.values())

    def test_the_same_poller_catches_a_plain_relink(self, tmp_path):
        names, (links_a, links_b), stage = _two_target_sets(tmp_path, 200)
        _plain_relink(str(stage), links_a)

        seen = _misses_while(
            stage,
            names,
            lambda i: _plain_relink(str(stage), links_b if i % 2 == 0 else links_a),
            rounds=400,
            stop_early=True,
        )

        assert seen["misses"] > 0

    def test_it_removes_only_the_links_no_longer_wanted(self, tmp_path):
        from ivy_lsp.core.staging.flat import relink_in_place

        target = tmp_path / "kept.ivy"
        target.write_text("#lang ivy1.7\n")
        stage = tmp_path / "stage"
        stage.mkdir()
        os.symlink(str(target), stage / "kept.ivy")
        os.symlink(str(target), stage / "gone.ivy")
        (stage / ".ivy-lsp-owner").write_text("{}")
        (stage / "layer_proto").mkdir()

        relink_in_place(str(stage), {"kept.ivy": str(target)})

        assert sorted(os.listdir(stage)) == [
            ".ivy-lsp-owner",
            "kept.ivy",
            "layer_proto",
        ]
