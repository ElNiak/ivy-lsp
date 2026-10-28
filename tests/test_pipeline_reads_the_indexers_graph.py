"""The analysis pipeline reads the indexer's current graph; a re-index restarts its record.

The pipeline holds no requirement graph of its own: it asks the indexer for
the current one each time it enriches a graph with a compile's actions and
each time a bulk Tier 1/Tier 2 pass filters its files by test scope, so a
re-index's new graph is the one both read. A re-index cancels the running
bulk pass, waits for it to stop, and forgets which files the pipeline has
analysed, so the next pass analyses every file in a test scope; and a bulk
pass asked for while another runs cancels it, so two never run at once. Each
test's compile-found actions survive every rebuild of the graph: the new
graph takes them over, and a compile delivered while it is being built still
reaches it.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List, Optional

import pytest

from ivy_lsp.core.adapters.null_adapter import NullAstEnrichmentAdapter
from ivy_lsp.core.adapters.protocols import CompileResult
from ivy_lsp.core.analysis.requirement_graph import RequirementNode
from ivy_lsp.core.analysis.test_scope import ExportImportInfo, ScopedRequirementModel
from ivy_lsp.core.compilation.ir import ActionIR, CompiledModuleIR
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.parallel_indexer import ParallelDeepIndexer, WorkerResult
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.workspace.detection import WorkspaceLayer
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION
from ivy_lsp.lsp.offline_index_loader import populate_from_offline_index
from ivy_lsp.lsp.ui.monitoring import handle_clear_cache, handle_reindex
from ivy_lsp.lsp.ui.status import ServerStateTracker
from ivy_lsp.mcp.model_builder import merge_stored_requirement_graphs

WAIT = 10.0
_TEST = "proto_tests/one_test.ivy"
_TEST_TEXT = "#lang ivy1.7\ninclude mod_a\ninclude mod_b\nexport action one_go\n"


class _Parser:
    """The pipeline's parser: every parse succeeds; one file's parse can wait."""

    def __init__(self) -> None:
        self.parsed: List[tuple] = []
        self._gate: Optional[tuple] = None

    def gate(self, filepath: str) -> tuple:
        """Make the next parse of *filepath* wait until released.

        Returns:
            The event set once that parse has started, and the one releasing it.
        """
        self._gate = (filepath, threading.Event(), threading.Event())
        return self._gate[1], self._gate[2]

    def parse(self, source: str, filepath: str) -> SimpleNamespace:
        self.parsed.append((threading.current_thread().name, filepath))
        gate = self._gate
        if gate is not None and gate[0] == filepath:
            self._gate = None
            gate[1].set()
            assert gate[2].wait(WAIT), "the gate was never released"
        return SimpleNamespace(success=True, ast=None, errors=[])


class _InstantManager:
    """A compiler manager that delivers each compile at once, with its order."""

    def __init__(self, found: Callable[[str], List[str]]) -> None:
        self._found = found
        self._order = 0

    def compile_async(self, source, filepath, callback) -> None:
        self._order += 1
        callback(_ir(filepath, self._found(filepath), self._order))

    def cached_count(self, test_files) -> int:
        return 0

    def get_stats(self) -> dict:
        return {"maxConcurrent": 1}


class _OnSaveCompiler:
    """The compiler adapter of an on-save compile: delivers the result it is given."""

    def __init__(self) -> None:
        self.result: Optional[CompileResult] = None

    def compile_background(self, source, filename, callback) -> None:
        callback(self.result)


def _ir(test: str, names: List[str], order: Optional[int]) -> CompiledModuleIR:
    return CompiledModuleIR(
        actions={n: ActionIR(name=n) for n in names},
        success=True,
        source_file=test,
        submission_order=order,
    )


class _Workspace:
    """A one-layer workspace on disk: one test entry point, its indexer and pipeline.

    The layer is staged, so the test's includes resolve across folders and a
    re-index sees a file removed from disk.
    """

    def __init__(self, root: Path, manager=None) -> None:
        base = Path(os.path.realpath(root))
        self.ws = base / "ws"
        self.root = str(self.ws / "protocol-testing" / "proto")
        self.compiler = _OnSaveCompiler()
        self.test = self._write(_TEST, _TEST_TEXT)
        self.mod_a = self._write(
            "proto_stack/mod_a.ivy", "#lang ivy1.7\naction a_step\n"
        )
        self.mod_b = self._write(
            "proto_stack/mod_b.ivy", "#lang ivy1.7\naction b_step\n"
        )
        self.mod_new = self._write(
            "proto_stack/mod_new.ivy", "#lang ivy1.7\naction new_step\n"
        )
        std = base / "std"
        std.mkdir()
        (std / "collections.ivy").write_text("#lang ivy1.7\n")
        self.resolver = IncludeResolver(
            str(self.ws),
            ivy_include_path=str(std),
            workspace_layers=[
                WorkspaceLayer(
                    id="proto", include_paths=["protocol-testing/proto"], priority=1
                )
            ],
        )
        self.resolver.create_staging_directory()
        self.resolver.build_layered_staging()
        self.indexer = WorkspaceIndexer(
            str(self.ws), FallbackOnlyParser(), self.resolver
        )
        self.indexer.index_workspace()
        self.parser = _Parser()
        self.pipeline = AnalysisPipeline(
            SemanticModel(),
            self.parser,
            NullAstEnrichmentAdapter(),
            self.compiler,
            compiler_manager=manager,
            graph_provider=lambda: self.indexer.requirement_graph,
        )
        self.indexer.set_analysis_pipeline(self.pipeline)

    def _write(self, rel: str, text: str) -> str:
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        return path

    def include_new_module(self) -> None:
        self._write(
            _TEST,
            _TEST_TEXT.replace("include mod_b\n", "include mod_b\ninclude mod_new\n"),
        )

    def scoped_files(self) -> List[str]:
        return [self.test, self.mod_a, self.mod_b]

    def deliver_compile(self, names: List[str], order: Optional[int] = 1) -> None:
        """Deliver an on-save compile of the test that found *names*."""
        self.compiler.result = CompileResult(
            success=True, ir=_ir(self.test, names, order), submission_order=order
        )
        self.pipeline.run_tier3_background(_TEST_TEXT, self.test)

    def reindex_with_dependents(self, filepath: str) -> None:
        """Re-index *filepath* and its includers, as an open or a save does."""
        generation = self.indexer.next_reindex_generation(filepath)
        self.indexer.reindex_file_with_dependents(filepath, generation)

    @property
    def graph(self) -> ScopedRequirementModel:
        return self.indexer.requirement_graph


@pytest.fixture
def ws(tmp_path):
    workspace = _Workspace(tmp_path)
    yield workspace
    workspace.resolver.cleanup_staging()


class _Pass(threading.Thread):
    """One bulk Tier 1/Tier 2 pass on its own thread."""

    def __init__(self, pipeline: AnalysisPipeline, files: List[str], name: str) -> None:
        super().__init__(name=name, daemon=True)
        self._pipeline = pipeline
        self._files = files
        self.result = None
        self.start()

    def run(self) -> None:
        self.result = self._pipeline.run_bulk_t1_t2(list(self._files))

    def finish(self):
        self.join(WAIT)
        assert not self.is_alive(), "the pass never finished"
        return self.result


class TestThePipelineFollowsTheIndexersGraph:
    def test_an_on_save_compile_after_a_reindex_lands_in_the_new_graph(self, ws):
        ws.indexer.reindex()

        ws.deliver_compile(["ext:only_compiled"])

        assert ws.graph.node_id_for(ws.test, "ext:only_compiled") in ws.graph.actions

    def test_a_bulk_compile_after_a_reindex_lands_in_the_new_graph(self, tmp_path):
        manager = _InstantManager(lambda _test: ["ext:bulk_only"])
        ws = _Workspace(tmp_path, manager=manager)
        try:
            ws.indexer.reindex()

            ws.pipeline.run_bulk_tier3([ws.test])

            assert ws.graph.node_id_for(ws.test, "ext:bulk_only") in ws.graph.actions
        finally:
            ws.resolver.cleanup_staging()

    def test_the_scope_filter_keeps_a_module_a_test_started_including(self, ws):
        ws.include_new_module()
        ws.indexer.reindex()

        ws.pipeline.run_bulk_t1_t2([ws.mod_new])

        assert ws.pipeline.is_file_analyzed(ws.mod_new)

    def test_the_scope_filter_still_keeps_tier_2_from_a_module_no_test_includes(
        self, ws
    ):
        ws.pipeline.run_bulk_t1_t2([ws.mod_new])

        assert not ws.pipeline.is_file_analyzed(ws.mod_new)
        assert ws.pipeline.unanalysed_files([ws.mod_new], 1) == []


class TestAReindexRestartsTheRecord:
    def test_a_reindex_forgets_every_analysed_file(self, ws):
        ws.pipeline.mark_files_analyzed(set(ws.scoped_files()))

        ws.indexer.reindex()

        assert not any(ws.pipeline.is_file_analyzed(f) for f in ws.scoped_files())

    def test_the_next_pass_analyses_every_scoped_file_again(self, ws):
        ws.pipeline.run_bulk_t1_t2(ws.scoped_files())
        ws.indexer.reindex()

        result = ws.pipeline.run_bulk_t1_t2(ws.scoped_files())

        assert result.total == 3

    def test_a_pass_running_at_the_reindex_leaves_no_mark(self, ws):
        entered, release = ws.parser.gate(ws.test)
        running = _Pass(ws.pipeline, ws.scoped_files(), "running-pass")
        assert entered.wait(WAIT), "the pass never reached its first file"
        reindex = threading.Thread(target=ws.indexer.reindex, daemon=True)
        reindex.start()
        reindex.join(0.3)
        assert reindex.is_alive(), "the re-index did not wait for the running pass"

        release.set()
        reindex.join(WAIT)

        assert not reindex.is_alive()
        assert running.finish().cancelled
        assert not any(ws.pipeline.is_file_analyzed(f) for f in ws.scoped_files())


class TestOneBulkPassAtATime:
    def test_a_second_pass_cancels_the_first_and_finishes_the_files(self, ws):
        entered, release = ws.parser.gate(ws.test)
        first = _Pass(ws.pipeline, ws.scoped_files(), "first-pass")
        assert entered.wait(WAIT)

        second = _Pass(ws.pipeline, ws.scoped_files(), "second-pass")
        release.set()

        assert first.finish().cancelled
        result = second.finish()
        assert not result.cancelled
        assert all(ws.pipeline.is_file_analyzed(f) for f in ws.scoped_files())
        assert result.t2_completed == len(ws.scoped_files()) - 1

    def test_the_two_passes_never_parse_at_the_same_time(self, ws):
        entered, release = ws.parser.gate(ws.test)
        first = _Pass(ws.pipeline, ws.scoped_files(), "first-pass")
        assert entered.wait(WAIT)
        second = _Pass(ws.pipeline, ws.scoped_files(), "second-pass")
        second.join(0.3)
        assert not any(name == "second-pass" for name, _f in ws.parser.parsed)

        release.set()
        first.finish()
        second.finish()

        names = [name for name, _f in ws.parser.parsed]
        last_first = max(i for i, n in enumerate(names) if n == "first-pass")
        first_second = min(i for i, n in enumerate(names) if n == "second-pass")
        assert last_first < first_second

    def test_a_shutdown_still_stops_a_pass(self, ws):
        stop = threading.Event()
        stop.set()

        result = ws.pipeline.run_bulk_t1_t2(ws.scoped_files(), cancel_event=stop)

        assert result.cancelled
        assert not any(ws.pipeline.is_file_analyzed(f) for f in ws.scoped_files())


class TestEveryRebuildKeepsATestsCompileFoundActions:
    def test_a_reindex_carries_them_into_the_graph_it_builds(self, ws):
        ws.deliver_compile(["ext:kept"])
        old = ws.graph

        ws.indexer.reindex()

        assert ws.graph is not old
        assert ws.graph.node_id_for(ws.test, "ext:kept") in ws.graph.compile_found_ids()

    def test_a_compile_delivered_while_the_new_graph_is_built_reaches_it(self, ws):
        old = ws.graph
        hand_over = old.hand_over_compile_found

        def _deliver_right_after_the_hand_over(successor) -> None:
            hand_over(successor)
            ws.deliver_compile(["ext:mid_rebuild"])

        old.hand_over_compile_found = _deliver_right_after_the_hand_over
        ws.indexer.reindex()

        assert (
            ws.graph.node_id_for(ws.test, "ext:mid_rebuild")
            in ws.graph.compile_found_ids()
        )

    def test_a_first_open_of_the_test_keeps_them(self, ws):
        ws.deliver_compile(["ext:kept"])

        ws.reindex_with_dependents(ws.test)

        assert ws.graph.node_id_for(ws.test, "ext:kept") in ws.graph.compile_found_ids()

    def test_a_modules_save_and_its_includer_pass_keep_them(self, ws):
        ws.deliver_compile(["ext:kept"])

        ws.reindex_with_dependents(ws.mod_a)

        assert ws.graph.node_id_for(ws.test, "ext:kept") in ws.graph.compile_found_ids()

    def test_the_stored_starts_graph_takes_them_over(self, ws):
        """A compile delivered before a stored start reaches the graph that start installs.

        The start installs every protocol's stored graph merged into a new
        model, one protocol included, so the stored row is read in the graph
        the indexer holds rather than in the stored graph object.
        """
        ws.deliver_compile(["ext:kept"])
        stored_graph = ScopedRequirementModel()
        stored_graph.add_requirement(
            RequirementNode(
                id=f"{_TEST}:4",
                kind="require",
                formula_text="true",
                line=4,
                col=0,
                file=_TEST,
                monitor_action="one_go",
                mixin_kind="before",
                extraction_tier="ast",
            )
        )
        stored = SimpleNamespace(
            index_dir=os.path.join(ws.root, ".ivy-index"),
            manifest={
                "version": INDEX_FORMAT_VERSION,
                "default_parse_tier": "ast",
                "tier1_available": True,
            },
            staleness=SimpleNamespace(status="fresh"),
            symbols={},
            includes=SimpleNamespace(to_edges=dict),
            exports={_TEST: ExportImportInfo(file=_TEST, exports=["one_go"])},
            requirement_graph=stored_graph,
            semantic_model=None,
        )
        merge = merge_stored_requirement_graphs(
            {"p": stored}, str(ws.ws), tier1_here=True
        )

        populate_from_offline_index(
            SimpleNamespace(protocol_indexes={"p": stored}),
            ws.indexer,
            requirement_graph=merge.graph,
        )

        assert ws.graph is merge.graph
        assert ws.test in {node.file for node in ws.graph.requirements.values()}
        assert ws.graph.node_id_for(ws.test, "ext:kept") in ws.graph.compile_found_ids()


class _DeepIndexed:
    """A workspace whose re-index runs a deep index; waits for each to end."""

    def __init__(self, root: Path, parser, tests: List[str], text: str) -> None:
        self.root = os.path.realpath(root)
        self.tests = []
        for rel in tests:
            path = os.path.join(self.root, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)
            self.tests.append(path)
        self.done = threading.Event()
        self.indexer = WorkspaceIndexer(
            self.root, parser, IncludeResolver(self.root), done_callback=self.done.set
        )
        self.compiler = _OnSaveCompiler()
        self.pipeline = AnalysisPipeline(
            SemanticModel(),
            _Parser(),
            NullAstEnrichmentAdapter(),
            self.compiler,
            graph_provider=lambda: self.indexer.requirement_graph,
        )
        self.indexer.set_analysis_pipeline(self.pipeline)
        self.index(self.indexer.index_workspace)

    def index(self, start: Callable[[], object]) -> None:
        self.done.clear()
        start()
        assert self.done.wait(WAIT * 3), "the deep index never ended"

    def deliver_compile(self, test: str, names: List[str]) -> None:
        self.compiler.result = CompileResult(
            success=True, ir=_ir(test, names, 1), submission_order=1
        )
        self.pipeline.run_tier3_background("", test)


@pytest.fixture
def parse_workers(monkeypatch):
    """Set the deep index's worker count for one test."""

    def _set(count: int) -> None:
        monkeypatch.setenv("IVY_LSP_PARSE_WORKERS", str(count))
        reset_config()

    yield _set
    monkeypatch.delenv("IVY_LSP_PARSE_WORKERS", raising=False)
    reset_config()


class TestTheDeepIndexKeepsThem:
    def test_the_serial_deep_index_keeps_them(self, tmp_path, parse_workers):
        pytest.importorskip("ivy")
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        parse_workers(1)
        ws = _DeepIndexed(
            tmp_path,
            IvyParserWrapper(),
            ["p_tests/solo_test.ivy"],
            "#lang ivy1.7\n\naction solo_go = {}\nexport solo_go\n",
        )
        ws.deliver_compile(ws.tests[0], ["ext:kept"])

        ws.index(ws.indexer.reindex)

        graph = ws.indexer.requirement_graph
        assert graph.node_id_for(ws.tests[0], "ext:kept") in graph.compile_found_ids()

    def test_the_parallel_deep_index_keeps_them(
        self, tmp_path, parse_workers, monkeypatch
    ):
        parse_workers(2)

        def _parse_files(self, filepaths):
            return {
                f: WorkerResult(filepath=f, success=True, symbols=[]) for f in filepaths
            }

        monkeypatch.setattr(ParallelDeepIndexer, "parse_files", _parse_files)
        ws = _DeepIndexed(
            tmp_path,
            _Parser(),
            [f"p_tests/t{i}_test.ivy" for i in range(4)],
            "#lang ivy1.7\n\naction go = {}\nexport go\n",
        )
        ws.deliver_compile(ws.tests[0], ["ext:kept"])

        ws.index(ws.indexer.reindex)

        graph = ws.indexer.requirement_graph
        assert graph.node_id_for(ws.tests[0], "ext:kept") in graph.compile_found_ids()


class _Server:
    """The language server as the re-index handlers read it."""

    def __init__(self, indexer, manager=None) -> None:
        self.indexer = indexer
        self.semantic_model = None
        self.compiler_manager = manager
        self.diagnostic_cache = None
        self.analysis_pipeline = None
        self.state_tracker = ServerStateTracker()

    def start_tier1_sweep(self) -> None:
        """The Re-index's Tier 1 sweep is tests/test_tier1_sweep.py's."""


class TestTheEditorsRequests:
    def test_a_reindex_restarts_the_pipelines_record(self, ws):
        assert not ws.pipeline.record_restarted()

        handle_reindex(_Server(ws.indexer))

        assert ws.pipeline.record_restarted()

    def test_clear_cache_forgets_every_compile_found_action(self, ws):
        ws.deliver_compile(["ext:gone"])
        manager = SimpleNamespace(invalidate_all=lambda: None)

        result = handle_clear_cache(_Server(ws.indexer, manager))

        assert result["success"]
        assert ws.graph.compile_found_ids() == frozenset()

    def test_a_test_gone_from_disk_takes_its_compile_found_actions(self, ws):
        ws.deliver_compile(["ext:gone"])
        os.remove(ws.test)

        handle_reindex(_Server(ws.indexer))

        assert ws.graph.node_id_for(ws.test, "ext:gone") not in ws.graph.actions
