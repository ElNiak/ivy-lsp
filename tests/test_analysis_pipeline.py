"""Tests for the three-tier analysis pipeline orchestrator."""

import logging
import threading
import unittest.mock as mock
from types import SimpleNamespace

import pytest

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.adapters.protocols import TypeAnnotation
from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.parsing.parser_session import ParseResult
from ivy_lsp.core.semantic import analysis_pipeline as ap
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcAnnotation, SymbolNode, TypeNode
from ivy_lsp.lsp.commands_helpers import resolve_tester_target
from tests.helpers import save_targets
from tests.helpers.clocks import WallClock
from tests.helpers.log_records import without_session_notice
from tests.helpers.null_parser import NullParserAdapter

# ---------------------------------------------------------------------------
# Helper: stub adapters that return controllable data
# ---------------------------------------------------------------------------


class StubParserAdapter:
    """Parser adapter that returns a configurable ParseResult."""

    def __init__(self, success: bool = True) -> None:
        self._success = success

    def parse(self, source: str, filename: str) -> ParseResult:
        if self._success:
            # Return a non-None AST sentinel so enrichment runs
            return ParseResult(
                ast={"stub": True}, errors=[], success=True, filename=filename
            )
        return ParseResult(ast=None, errors=[], success=False, filename=filename)


class StubEnrichmentAdapter:
    """Enrichment adapter returning preset TypeAnnotation list."""

    def __init__(self, annotations=None) -> None:
        self._annotations = annotations or []

    def extract_type_info(self, ast, filename, source):
        return list(self._annotations)


# ---------------------------------------------------------------------------
# Tier 1 tests
# ---------------------------------------------------------------------------


class TestTier1:
    """Tier 1 should parse RFC annotations and populate the model."""

    def test_tier1_populates_rfc_annotations(self):
        model = SemanticModel()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

        source = "require x > 0; # [rfc9000:4.1]\nrequire y > 0;"
        pipeline.run_tier1(source, "test.ivy")

        nodes = model.get_nodes_in_file("test.ivy")
        assert len(nodes) == 1
        ann = nodes[0]
        assert isinstance(ann, RfcAnnotation)
        assert ann.tags == ["rfc9000:4.1"]
        assert ann.file == "test.ivy"
        assert ann.line == 0

    def test_tier1_multi_annotations(self):
        model = SemanticModel()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

        source = (
            "require x; # [rfc9000:4.1]\n"
            "plain code\n"
            "require y; # [rfc9000:8.1, rfc9000:17.2]\n"
        )
        pipeline.run_tier1(source, "multi.ivy")

        nodes = model.get_nodes_in_file("multi.ivy")
        assert len(nodes) == 2
        tags_collected = []
        for n in nodes:
            assert isinstance(n, RfcAnnotation)
            tags_collected.extend(n.tags)
        assert "rfc9000:4.1" in tags_collected
        assert "rfc9000:8.1" in tags_collected
        assert "rfc9000:17.2" in tags_collected

    def test_tier1_no_annotations_produces_empty_model(self):
        model = SemanticModel()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

        source = "type cid\ntype pkt_num\n"
        pipeline.run_tier1(source, "noann.ivy")

        assert model.node_count() == 0
        assert model.edge_count() == 0

    def test_tier1_replaces_previous_tier1_data(self):
        model = SemanticModel()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

        source_v1 = "require x; # [rfc9000:4.1]\n"
        pipeline.run_tier1(source_v1, "test.ivy")
        assert model.node_count() == 1

        # Second tier1 call with different content replaces old data
        source_v2 = "require y; # [rfc9000:8.1]\nrequire z; # [rfc9000:17.2]\n"
        pipeline.run_tier1(source_v2, "test.ivy")
        nodes = model.get_nodes_in_file("test.ivy")
        assert len(nodes) == 2
        tags = []
        for n in nodes:
            tags.extend(n.tags)
        assert "rfc9000:4.1" not in tags
        assert "rfc9000:8.1" in tags
        assert "rfc9000:17.2" in tags


# ---------------------------------------------------------------------------
# Tier 2 tests
# ---------------------------------------------------------------------------


class TestTier2:
    """Tier 2 should parse AST and extract type/symbol info."""

    def test_tier2_with_null_adapters_keeps_the_lexer_tiers_rows(self):
        """A parse that fails leaves the RFC annotations and the lexer tier's rows."""
        model = SemanticModel()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

        source = "require x; # [rfc9000:4.1]\ntype cid\n"
        pipeline.run_tier2(source, "test.ivy")

        nodes = model.get_nodes_in_file("test.ivy")
        assert sorted(type(n).__name__ for n in nodes) == ["RfcAnnotation", "TypeNode"]
        assert [n.qualified_name for n in model.get_nodes_by_type(TypeNode)] == ["cid"]

    def test_tier2_creates_type_nodes(self):
        """Stub adapter returning a type annotation should produce TypeNode."""
        model = SemanticModel()
        ta = TypeAnnotation(
            name="cid",
            qualified_name="quic.cid",
            sort_name="type",
            line=5,
            is_enum=False,
        )
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=StubParserAdapter(success=True),
            enrichment_adapter=StubEnrichmentAdapter([ta]),
            compiler_adapter=NullCompilerAdapter(),
        )

        source = "type cid\n"
        pipeline.run_tier2(source, "types.ivy")

        type_nodes = model.get_nodes_by_type(TypeNode)
        assert len(type_nodes) == 1
        assert type_nodes[0].name == "cid"
        assert type_nodes[0].qualified_name == "quic.cid"
        assert type_nodes[0].tier == "tier2"
        # An annotation's line counts from 0, a node's from 1.
        assert type_nodes[0].line == 6
        assert type_nodes[0].id == "types.ivy:6:quic.cid:type"

    def test_tier2_creates_symbol_nodes_for_actions(self):
        """Stub adapter returning action type annotation -> SymbolNode."""
        model = SemanticModel()
        ta = TypeAnnotation(
            name="send",
            qualified_name="quic.send",
            sort_name="action",
            arity=2,
            params=["src:cid", "dst:cid"],
            return_sort=None,
            line=10,
            is_enum=False,
        )
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=StubParserAdapter(success=True),
            enrichment_adapter=StubEnrichmentAdapter([ta]),
            compiler_adapter=NullCompilerAdapter(),
        )

        source = "action send(src:cid, dst:cid)\n"
        pipeline.run_tier2(source, "actions.ivy")

        sym_nodes = model.get_nodes_by_type(SymbolNode)
        assert len(sym_nodes) == 1
        assert sym_nodes[0].name == "send"
        assert sym_nodes[0].kind == "action"
        assert sym_nodes[0].params == ["src:cid", "dst:cid"]
        assert sym_nodes[0].tier == "tier2"
        assert sym_nodes[0].line == 11
        assert sym_nodes[0].id == "actions.ivy:11:quic.send:symbol"

    def test_tier2_gives_no_line_to_a_declaration_whose_line_is_unknown(self):
        """An unknown line stays 0, which no reader takes for the file's first line."""
        model = SemanticModel()
        ta = TypeAnnotation(name="cid", qualified_name="cid", sort_name="cid")
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=StubParserAdapter(success=True),
            enrichment_adapter=StubEnrichmentAdapter([ta]),
            compiler_adapter=NullCompilerAdapter(),
        )

        pipeline.run_tier2("#lang ivy1.7\ntype cid\n", "types.ivy")

        assert [n.line for n in model.get_nodes_by_type(TypeNode)] == [0]

    def test_tier2_makes_no_edge_for_an_actions_parameters(self):
        """The semantic model's only edges are calls: a parameter's sort gives none."""
        model = SemanticModel()
        ta = TypeAnnotation(
            name="send",
            qualified_name="quic.send",
            sort_name="action",
            arity=2,
            params=["src:cid", "dst:pkt_num"],
            line=10,
            is_enum=False,
        )
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=StubParserAdapter(success=True),
            enrichment_adapter=StubEnrichmentAdapter([ta]),
            compiler_adapter=NullCompilerAdapter(),
        )

        pipeline.run_tier2("action send(src:cid, dst:pkt_num)\n", "edges.ivy")

        sym_nodes = model.get_nodes_by_type(SymbolNode)
        assert len(sym_nodes) == 1
        assert sym_nodes[0].params == ["src:cid", "dst:pkt_num"]
        assert model.edge_count() == 0

    def test_tier2_creates_enum_as_type_node(self):
        """Enum types should be TypeNode regardless of sort_name."""
        model = SemanticModel()
        ta = TypeAnnotation(
            name="stream_kind",
            qualified_name="quic.stream_kind",
            sort_name="action",  # even if sort_name is action, is_enum overrides
            is_enum=True,
            variants=["unidir", "bidir"],
            line=3,
        )
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=StubParserAdapter(success=True),
            enrichment_adapter=StubEnrichmentAdapter([ta]),
            compiler_adapter=NullCompilerAdapter(),
        )

        pipeline.run_tier2("type stream_kind = {unidir, bidir}\n", "enum.ivy")

        type_nodes = model.get_nodes_by_type(TypeNode)
        assert len(type_nodes) == 1
        assert type_nodes[0].is_enum is True
        assert type_nodes[0].variants == ["unidir", "bidir"]
        # Should NOT be a SymbolNode
        assert len(model.get_nodes_by_type(SymbolNode)) == 0

    def test_tier2_includes_rfc_annotations(self):
        """Tier 2 should also produce RFC annotations alongside AST nodes."""
        model = SemanticModel()
        ta = TypeAnnotation(
            name="cid",
            qualified_name="cid",
            sort_name="type",
            line=1,
            is_enum=False,
        )
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=StubParserAdapter(success=True),
            enrichment_adapter=StubEnrichmentAdapter([ta]),
            compiler_adapter=NullCompilerAdapter(),
        )

        source = "type cid\nrequire x; # [rfc9000:4.1]\n"
        pipeline.run_tier2(source, "mixed.ivy")

        all_nodes = model.get_nodes_in_file("mixed.ivy")
        type_nodes = [n for n in all_nodes if isinstance(n, TypeNode)]
        ann_nodes = [n for n in all_nodes if isinstance(n, RfcAnnotation)]
        assert len(type_nodes) == 1
        assert len(ann_nodes) == 1

    def test_tier2_overwrites_tier1(self):
        """Tier 2 data should replace tier 1 data for the same file."""
        model = SemanticModel()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

        source = "require x; # [rfc9000:4.1]\n"
        pipeline.run_tier1(source, "test.ivy")
        assert model.node_count() == 1

        # tier2 replaces tier1 nodes (same IDs)
        pipeline.run_tier2(source, "test.ivy")
        nodes = model.get_nodes_in_file("test.ivy")
        # Still 1 annotation (null parse fails, so only annotations from tier2)
        assert len(nodes) == 1
        assert isinstance(nodes[0], RfcAnnotation)

    def test_tier2_parse_failure_still_produces_annotations(self):
        """If parse fails, tier2 should still capture RFC annotations."""
        model = SemanticModel()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=StubParserAdapter(success=False),
            enrichment_adapter=StubEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

        source = "broken syntax !!!\nrequire x; # [rfc9000:4.1]\n"
        pipeline.run_tier2(source, "broken.ivy")

        nodes = model.get_nodes_in_file("broken.ivy")
        assert len(nodes) == 1
        assert isinstance(nodes[0], RfcAnnotation)


# ---------------------------------------------------------------------------
# Tier 3 tests
# ---------------------------------------------------------------------------


class StubCompilerAdapter:
    """Compiler adapter returning configurable CompileResult."""

    def __init__(self, success: bool = True, ir=None) -> None:
        self._success = success
        self._ir = ir
        self._callback_called = False

    def compile(self, source: str, filename: str):
        from ivy_lsp.core.adapters.protocols import CompileResult

        return CompileResult(success=self._success, ir=self._ir)

    def compile_background(self, source, filename, callback=None):
        result = self.compile(source, filename)
        if callback:
            self._callback_called = True
            callback(result)


class TestTier3:
    """Tier 3 tests -- verify callback behavior."""

    def test_tier3_is_noop_with_null_adapter(self):
        model = SemanticModel()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

        # Should not raise
        pipeline.run_tier3_background("type cid\n", "test.ivy")
        assert model.node_count() == 0

    def test_tier3_callback_on_success(self):
        model = SemanticModel()
        compiler = StubCompilerAdapter(success=True)
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=compiler,
        )

        pipeline.run_tier3_background("type cid\n", "test.ivy")
        assert compiler._callback_called

    def test_tier3_callback_on_failure_does_not_update_model(self):
        model = SemanticModel()
        # Pre-populate with tier1 data
        from ivy_lsp.core.semantic.nodes import RfcAnnotation

        model.add_node(
            RfcAnnotation(id="test.ivy:0:0", file="test.ivy", line=0, tags=["x"])
        )

        compiler = StubCompilerAdapter(success=False)
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=compiler,
        )

        pipeline.run_tier3_background("bad code\n", "test.ivy")
        # Pre-existing node should still be there (failure doesn't clear)
        assert model.node_count() == 1


# ---------------------------------------------------------------------------
# analyze() orchestration tests
# ---------------------------------------------------------------------------


class TestAnalyzeOrchestration:
    """Verify analyze() dispatches correct tiers based on trigger."""

    def _make_pipeline(self, model):
        return AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

    def test_change_trigger_runs_tier1_and_tier2(self):
        model = SemanticModel()
        pipeline = self._make_pipeline(model)

        source = "require x; # [rfc9000:4.1]\n"
        pipeline.analyze(source, "test.ivy", trigger="change")

        # tier2 overwrites tier1 -> should still have annotation
        nodes = model.get_nodes_in_file("test.ivy")
        assert len(nodes) == 1
        assert isinstance(nodes[0], RfcAnnotation)

    def test_save_trigger_runs_all_tiers(self):
        model = SemanticModel()
        pipeline = self._make_pipeline(model)

        source = "require x; # [rfc9000:4.1]\n"
        pipeline.analyze(source, "test.ivy", trigger="save")

        nodes = model.get_nodes_in_file("test.ivy")
        assert len(nodes) == 1  # tier3 is noop

    def test_command_trigger_runs_only_tier3(self):
        model = SemanticModel()
        pipeline = self._make_pipeline(model)

        source = "require x; # [rfc9000:4.1]\n"
        pipeline.analyze(source, "test.ivy", trigger="command")

        # tier3 is noop, tier1/tier2 were NOT run
        assert model.node_count() == 0

    def test_an_unknown_trigger_is_refused_before_any_tier_runs(self):
        model = SemanticModel()
        pipeline = self._make_pipeline(model)

        source = "require x; # [rfc9000:4.1]\n"
        with pytest.raises(ValueError, match="pull"):
            pipeline.analyze(source, "test.ivy", trigger="pull")

        assert model.node_count() == 0

    def test_default_trigger_is_change(self):
        model = SemanticModel()
        pipeline = self._make_pipeline(model)

        source = "require x; # [rfc9000:4.1]\n"
        pipeline.analyze(source, "test.ivy")  # no trigger arg -> default "change"

        nodes = model.get_nodes_in_file("test.ivy")
        assert len(nodes) == 1

    def test_analyze_with_multiple_files(self):
        """Analyzing different files should not interfere with each other."""
        model = SemanticModel()
        pipeline = self._make_pipeline(model)

        pipeline.analyze("require x; # [rfc9000:1]\n", "file_a.ivy", trigger="change")
        pipeline.analyze("require y; # [rfc9000:2]\n", "file_b.ivy", trigger="change")

        nodes_a = model.get_nodes_in_file("file_a.ivy")
        nodes_b = model.get_nodes_in_file("file_b.ivy")
        assert len(nodes_a) == 1
        assert len(nodes_b) == 1
        assert nodes_a[0].tags == ["rfc9000:1"]
        assert nodes_b[0].tags == ["rfc9000:2"]


# ---------------------------------------------------------------------------
# Pipeline state tracking tests
# ---------------------------------------------------------------------------


class TestPipelineState:
    """Tests for get_pipeline_state() tier tracking."""

    def _make_pipeline(self, model=None, compiler=None):
        from ivy_lsp.core.adapters.null_adapter import (
            NullAstEnrichmentAdapter,
            NullCompilerAdapter,
        )

        m = model or SemanticModel()
        return (
            AnalysisPipeline(
                model=m,
                parser_adapter=NullParserAdapter(),
                enrichment_adapter=NullAstEnrichmentAdapter(),
                compiler_adapter=compiler or NullCompilerAdapter(),
            ),
            m,
        )

    def test_initial_state_all_zeros(self):
        pipeline, _ = self._make_pipeline()
        state = pipeline.get_pipeline_state()
        assert state["tier1FileCount"] == 0
        assert state["tier2FileCount"] == 0
        assert state["tier3FileCount"] == 0
        assert state["tier3Running"] is False
        assert state["tier3Succeeded"] == 0
        assert state["tier3Failed"] == 0
        assert state["tier3CurrentFile"] is None
        assert state["tier3LastFile"] is None
        assert state["tier3LastCompletedAt"] is None
        assert state["semanticNodeCount"] == 0
        assert state["semanticEdgeCount"] == 0
        assert state["semanticModelReady"] is False

    def test_tier1_increments_file_count(self):
        pipeline, model = self._make_pipeline()
        pipeline.run_tier1("require x; # [rfc9000:4.1]\n", "a.ivy")
        state = pipeline.get_pipeline_state()
        assert state["tier1FileCount"] == 1
        assert state["semanticModelReady"] is True

    def test_tier2_increments_file_count(self):
        pipeline, _ = self._make_pipeline()
        pipeline.run_tier2("type cid\n", "b.ivy")
        state = pipeline.get_pipeline_state()
        assert state["tier2FileCount"] == 1

    def test_tier3_tracks_file_on_success(self):
        pipeline, _ = self._make_pipeline(compiler=StubCompilerAdapter(success=True))
        pipeline.run_tier3_background("type cid\n", "c.ivy")
        state = pipeline.get_pipeline_state()
        assert state["tier3FileCount"] == 1
        assert state["tier3Running"] is False

    def test_tier3_failure_tracked_with_error(self):
        pipeline, _ = self._make_pipeline(compiler=StubCompilerAdapter(success=False))
        pipeline.run_tier3_background("bad\n", "d.ivy")
        state = pipeline.get_pipeline_state()
        assert state["tier3FileCount"] == 1  # failures are now tracked
        assert state["tier3Succeeded"] == 0
        assert state["tier3Failed"] == 1
        assert state["tier3Running"] is False

    def test_tier3_success_and_failure_counts(self):
        compiler = StubCompilerAdapter(success=True)
        pipeline, _ = self._make_pipeline(compiler=compiler)
        pipeline.run_tier3_background("ok\n", "a.ivy")
        compiler._success = False
        pipeline.run_tier3_background("bad\n", "b.ivy")
        state = pipeline.get_pipeline_state()
        assert state["tier3FileCount"] == 2
        assert state["tier3Succeeded"] == 1
        assert state["tier3Failed"] == 1
        assert state["tier3LastFile"] == "b.ivy"
        assert state["tier3LastCompletedAt"] is not None

    def test_tier3_current_file_tracked(self):
        pipeline, _ = self._make_pipeline(compiler=StubCompilerAdapter(success=True))
        # After synchronous completion, current_file should be None
        pipeline.run_tier3_background("ok\n", "test.ivy")
        state = pipeline.get_pipeline_state()
        assert state["tier3CurrentFile"] is None  # completed synchronously

    def test_get_tier3_file_results(self):
        compiler = StubCompilerAdapter(success=True)
        pipeline, _ = self._make_pipeline(compiler=compiler)
        pipeline.run_tier3_background("ok\n", "a.ivy")
        pipeline.run_tier3_background("ok\n", "b.ivy")
        results = pipeline.get_tier3_file_results()
        assert len(results) == 2
        assert results[0]["file"] == "b.ivy"  # newest first
        assert results[1]["file"] == "a.ivy"
        assert all(r["success"] for r in results)
        assert all(r["duration"] >= 0 for r in results)

    def test_multiple_files_counted_separately(self):
        pipeline, _ = self._make_pipeline()
        pipeline.run_tier1("require x; # [a]\n", "a.ivy")
        pipeline.run_tier1("require y; # [b]\n", "b.ivy")
        state = pipeline.get_pipeline_state()
        assert state["tier1FileCount"] == 2

    def test_same_file_counted_once(self):
        pipeline, _ = self._make_pipeline()
        pipeline.run_tier1("require x; # [a]\n", "a.ivy")
        pipeline.run_tier1("require y; # [b]\n", "a.ivy")
        state = pipeline.get_pipeline_state()
        assert state["tier1FileCount"] == 1

    def test_initial_state_has_tier3_pending_zero(self):
        pipeline, _ = self._make_pipeline()
        state = pipeline.get_pipeline_state()
        assert state["tier3Pending"] == 0

    def test_an_on_save_compile_leaves_tier3_pending_at_zero(self):
        """tier3Pending counts bulk submissions only: an on-save compile is none."""
        from ivy_lsp.core.adapters.protocols import CompileResult

        model = SemanticModel()
        in_flight = []
        outcomes = [True, False]

        class DelayedCompiler:
            def compile_background(self, source, filename, callback):
                in_flight.append(pipeline.get_pipeline_state()["tier3Pending"])
                callback(CompileResult(success=outcomes.pop(0)))

        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=DelayedCompiler(),
        )

        pipeline.run_tier3_background("ok\n", "a.ivy")
        pipeline.run_tier3_background("bad\n", "b.ivy")
        assert in_flight == [0, 0]
        assert pipeline.get_pipeline_state()["tier3Pending"] == 0


# ---------------------------------------------------------------------------
# Tier 2 parse_result reuse tests
# ---------------------------------------------------------------------------


class TestTier2ParseResultReuse:
    """Verify run_tier2() reuses a pre-parsed result when provided."""

    def test_pre_parsed_result_skips_internal_parse(self):
        """When a valid parse_result is provided, the parser should NOT be called."""
        model = SemanticModel()
        ta = TypeAnnotation(
            name="cid",
            qualified_name="quic.cid",
            sort_name="type",
            line=1,
            is_enum=False,
        )

        class TrackingParser:
            """Parser that tracks whether parse() was called."""

            def __init__(self):
                self.parse_called = False

            def parse(self, source, filename):
                self.parse_called = True
                return ParseResult(
                    ast={"stub": True}, errors=[], success=True, filename=filename
                )

        tracking_parser = TrackingParser()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=tracking_parser,
            enrichment_adapter=StubEnrichmentAdapter([ta]),
            compiler_adapter=NullCompilerAdapter(),
        )

        pre_parsed = ParseResult(
            ast={"pre_parsed": True}, errors=[], success=True, filename="test.ivy"
        )
        pipeline.run_tier2("type cid\n", "test.ivy", parse_result=pre_parsed)

        assert not tracking_parser.parse_called
        type_nodes = model.get_nodes_by_type(TypeNode)
        assert len(type_nodes) == 1
        assert type_nodes[0].name == "cid"

    def test_none_parse_result_calls_internal_parse(self):
        """When parse_result is None (default), the parser should be called."""
        model = SemanticModel()

        class TrackingParser:
            def __init__(self):
                self.parse_called = False

            def parse(self, source, filename):
                self.parse_called = True
                return ParseResult(
                    ast={"stub": True}, errors=[], success=True, filename=filename
                )

        tracking_parser = TrackingParser()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=tracking_parser,
            enrichment_adapter=StubEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

        pipeline.run_tier2("type cid\n", "test.ivy")
        assert tracking_parser.parse_called

    def test_a_handed_failed_parse_is_not_parsed_again(self):
        """A failed parse handed in takes the failure branch without a second parse."""
        model = SemanticModel()

        class TrackingParser:
            def __init__(self):
                self.parse_called = False

            def parse(self, source, filename):
                self.parse_called = True
                return ParseResult(
                    ast={"stub": True}, errors=[], success=True, filename=filename
                )

        tracking_parser = TrackingParser()
        ta = TypeAnnotation(
            name="cid",
            qualified_name="quic.cid",
            sort_name="type",
            line=1,
            is_enum=False,
        )
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=tracking_parser,
            enrichment_adapter=StubEnrichmentAdapter([ta]),
            compiler_adapter=NullCompilerAdapter(),
        )

        bad_result = ParseResult(
            ast=None, errors=[], success=False, filename="test.ivy"
        )
        source = "type cid\nrequire x; # [rfc9000:4.1]\n"
        returned = pipeline.run_tier2(source, "test.ivy", parse_result=bad_result)

        assert not tracking_parser.parse_called
        assert returned is bad_result
        # The enrichment adapter never reads a failed parse: only the lexer
        # tier's ``cid`` is there, not its ``quic.cid``.
        assert [n.qualified_name for n in model.get_nodes_by_type(TypeNode)] == ["cid"]
        nodes = model.get_nodes_in_file("test.ivy")
        assert sorted(type(n).__name__ for n in nodes) == ["RfcAnnotation", "TypeNode"]

    @staticmethod
    def _tier2_records(caplog) -> list[dict]:
        """Return the data of each ``analysis_tier2 completed`` record."""
        import json

        found = []
        for record in caplog.records:
            text = record.getMessage()
            head, _, data = text.partition(" | ")
            if head == "[PER:tier2] analysis_tier2 completed":
                found.append(json.loads(data))
        return found

    def test_tier2_record_says_the_parse_was_handed(self, caplog):
        import logging

        pipeline = AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=StubParserAdapter(success=True),
            enrichment_adapter=StubEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )
        handed = ParseResult(ast=None, errors=[], success=False, filename="t.ivy")

        with caplog.at_level(logging.INFO):
            pipeline.run_tier2("type cid\n", "t.ivy", parse_result=handed)

        (data,) = self._tier2_records(caplog)
        assert data["filepath"] == "t.ivy"
        assert data["parse"] == "handed"

    def test_tier2_record_says_the_parse_was_its_own(self, caplog):
        import logging

        pipeline = AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=StubParserAdapter(success=True),
            enrichment_adapter=StubEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

        with caplog.at_level(logging.INFO):
            pipeline.run_tier2("type cid\n", "t.ivy")

        (data,) = self._tier2_records(caplog)
        assert data["parse"] == "own"

    def test_analyze_hands_a_given_parse_to_tier2(self):
        """A parse given to analyze() reaches Tier 2, which then does not parse."""

        class TrackingParser:
            def __init__(self):
                self.parse_called = False

            def parse(self, source, filename):
                self.parse_called = True
                return ParseResult(
                    ast={"stub": True}, errors=[], success=True, filename=filename
                )

        tracking_parser = TrackingParser()
        pipeline = AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=tracking_parser,
            enrichment_adapter=StubEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )
        given = ParseResult(
            ast={"given": True}, errors=[], success=True, filename="test.ivy"
        )

        returned = pipeline.analyze(
            "type cid\n", "test.ivy", "change", parse_result=given
        )

        assert not tracking_parser.parse_called
        assert returned is given

    def test_pre_parsed_result_returned_by_run_tier2(self):
        """run_tier2() should return the pre-parsed result when provided."""
        model = SemanticModel()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=StubParserAdapter(success=True),
            enrichment_adapter=StubEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

        pre_parsed = ParseResult(
            ast={"pre_parsed": True}, errors=[], success=True, filename="test.ivy"
        )
        returned = pipeline.run_tier2("type cid\n", "test.ivy", parse_result=pre_parsed)
        assert returned is pre_parsed


# ---------------------------------------------------------------------------
# T3 test-file redirection tests
# ---------------------------------------------------------------------------


class _RecordingCompiler:
    """A compiler that records each (source, filename) it is asked to compile."""

    def __init__(self):
        self.calls = []

    def compile(self, source, filename):
        from ivy_lsp.core.adapters.protocols import CompileResult

        self.calls.append((source, filename))
        return CompileResult(success=True, errors=[])


def _t3_pipeline(compiler, resolver=None):
    kwargs = {} if resolver is None else {"test_file_resolver": resolver}
    return AnalysisPipeline(
        model=SemanticModel(),
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=compiler,
        **kwargs,
    )


class TestT3TestFileRedirection:
    """Verify T3 compiles what the resolver names, and only that."""

    def test_save_trigger_redirects_t3_to_test_file(self, tmp_path):
        """When resolver returns a test file, T3 should compile that instead."""
        # Create a fake test file on disk so the pipeline can read it
        test_file = tmp_path / "test_quic.ivy"
        test_file.write_text("include quic_time\ninclude quic_stack\n")
        compiler = _RecordingCompiler()

        def resolver(filepath, source):
            if filepath == "module.ivy":
                return str(test_file)
            return None

        _t3_pipeline(compiler, resolver).analyze(
            "action foo = {}", "module.ivy", trigger="save"
        )

        assert compiler.calls == [
            ("include quic_time\ninclude quic_stack\n", str(test_file))
        ]

    def test_the_resolver_is_handed_the_saved_text(self):
        seen = []
        _t3_pipeline(
            _RecordingCompiler(), lambda fp, src: seen.append((fp, src))
        ).analyze("type cid\n", "module.ivy", trigger="save")

        assert seen == [("module.ivy", "type cid\n")]

    def test_a_target_that_is_the_file_itself_compiles_the_saved_text(self):
        """No file is read: the path does not exist, the saved text is compiled."""
        compiler = _RecordingCompiler()
        saved = "/nowhere/quic_tests/e_test.ivy"

        _t3_pipeline(compiler, lambda fp, src: fp).analyze(
            "export action bar = {}", saved, trigger="save"
        )

        assert compiler.calls == [("export action bar = {}", saved)]

    def test_save_trigger_skips_t3_when_resolver_returns_none(self, caplog):
        """The resolver alone decides: export lines in the text do not compile."""
        compiler = _RecordingCompiler()

        with caplog.at_level(logging.DEBUG, logger=ap.__name__):
            _t3_pipeline(compiler, lambda fp, src: None).analyze(
                "export action bar = {}", "verify.ivy", trigger="save"
            )

        assert compiler.calls == []
        assert any(
            "no enclosing test entry point" in r.getMessage()
            and "verify.ivy" in r.getMessage()
            for r in caplog.records
            if r.levelno == logging.DEBUG
        )

    def test_save_trigger_no_redirect_without_resolver(self):
        """Without a resolver, T3 compiles a file with an export line."""
        compiler = _RecordingCompiler()

        _t3_pipeline(compiler).analyze(
            "export action baz = {}", "module.ivy", trigger="save"
        )

        assert compiler.calls == [("export action baz = {}", "module.ivy")]

    def test_without_resolver_a_file_without_export_lines_is_skipped(self):
        compiler = _RecordingCompiler()

        _t3_pipeline(compiler).analyze("type cid\n", "module.ivy", trigger="save")

        assert compiler.calls == []

    def test_change_trigger_does_not_invoke_resolver(self):
        """Change trigger (T1+T2 only) should not touch the resolver."""
        resolver_calls = []

        def resolver(filepath, source):
            resolver_calls.append(filepath)
            return "/some/test.ivy"

        _t3_pipeline(NullCompilerAdapter(), resolver).analyze(
            "action x = {}", "module.ivy", trigger="change"
        )

        assert len(resolver_calls) == 0

    def test_t3_skips_with_a_warning_on_an_unreadable_target(self, caplog):
        """An unreadable test entry point compiles nothing, not the module."""
        compiler = _RecordingCompiler()

        with caplog.at_level(logging.WARNING, logger=ap.__name__):
            _t3_pipeline(compiler, lambda fp, src: "/nonexistent/test.ivy").analyze(
                "export action x = {}", "module.ivy", trigger="save"
            )

        assert compiler.calls == []
        assert [
            r.levelno
            for r in caplog.records
            if "/nonexistent/test.ivy" in r.getMessage()
        ] == [logging.WARNING]

    def test_t3_skips_with_a_warning_on_an_undecodable_target(self, tmp_path, caplog):
        """A test entry point whose bytes are not text compiles nothing either."""
        target = tmp_path / "test.ivy"
        target.write_bytes(b"#lang ivy1.7\n\xff\xfe\n")
        compiler = _RecordingCompiler()

        with caplog.at_level(logging.WARNING, logger=ap.__name__):
            _t3_pipeline(compiler, lambda fp, src: str(target)).analyze(
                "export action x = {}", "module.ivy", trigger="save"
            )

        assert compiler.calls == []
        levels = [r.levelno for r in caplog.records if str(target) in r.getMessage()]
        assert levels == [logging.WARNING]


_SELF_OR_NOTHING = [c for c in save_targets.CASES if c.tester in (None, c.filepath)]


class TestT3FollowsTheTesterTarget:
    """Through the language server's resolver: only a test entry point compiles."""

    @staticmethod
    def _resolver(index):
        server = SimpleNamespace(indexer=index)
        return lambda fp, src: resolve_tester_target(server, fp, src)

    @pytest.mark.parametrize(
        "case", _SELF_OR_NOTHING, ids=[c.name for c in _SELF_OR_NOTHING]
    )
    def test_the_file_itself_or_nothing(self, case):
        compiler = _RecordingCompiler()

        _t3_pipeline(compiler, self._resolver(save_targets.save_index())).analyze(
            case.text, case.filepath, trigger="save"
        )

        expected = [] if case.tester is None else [(case.text, case.filepath)]
        assert compiler.calls == expected

    def test_a_module_under_an_entry_point_compiles_the_entry_points_text(
        self, tmp_path
    ):
        entry = tmp_path / "quic_tests" / "e_test.ivy"
        entry.parent.mkdir()
        entry.write_text("include frame\nexport action send\n")
        module = str(tmp_path / "frame.ivy")
        graph = ScopedRequirementModel()
        graph.register_test_scope(
            save_targets.scope(str(entry), {module}, "entry_point")
        )
        index = save_targets.SaveIndex(
            graph,
            rows=frozenset({str(entry), module}),
            placed=frozenset({str(entry)}),
        )
        compiler = _RecordingCompiler()

        _t3_pipeline(compiler, self._resolver(index)).analyze(
            save_targets.PLAIN_TEXT, module, trigger="save"
        )

        assert compiler.calls == [("include frame\nexport action send\n", str(entry))]


# ---------------------------------------------------------------------------
# C2: Bulk compilation graph enrichment thread safety
# ---------------------------------------------------------------------------


class TestBulkCompilationThreadSafety:
    """C2: Verify concurrent graph enrichment doesn't corrupt data."""

    def test_concurrent_add_action(self):
        """Multiple threads adding actions concurrently should not lose data."""
        from ivy_lsp.core.analysis.requirement_graph import ActionNode, RequirementGraph

        graph = RequirementGraph()
        errors = []

        def add_actions(prefix, count):
            try:
                for i in range(count):
                    node = ActionNode(
                        id=f"{prefix}_{i}",
                        name=f"action_{prefix}_{i}",
                        qualified_name=f"mod.action_{prefix}_{i}",
                        file=f"/test/{prefix}.ivy",
                        line=i,
                        protocol="",
                    )
                    graph.add_action(node)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=add_actions, args=(f"t{i}", 50)) for i in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Concurrent enrichment errors: {errors}"
        assert len(graph.actions) == 200  # 4 threads * 50 actions

    def test_concurrent_semantic_model_update(self):
        """Multiple threads updating SemanticModel concurrently should not lose data."""
        model = SemanticModel()
        errors = []

        def add_nodes(prefix, count):
            try:
                for i in range(count):
                    node = RfcAnnotation(
                        id=f"{prefix}:{i}",
                        file=f"/test/{prefix}.ivy",
                        line=i,
                        tags=[f"tag_{prefix}_{i}"],
                    )
                    model.add_node(node)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=add_nodes, args=(f"t{i}", 50)) for i in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Concurrent model update errors: {errors}"
        assert model.node_count() == 200  # 4 threads * 50 nodes


# ---------------------------------------------------------------------------
# Tier 3: a submission that raises on the calling thread is logged, and the
# save keeps its Tier 2 result
# ---------------------------------------------------------------------------


class TestTier3SyncFallbackError:
    """A result handler that raises on the sync fallback leaves no flag set."""

    def test_sync_fallback_error_clears_the_running_flag(self, caplog):
        """When _on_result raises on the sync fallback, nothing propagates.

        The error is logged once at WARNING, with its traceback, and the
        running flag is cleared.
        """
        model = SemanticModel()

        class SyncOnlyCompiler:
            """Compiler without compile_background; triggers sync fallback."""

            def compile(self, source, filepath):
                from ivy_lsp.core.adapters.protocols import CompileResult

                return CompileResult(success=True, errors=[])

        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=SyncOnlyCompiler(),
        )

        # _record_tier3_result is the injection point: it is the one call in
        # _on_result's try block that always runs on the success path,
        # independent of compiler_manager state -- unlike model.update_file(),
        # which a compile's callback never calls: a compile writes nothing into
        # the semantic model (see run_tier3_background's "Do NOT call
        # model.update_file" comment).
        def raising_record(*args, **kwargs):
            raise RuntimeError("Simulated record_tier3_result failure")

        pipeline._record_tier3_result = raising_record

        with caplog.at_level(logging.WARNING, logger=ap.logger.name):
            pipeline.run_tier3_background("source", "/test.ivy")

        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1
        assert "/test.ivy" in warnings[0].getMessage()
        assert warnings[0].exc_info is not None
        # After _on_result's finally, running should be False
        with pipeline._state_lock:
            assert pipeline._tier3.running is False
            assert pipeline._tier3.current_file is None


class TestAFailedSubmissionKeepsTheSavesTier2Result:
    """A save whose Tier 3 submission raises still returns its Tier 2 result.

    The submission runs on the calling thread -- on a save, the save's
    analysis thread -- so an error there would otherwise reach ``analyze``'s
    caller and cost the save its Tier 2 parse.
    """

    FILE = "/w/quic_server_test_stream.ivy"
    # A test (it exports), so a save compiles it.
    SOURCE = "#lang ivy1.7\nexport action a\n"

    def test_a_raising_compile_background_leaves_the_save_its_tier2_result(
        self, caplog
    ):
        class SubmissionFails:
            """A compiler whose submission raises before any result."""

            def compile(self, source, filepath):
                raise AssertionError("a save submits through compile_background")

            def compile_background(self, source, filepath, callback=None):
                raise RuntimeError("Simulated submission failure")

        pipeline = AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=SubmissionFails(),
        )
        handed = ParseResult(ast=None, errors=[], success=False, filename=self.FILE)

        with caplog.at_level(logging.WARNING, logger=ap.logger.name):
            got = pipeline.analyze(self.SOURCE, self.FILE, "save", parse_result=handed)

        assert got is handed
        state = pipeline.get_pipeline_state()
        assert state["tier3Running"] is False
        assert state["tier3CurrentFile"] is None
        records = without_session_notice(caplog.records)
        warnings = [r for r in records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1
        assert self.FILE in warnings[0].getMessage()
        assert warnings[0].exc_info is not None


# ---------------------------------------------------------------------------
# Unified compilation tests (RequirementGraph enrichment + bulk T3)
# ---------------------------------------------------------------------------


class _FakeCompiledModuleIR:
    """Minimal stand-in for CompiledModuleIR used in enrichment tests."""

    def __init__(self, source_file="test.ivy", success=True, actions=None):
        self.source_file = source_file
        self.success = success
        self.actions = actions or {}
        self.sorts = {}
        self.symbols = {}
        self.labeled_axioms = []
        self.labeled_conjectures = []
        self.requirements = []
        self.errors = []
        self.mixins = {}
        self.isolates = {}
        self.compile_duration = 0.1


class _FakeCompilerManager:
    """CompilerManager stub that invokes callbacks synchronously."""

    def __init__(self, ir=None):
        self._ir = ir or _FakeCompiledModuleIR()
        self._cache = {}

    def compile_async(self, source, filepath, callback):
        # Use pre-populated cache entry if available, else create a fake IR
        if filepath in self._cache:
            ir = self._cache[filepath]
        else:
            ir = _FakeCompiledModuleIR(source_file=filepath, success=self._ir.success)
            self._cache[filepath] = ir
        callback(ir)

    def get_cached(self, filepath):
        return self._cache.get(filepath)

    def cached_count(self, filepaths, cancelled=None):
        return sum(1 for f in filepaths if self.get_cached(f) is not None)

    def get_stats(self):
        return {
            "cachedFiles": len(self._cache),
            "activeProcesses": 0,
            "maxConcurrent": 1,
        }


class _FakeRequirementGraph(RequirementGraph):
    """Minimal requirement graph to verify enrichment calls."""

    def __init__(self):
        super().__init__()
        self.enrich_calls = []

    def add_action(self, action):
        self.actions[action.id] = action
        self.enrich_calls.append(action.id)

    def record_compile_found(self, test_file, order, actions):
        for action in actions.values():
            self.add_action(action)
        return True


class TestRequirementGraphEnrichmentInT3:
    """Verify that T3 _on_result enriches RequirementGraph when provided."""

    @staticmethod
    def _send_ir():
        from ivy_lsp.core.compilation.ir import ActionIR, CompiledModuleIR

        return CompiledModuleIR(
            source_file="test.ivy",
            success=True,
            actions={
                "quic.send": ActionIR(
                    name="quic.send",
                    formal_params=("src",),
                    formal_returns=(),
                ),
            },
        )

    def test_t3_enriches_requirement_graph_on_success(self):
        """T3 enriches the requirement graph from the IR its compile delivered."""
        model = SemanticModel()
        fake_mgr = _FakeCompilerManager()
        fake_graph = _FakeRequirementGraph()

        compiler = StubCompilerAdapter(success=True, ir=self._send_ir())
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=compiler,
            compiler_manager=fake_mgr,
            graph_provider=lambda: fake_graph,
        )

        pipeline.run_tier3_background("type cid\n", "test.ivy")

        assert "/quic.send" in fake_graph.actions

    def test_t3_does_not_enrich_from_a_cache_entry_it_did_not_deliver(self):
        """A record held for the path is not this compile's: it is not used."""
        model = SemanticModel()
        fake_mgr = _FakeCompilerManager()
        fake_graph = _FakeRequirementGraph()
        fake_mgr._cache["test.ivy"] = self._send_ir()

        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=StubCompilerAdapter(success=True),
            compiler_manager=fake_mgr,
            graph_provider=lambda: fake_graph,
        )

        pipeline.run_tier3_background("type cid\n", "test.ivy")

        assert fake_graph.actions == {}
        assert pipeline.get_pipeline_state()["tier3FileCount"] == 1

    def test_t3_does_not_enrich_graph_when_not_provided(self):
        """When no graph is provided, T3 should not attempt graph enrichment."""
        model = SemanticModel()
        fake_mgr = _FakeCompilerManager()

        compiler = StubCompilerAdapter(success=True)
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=compiler,
            compiler_manager=fake_mgr,
            graph_provider=None,
        )

        # Should not raise even though no graph is provided
        pipeline.run_tier3_background("type cid\n", "test.ivy")
        state = pipeline.get_pipeline_state()
        assert state["tier3FileCount"] == 1


def _file_rows_and_edges(model, filepath):
    """Return a file's rows, and every edge that touches one, in a stable order."""
    nodes = model.get_nodes_in_file(filepath)
    rows = sorted(
        (type(node).__name__, node.id, tuple(getattr(node, "tags", ()) or ()))
        for node in nodes
    )
    edges = set()
    for node in nodes:
        for edge_type, target in model.get_outgoing(node.id):
            edges.add((node.id, edge_type.name, target))
        for edge_type, source in model.get_incoming(node.id):
            edges.add((source, edge_type.name, node.id))
    return rows, sorted(edges)


def _compiled_record(filepath):
    """Build a successful compile record that names sorts, symbols and actions."""
    from ivy_lsp.core.compilation.ir import (
        ActionIR,
        CompiledModuleIR,
        MixinIR,
        SortIR,
        SymbolIR,
    )

    return CompiledModuleIR(
        sorts={"cid": SortIR(name="cid")},
        symbols={
            "seen": SymbolIR(
                name="seen",
                domain_sorts=("cid",),
                range_sort="Boolean",
                is_relation=True,
            )
        },
        actions={
            "send": ActionIR(name="send", formal_params=("src:cid",)),
            "send[before1]": ActionIR(name="send[before1]"),
        },
        mixins={
            "send": (MixinIR(mixer="send[before1]", mixee="send", kind="before"),),
        },
        hierarchy={"send": frozenset(["send[before1]"])},
        success=True,
        source_file=filepath,
    )


_TAGGED_SOURCE = "action send(src:cid)\nrequire seen(src); # [rfc9000:4.1]\n"


def _analysed_pipeline(filepath, requirement_graph=None):
    """Return a pipeline whose two analysis tiers have written *filepath*'s rows.

    Tier 1 writes the annotation row and Tier 2 an action row. No tier writes
    an edge (a model build wires the calls), so the action's call to itself is
    added by hand: the file holds rows of both kinds and one edge before any
    compile runs. A compile of the file delivers a successful record: the
    on-save compile through the adapter, the bulk compile from the manager.
    """
    model = SemanticModel()
    manager = _FakeCompilerManager()
    record = _compiled_record(filepath)
    manager._cache[filepath] = record
    send = TypeAnnotation(
        name="send",
        qualified_name="send",
        sort_name="action",
        arity=1,
        params=["src:cid"],
        return_sort=None,
        line=0,
        is_enum=False,
    )
    pipeline = AnalysisPipeline(
        model=model,
        parser_adapter=StubParserAdapter(success=True),
        enrichment_adapter=StubEnrichmentAdapter([send]),
        compiler_adapter=StubCompilerAdapter(success=True, ir=record),
        compiler_manager=manager,
        graph_provider=lambda: requirement_graph,
    )
    pipeline.analyze(_TAGGED_SOURCE, filepath, trigger="change")
    send_id = f"{filepath}:0:send:symbol"
    model.add_edge(send_id, SemanticEdgeType.CALLS, send_id)
    return pipeline, model


class TestCompileWritesNothingIntoTheSemanticModel:
    """A successful compile leaves a file's rows, their labels and its edges alone.

    A compile's rows would describe the whole compiled module, not the file
    they are filed under, so they could not follow that file's content; and an
    update at the compile's rank removes every row of the file at or below it.
    The model's version counts its updates, so an unchanged version means no
    row was written, relabelled or removed.
    """

    def test_single_compile_leaves_rows_labels_and_edges(self):
        graph = _FakeRequirementGraph()
        pipeline, model = _analysed_pipeline("test.ivy", requirement_graph=graph)
        before = _file_rows_and_edges(model, "test.ivy")
        version = model.version
        assert before[0] and before[1], "the tiers must have written rows and an edge"

        pipeline.run_tier3_background(_TAGGED_SOURCE, "test.ivy")

        assert pipeline.get_pipeline_state()["tier3FileCount"] == 1
        assert _file_rows_and_edges(model, "test.ivy") == before
        assert model.version == version
        assert "/send" in graph.actions

    def test_bulk_compile_leaves_rows_labels_and_edges(self, tmp_path):
        test_file = tmp_path / "test.ivy"
        test_file.write_text(_TAGGED_SOURCE)
        filepath = str(test_file)
        graph = _FakeRequirementGraph()
        pipeline, model = _analysed_pipeline(filepath, requirement_graph=graph)
        before = _file_rows_and_edges(model, filepath)
        version = model.version
        assert before[0] and before[1], "the tiers must have written rows and an edge"

        pipeline.run_bulk_tier3([filepath])

        assert pipeline.get_pipeline_state()["bulkCompileCompleted"] == 1
        assert _file_rows_and_edges(model, filepath) == before
        assert model.version == version
        assert "/send" in graph.actions


_FIRST_TEXT = (
    "require a > 0; # [rfc9000:4.1]\n"
    "require b > 0; # [rfc9000:4.2]\n"
    "require c > 0;\n"
)
# The same three lines: the first loses its tag, the second gets another tag,
# and the third is tagged for the first time.
_SECOND_TEXT = (
    "require a > 0;\n"
    "require b > 0; # [rfc9000:5.1]\n"
    "require c > 0; # [rfc9000:6.1]\n"
)
# The line the second text tagged for the first time gets another tag.
_THIRD_TEXT = (
    "require a > 0;\n"
    "require b > 0; # [rfc9000:5.1]\n"
    "require c > 0; # [rfc9000:7.1]\n"
)


def _annotation_rows(model, filepath):
    """Return the (line, tags) pairs of a file's annotation rows."""
    return sorted(
        (node.line, tuple(node.tags))
        for node in model.get_nodes_in_file(filepath)
        if isinstance(node, RfcAnnotation)
    )


def _source_annotations(source, filepath):
    """Return the (line, tags) pairs the annotation parser reads from *source*."""
    from ivy_lsp.core.semantic.rfc_annotations import parse_file_rfc_annotations

    return sorted(
        (annotation.line, tuple(annotation.tags))
        for annotation in parse_file_rfc_annotations(source, filepath)
    )


class TestAnnotationRowsFollowTheSourceAfterACompile:
    """A test file's annotation rows are written by the analysis tiers alone.

    Both tiers run after each edit, as on a save: Tier 2 hands a file's
    annotation rows over again at its own rank, so Tier 1 alone cannot remove
    a row Tier 2 last handed over.
    """

    def _pipeline(self):
        model = SemanticModel()
        manager = _FakeCompilerManager()
        manager._cache["test.ivy"] = _compiled_record("test.ivy")
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=StubParserAdapter(success=True),
            enrichment_adapter=StubEnrichmentAdapter(),
            compiler_adapter=StubCompilerAdapter(success=True),
            compiler_manager=manager,
        )
        return pipeline, model

    def test_an_edit_after_one_compile_is_followed(self):
        pipeline, model = self._pipeline()
        pipeline.analyze(_FIRST_TEXT, "test.ivy", trigger="change")
        assert _annotation_rows(model, "test.ivy") == [
            (0, ("rfc9000:4.1",)),
            (1, ("rfc9000:4.2",)),
        ]
        pipeline.run_tier3_background(_FIRST_TEXT, "test.ivy")

        pipeline.analyze(_SECOND_TEXT, "test.ivy", trigger="change")

        assert _source_annotations(_SECOND_TEXT, "test.ivy") == [
            (1, ("rfc9000:5.1",)),
            (2, ("rfc9000:6.1",)),
        ]
        assert _annotation_rows(model, "test.ivy") == _source_annotations(
            _SECOND_TEXT, "test.ivy"
        )

    def test_an_edit_after_a_second_compile_is_followed(self):
        pipeline, model = self._pipeline()
        pipeline.analyze(_FIRST_TEXT, "test.ivy", trigger="change")
        pipeline.run_tier3_background(_FIRST_TEXT, "test.ivy")
        pipeline.analyze(_SECOND_TEXT, "test.ivy", trigger="change")
        pipeline.run_tier3_background(_SECOND_TEXT, "test.ivy")

        pipeline.analyze(_THIRD_TEXT, "test.ivy", trigger="change")

        assert _annotation_rows(model, "test.ivy") == _source_annotations(
            _THIRD_TEXT, "test.ivy"
        )


class TestBulkTier3:
    """Verify run_bulk_tier3 state tracking and enrichment."""

    def test_bulk_tier3_updates_state(self, tmp_path):
        """run_bulk_tier3 should update _bulk_compile_* state fields."""
        model = SemanticModel()
        fake_mgr = _FakeCompilerManager()

        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
            compiler_manager=fake_mgr,
        )

        # Create test files
        f1 = tmp_path / "test1.ivy"
        f2 = tmp_path / "test2.ivy"
        f1.write_text("type cid\n")
        f2.write_text("type pkt_num\n")

        pipeline.run_bulk_tier3([str(f1), str(f2)])

        state = pipeline.get_pipeline_state()
        assert state["bulkCompileTotal"] == 2
        assert state["bulkCompileCompleted"] == 2
        assert state["bulkCompileRunning"] is False

    def test_bulk_tier3_skips_when_no_compiler_manager(self):
        """Without a CompilerManager, run_bulk_tier3 should be a no-op."""
        model = SemanticModel()

        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
            compiler_manager=None,
        )

        pipeline.run_bulk_tier3(["nonexistent.ivy"])

        state = pipeline.get_pipeline_state()
        assert state["bulkCompileRunning"] is False
        assert state["bulkCompileTotal"] == 0

    def test_bulk_tier3_skips_when_already_running(self, tmp_path):
        """If already running, run_bulk_tier3 should return immediately."""
        model = SemanticModel()
        fake_mgr = _FakeCompilerManager()

        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
            compiler_manager=fake_mgr,
        )

        # Manually set running flag
        with pipeline._state_lock:
            pipeline._bulk_compile.running = True

        f1 = tmp_path / "test.ivy"
        f1.write_text("type cid\n")

        pipeline.run_bulk_tier3([str(f1)])

        # Should still show the pre-set state (not overwritten)
        state = pipeline.get_pipeline_state()
        assert state["bulkCompileRunning"] is True
        assert state["bulkCompileTotal"] == 0  # was not overwritten

        # Cleanup
        with pipeline._state_lock:
            pipeline._bulk_compile.running = False

    def test_bulk_tier3_calls_notification_callback(self, tmp_path):
        """Notification callback should be invoked at least once."""
        model = SemanticModel()
        fake_mgr = _FakeCompilerManager()
        notifications = []

        def _on_notify(
            completed,
            total,
            filepath,
            success,
            *,
            succeeded,
            failed,
            final_counts,
            estimate=None,
            cache_hits=None,
        ):
            notifications.append((completed, total, filepath, success, final_counts))

        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
            compiler_manager=fake_mgr,
            notification_callback=_on_notify,
        )

        f1 = tmp_path / "test.ivy"
        f1.write_text("type cid\n")

        pipeline.run_bulk_tier3([str(f1)])

        # At least the final notification should have fired
        assert len(notifications) >= 1
        last = notifications[-1]
        assert last[0] == 1  # completed
        assert last[1] == 1  # total
        assert last[4] == {"attempted": 1, "succeeded": 1, "failed": 0}


class TestGetPipelineStateCompilation:
    """Verify get_pipeline_state includes compilation fields."""

    def test_pipeline_state_includes_bulk_compile_fields(self):
        model = SemanticModel()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

        state = pipeline.get_pipeline_state()
        assert "bulkCompileRunning" in state
        assert "bulkCompileTotal" in state
        assert "bulkCompileCompleted" in state
        assert state["bulkCompileRunning"] is False
        assert state["bulkCompileTotal"] == 0
        assert state["bulkCompileCompleted"] == 0

    def test_pipeline_state_includes_compiler_manager_stats(self):
        model = SemanticModel()
        fake_mgr = _FakeCompilerManager()

        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
            compiler_manager=fake_mgr,
        )

        state = pipeline.get_pipeline_state()
        assert "cachedFiles" in state
        assert "activeProcesses" in state
        assert "maxConcurrent" in state
        assert state["maxConcurrent"] == 1


# ---------------------------------------------------------------------------
# Tier 1 -> Tier 2 annotation reuse tests
# ---------------------------------------------------------------------------


class TestTier1ReturnAnnotations:
    """run_tier1 should return parsed annotations for reuse by tier2."""

    def test_tier1_returns_annotations_list(self):
        model = SemanticModel()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )
        source = "require x > 0; # [rfc9000:4.1]\naction foo"
        result = pipeline.run_tier1(source, "test.ivy")
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0].tags == ["rfc9000:4.1"]


class TestTier2ReusesAnnotations:
    """run_tier2 should accept rfc_annotations kwarg and skip re-parsing."""

    def test_tier2_skips_reparse_when_annotations_provided(self):
        model = SemanticModel()
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )
        source = "require x > 0; # [rfc9000:4.1]"
        pre_annotations = [
            RfcAnnotation(
                id="test.ivy:0:0",
                file="test.ivy",
                line=0,
                tags=["rfc9000:4.1"],
            )
        ]

        with mock.patch(
            "ivy_lsp.core.semantic.analysis_pipeline.parse_file_rfc_annotations"
        ) as mock_parse:
            pipeline.run_tier2(source, "test.ivy", rfc_annotations=pre_annotations)
            mock_parse.assert_not_called()

        nodes = model.get_nodes_in_file("test.ivy")
        rfc_nodes = [n for n in nodes if isinstance(n, RfcAnnotation)]
        assert len(rfc_nodes) == 1
        assert rfc_nodes[0].tags == ["rfc9000:4.1"]


# ---------------------------------------------------------------------------
# Bulk T3 submitted_count race condition tests
# ---------------------------------------------------------------------------


class TestBulkTier3SubmittedCount:
    """Verify submitted_count tracks correctly for is_final."""

    def test_skipped_file_does_not_cause_premature_final(self, tmp_path):
        """When a file is unreadable, bulk compile must still finish remaining files."""
        model = SemanticModel()
        mock_compiler = mock.MagicMock()
        mock_compiler.cached_count.return_value = 0

        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
            compiler_manager=mock_compiler,
        )

        good_file = tmp_path / "good.ivy"
        good_file.write_text("# good file")
        bad_file = tmp_path / "bad.ivy"
        # Don't create bad_file -- OSError when opened

        callbacks = []

        def fake_compile_async(source, filepath, callback):
            callbacks.append(callback)

        mock_compiler.compile_async.side_effect = fake_compile_async

        pipeline.run_bulk_tier3(
            [str(bad_file), str(good_file)],
            progress_callback=None,
        )

        assert len(callbacks) == 1, "Only the readable file should be submitted"
        assert pipeline._bulk_compile.running is True, "Should still be running"

        mock_ir = mock.MagicMock()
        mock_ir.success = True
        mock_ir.marker = None
        mock_ir.closure_changed = False
        callbacks[0](mock_ir)

        assert (
            pipeline._bulk_compile.running is False
        ), "Should be done after all submitted files complete"

    def test_submitted_count_incremented_before_async_call(self):
        """submitted_count >= completed_count when the callback fires synchronously."""
        model = SemanticModel()
        mock_compiler = mock.MagicMock()
        mock_compiler.cached_count.return_value = 0

        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
            compiler_manager=mock_compiler,
        )

        def fire_immediately(source, filepath, callback):
            mock_ir = mock.MagicMock()
            mock_ir.success = True
            mock_ir.marker = None
            mock_ir.closure_changed = False
            callback(mock_ir)

        mock_compiler.compile_async.side_effect = fire_immediately

        import os
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".ivy", delete=False) as f:
            f.write("# test file")
            test_file = f.name

        try:
            pipeline.run_bulk_tier3(
                [test_file],
                progress_callback=None,
            )
            assert pipeline._bulk_compile.running is False
            assert pipeline._bulk_compile.completed == 1
        finally:
            os.unlink(test_file)


# ---------------------------------------------------------------------------
# An on-save result is stale only when its include closure changed
# ---------------------------------------------------------------------------


class TestOnSaveResultStaleOnlyWhenItsClosureChanged:
    """Re-analysing a file never discards its on-save compile's result.

    The file's row keeps its newest submission's result, whatever order the
    results arrive in. Each compile is held: the pipeline hands the compiler a
    callback, and the test delivers the result through it.
    """

    FILE = "/w/quic_server_test_stream.ivy"
    # A test (it exports), so a save compiles it.
    SOURCE = "#lang ivy1.7\nexport action a\n"
    TYPED = "#lang ivy1.7\nexport action a\nexport action b\n"
    LOGGER = "ivy_lsp.core.semantic.analysis_pipeline"

    @staticmethod
    def _pipeline():
        """Return a pipeline whose compiles wait, its graph, and the callbacks."""
        callbacks = []
        compiler = mock.MagicMock()
        compiler.compile_background.side_effect = (
            lambda source, filepath, callback: callbacks.append(callback)
        )
        graph = _FakeRequirementGraph()
        pipeline = AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=compiler,
            graph_provider=lambda: graph,
        )
        return pipeline, graph, callbacks

    @classmethod
    def _result(cls, *, marker=None, changed=False, submission_order=None):
        """Return a compile result as the adapter makes it from its record.

        A success carries one action, ``a``; a marked result is withdrawn.
        """
        from ivy_lsp.core.adapters.protocols import CompileError, CompileResult
        from ivy_lsp.core.compilation.ir import ActionIR, CompiledModuleIR

        extra = {"submission_order": submission_order}
        if changed:
            extra["closure_changed"] = True
        if marker is None:
            ir = CompiledModuleIR(
                success=True,
                source_file=cls.FILE,
                actions={"a": ActionIR(name="a")},
                **extra,
            )
            return CompileResult(success=True, ir=ir, **extra)
        message = f"Compilation {marker} by a newer submission"
        ir = CompiledModuleIR(
            source_file=cls.FILE, errors=(message,), marker=marker, **extra
        )
        return CompileResult(
            success=False,
            errors=[CompileError(message=message, file=cls.FILE)],
            marker=marker,
            ir=ir,
            **extra,
        )

    @staticmethod
    def _closure_lines(caplog, filepath):
        return [
            r
            for r in caplog.records
            if r.levelno == logging.DEBUG
            and filepath in r.getMessage()
            and "changed while it compiled" in r.getMessage()
        ]

    @pytest.mark.parametrize("typed", [False, True], ids=["unchanged", "unsaved"])
    def test_a_change_with_no_save_keeps_the_result(self, typed):
        pipeline, graph, callbacks = self._pipeline()
        pipeline.analyze(self.SOURCE, self.FILE, "save")
        (deliver,) = callbacks
        pipeline.analyze(self.TYPED if typed else self.SOURCE, self.FILE, "change")
        deliver(self._result())

        (row,) = pipeline.get_tier3_file_results()
        assert (row["file"], row["success"], row["marker"]) == (self.FILE, True, None)
        assert set(graph.actions) == {"/a"}

    def test_a_close_re_reading_the_disk_keeps_the_result(self):
        pipeline, graph, callbacks = self._pipeline()
        pipeline.analyze(self.SOURCE, self.FILE, "save")
        (deliver,) = callbacks
        pipeline.analyze(self.TYPED, self.FILE, "change")
        # Closed unsaved: the disk text is analysed again, as a change is.
        pipeline.analyze(self.SOURCE, self.FILE, "change")
        deliver(self._result())

        (row,) = pipeline.get_tier3_file_results()
        assert (row["success"], row["marker"]) == (True, None)
        assert set(graph.actions) == {"/a"}

    def test_a_second_save_shows_the_first_superseded_until_its_own_result(self):
        pipeline, graph, callbacks = self._pipeline()
        pipeline.analyze(self.SOURCE, self.FILE, "save")
        pipeline.analyze(self.TYPED, self.FILE, "save")
        first, second = callbacks

        first(self._result(marker="superseded"))
        (row,) = pipeline.get_tier3_file_results()
        assert (row["success"], row["marker"]) == (False, "superseded")
        assert graph.actions == {}

        second(self._result())
        (row,) = pipeline.get_tier3_file_results()
        assert (row["success"], row["marker"]) == (True, None)
        assert set(graph.actions) == {"/a"}

    def test_the_first_saves_late_superseded_result_leaves_the_second_row(
        self, monkeypatch, caplog
    ):
        # Both saves at one wall-clock time: only their orders tell them apart.
        clock = WallClock(100.0)
        monkeypatch.setattr(ap, "time", clock)
        pipeline, _, callbacks = self._pipeline()
        pipeline.analyze(self.SOURCE, self.FILE, "save")
        pipeline.analyze(self.TYPED, self.FILE, "save")
        first, second = callbacks

        clock.now = 300.0
        second(self._result(submission_order=2))
        with caplog.at_level(logging.DEBUG, logger=self.LOGGER):
            first(self._result(marker="superseded", submission_order=1))

        (row,) = pipeline.get_tier3_file_results()
        assert (row["success"], row["marker"], row["duration"]) == (True, None, 200.0)
        assert any(
            r.levelno == logging.DEBUG
            and self.FILE in r.getMessage()
            and "newer submission" in r.getMessage()
            for r in caplog.records
        )

    @pytest.mark.parametrize(
        "row_order, result_order, replaces",
        [(2, 1, False), (2, 3, True), (2, None, True), (None, 1, True)],
        ids=["earlier", "later", "result-without-order", "row-without-order"],
    )
    def test_a_result_replaces_the_row_unless_submitted_before_it(
        self, monkeypatch, row_order, result_order, replaces
    ):
        # The wall clock gives each result its duration; the orders decide.
        clock = WallClock(100.0)
        monkeypatch.setattr(ap, "time", clock)
        pipeline, _, callbacks = self._pipeline()
        pipeline.run_tier3_background(self.SOURCE, self.FILE)
        clock.now = 200.0
        pipeline.run_tier3_background(self.SOURCE, self.FILE)
        arrives_last, arrives_first = callbacks

        clock.now = 400.0
        arrives_first(self._result(submission_order=row_order))
        arrives_last(self._result(marker="superseded", submission_order=result_order))

        (row,) = pipeline.get_tier3_file_results()
        assert row["marker"] == ("superseded" if replaces else None)
        assert row["duration"] == 400.0 - (100.0 if replaces else 200.0)

    def test_a_result_whose_closure_changed_is_not_recorded(self, caplog):
        pipeline, graph, callbacks = self._pipeline()
        pipeline.run_tier3_background(self.SOURCE, self.FILE)
        (deliver,) = callbacks
        with caplog.at_level(logging.DEBUG, logger=self.LOGGER):
            deliver(self._result(changed=True))

        assert pipeline.get_tier3_file_results() == []
        assert graph.actions == {}
        assert self._closure_lines(caplog, self.FILE)
        assert pipeline.get_pipeline_state()["tier3Running"] is False

    def test_a_withdrawn_result_keeps_its_marker_whatever_its_closure_did(self, caplog):
        pipeline, graph, callbacks = self._pipeline()
        pipeline.run_tier3_background(self.SOURCE, self.FILE)
        (deliver,) = callbacks
        with caplog.at_level(logging.DEBUG, logger=self.LOGGER):
            deliver(self._result(marker="superseded", changed=True))

        (row,) = pipeline.get_tier3_file_results()
        assert (row["success"], row["marker"]) == (False, "superseded")
        assert graph.actions == {}
        assert self._closure_lines(caplog, self.FILE) == []


# ---------------------------------------------------------------------------
# Which files count as analysed
# ---------------------------------------------------------------------------


class TestWhichFilesCountAsAnalysed:
    """The pipeline says whether a file is still marked as analysed."""

    @staticmethod
    def _pipeline() -> AnalysisPipeline:
        return AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

    def test_a_file_never_analysed_does_not_count(self):
        assert not self._pipeline().is_file_analyzed("a.ivy")

    def test_a_marked_file_counts(self):
        pipeline = self._pipeline()
        pipeline.mark_files_analyzed({"a.ivy"})

        assert pipeline.is_file_analyzed("a.ivy")
        assert not pipeline.is_file_analyzed("b.ivy")

    def test_an_invalidated_file_no_longer_counts(self):
        pipeline = self._pipeline()
        pipeline.mark_files_analyzed({"a.ivy", "b.ivy"})
        pipeline.invalidate_files({"a.ivy"})

        assert not pipeline.is_file_analyzed("a.ivy")
        assert pipeline.is_file_analyzed("b.ivy")

    def test_a_reset_forgets_every_file(self):
        pipeline = self._pipeline()
        pipeline.mark_files_analyzed({"a.ivy"})
        pipeline.reset_tracking()

        assert not pipeline.is_file_analyzed("a.ivy")


class TestWhichFilesAreUnanalysed:
    """The pipeline names the given files its record does not hold, per tier."""

    @staticmethod
    def _pipeline() -> AnalysisPipeline:
        return AnalysisPipeline(
            model=SemanticModel(),
            parser_adapter=NullParserAdapter(),
            enrichment_adapter=NullAstEnrichmentAdapter(),
            compiler_adapter=NullCompilerAdapter(),
        )

    def test_a_tier1_analysis_counts_for_tier1_only(self, tmp_path):
        a, b = str(tmp_path / "a.ivy"), str(tmp_path / "b.ivy")
        pipeline = self._pipeline()
        pipeline.run_tier1("#lang ivy1.7\n", a)

        assert pipeline.unanalysed_files([a, b], 1) == [b]
        assert pipeline.unanalysed_files([a, b], 2) == [a, b]

    def test_a_marked_file_counts_for_both_tiers(self, tmp_path):
        a, b = str(tmp_path / "a.ivy"), str(tmp_path / "b.ivy")
        pipeline = self._pipeline()
        pipeline.mark_files_analyzed({a})

        assert pipeline.unanalysed_files([a, b], 1) == [b]
        assert pipeline.unanalysed_files([a, b], 2) == [b]

    def test_the_input_order_and_form_are_kept(self, tmp_path):
        names = [str(tmp_path / n) for n in ("c.ivy", "a.ivy", "d.ivy", "b.ivy")]
        pipeline = self._pipeline()
        pipeline.mark_files_analyzed({names[1]})
        rest = [names[0], names[2], names[3]]

        assert pipeline.unanalysed_files(names, 1) == rest
        assert pipeline.unanalysed_files(iter(names), 2) == rest

    def test_a_symlinked_form_matches_its_real_path_both_ways(self, tmp_path):
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        (real_dir / "a.ivy").write_text("#lang ivy1.7\n")
        (real_dir / "b.ivy").write_text("#lang ivy1.7\n")
        link_dir = tmp_path / "link"
        link_dir.symlink_to(real_dir, target_is_directory=True)
        real_a, link_a = str(real_dir / "a.ivy"), str(link_dir / "a.ivy")
        real_b, link_b = str(real_dir / "b.ivy"), str(link_dir / "b.ivy")
        pipeline = self._pipeline()
        # One recorded in its symlinked form, the other in its real form.
        pipeline.run_tier1("#lang ivy1.7\n", link_a)
        pipeline.run_tier1("#lang ivy1.7\n", real_b)

        assert pipeline.unanalysed_files([real_a, link_b], 1) == []
        assert pipeline.unanalysed_files([link_a, real_b], 1) == []
        assert pipeline.unanalysed_files([real_a, link_b], 2) == [real_a, link_b]

    def test_no_file_is_analysed_before_any_analysis(self, tmp_path):
        a = str(tmp_path / "a.ivy")

        assert self._pipeline().unanalysed_files([a], 1) == [a]
        assert self._pipeline().unanalysed_files([], 1) == []

    @pytest.mark.parametrize("tier", [0, 3, "1"])
    def test_a_tier_other_than_one_or_two_is_refused(self, tier):
        with pytest.raises(ValueError):
            self._pipeline().unanalysed_files(["a.ivy"], tier)
