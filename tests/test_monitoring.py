"""Tests for monitoring request handlers."""

from unittest.mock import MagicMock

import pytest

from ivy_lsp.lsp.ui.monitoring import (
    handle_analysis_pipeline_detail,
    handle_clear_cache,
    handle_feature_status,
    handle_indexer_stats,
    handle_operation_history,
    handle_reindex,
    handle_server_status,
)
from ivy_lsp.lsp.ui.status import ServerStateTracker


@pytest.fixture
def mock_server():
    server = MagicMock()
    server.state_tracker = ServerStateTracker()
    server.full_mode = True
    server.indexer = MagicMock()
    server.indexer.get_stats.return_value = MagicMock(
        file_count=10,
        symbol_count=100,
        include_edge_count=5,
        test_scope_count=2,
        per_file_errors=[],
        stale_files=[],
        last_index_time="2026-01-01T00:00:00+00:00",
        last_index_duration=1.5,
    )
    return server


class TestServerStatus:
    def test_returns_mode_and_version(self, mock_server):
        result = handle_server_status(mock_server)
        assert result["mode"] == "full"
        assert "version" in result
        assert "uptimeSeconds" in result
        assert result["indexingState"] == "idle"

    def test_light_mode(self, mock_server):
        mock_server.full_mode = False
        result = handle_server_status(mock_server)
        assert result["mode"] == "light"

    def test_includes_active_operations(self, mock_server):
        mock_server.state_tracker.operation_tracker.record_start("verify", "test.ivy")
        result = handle_server_status(mock_server)
        assert len(result["activeOperations"]) == 1
        assert result["activeOperations"][0]["type"] == "verify"

    def test_tools_follow_readiness_read_at_each_request(
        self, mock_server, monkeypatch
    ):
        from ivy_lsp.core import ivy_run

        missing = {"ivy_to_cpp"}
        monkeypatch.setattr(
            ivy_run, "ivy_entry_importable", lambda module: module not in missing
        )

        first = handle_server_status(mock_server)["toolAvailability"]
        missing.clear()
        second = handle_server_status(mock_server)["toolAvailability"]

        assert first == {"ivyCheck": True, "ivyc": False, "ivyShow": True}
        assert second == {"ivyCheck": True, "ivyc": True, "ivyShow": True}

    def test_initializing_true_when_server_is_initializing(self, mock_server):
        mock_server.initializing = True
        result = handle_server_status(mock_server)
        assert result["initializing"] is True

    def test_initializing_false_when_server_is_ready(self, mock_server):
        mock_server.initializing = False
        result = handle_server_status(mock_server)
        assert result["initializing"] is False

    def test_initializing_false_when_attribute_missing(self, mock_server):
        # Simulate older server without the initializing attribute
        del mock_server.initializing
        result = handle_server_status(mock_server)
        assert result["initializing"] is False


class TestIndexerStats:
    def test_returns_stats(self, mock_server):
        result = handle_indexer_stats(mock_server)
        assert result["fileCount"] == 10
        assert result["symbolCount"] == 100
        assert result["includeEdgeCount"] == 5
        assert result["testScopeCount"] == 2

    def test_no_indexer_returns_zeros(self, mock_server):
        mock_server.indexer = None
        result = handle_indexer_stats(mock_server)
        assert result["fileCount"] == 0


class TestOperationHistory:
    def test_returns_history(self, mock_server):
        tracker = mock_server.state_tracker.operation_tracker
        op_id = tracker.record_start("verify", "test.ivy")
        tracker.record_end(op_id, success=True, message="OK", duration=2.0)
        result = handle_operation_history(mock_server)
        assert len(result["operations"]) == 1
        assert result["operations"][0]["type"] == "verify"
        assert result["operations"][0]["success"] is True

    def test_empty_history(self, mock_server):
        result = handle_operation_history(mock_server)
        assert result["operations"] == []


class TestReindex:
    def test_triggers_reindex(self, mock_server):
        result = handle_reindex(mock_server)
        assert result["success"] is True
        mock_server.indexer.reindex.assert_called_once()

    def test_no_indexer_returns_error(self, mock_server):
        mock_server.indexer = None
        result = handle_reindex(mock_server)
        assert result["success"] is False


class TestClearCache:
    def test_reindexes_then_forgets_every_compile_result(self, mock_server):
        result = handle_clear_cache(mock_server)
        assert result["success"] is True
        mock_server.indexer.reindex.assert_called_once()
        mock_server.compiler_manager.invalidate_all.assert_called_once()

    def test_no_indexer_returns_error(self, mock_server):
        mock_server.indexer = None
        result = handle_clear_cache(mock_server)
        assert result["success"] is False


class TestFeatureStatus:
    """Tests for the ivy/featureStatus endpoint handler."""

    def _make_server(
        self,
        full_mode=True,
        has_indexer=True,
        has_pipeline=True,
        indexing_state="idle",
        has_parser=True,
    ):
        """Build a mock server with configurable feature availability."""
        server = MagicMock()
        server.state_tracker = ServerStateTracker()
        server.full_mode = full_mode
        if indexing_state == "indexing":
            server.state_tracker.set_indexing()
        elif indexing_state == "error":
            server.state_tracker.set_index_error("index failed")
        server.parser = MagicMock() if has_parser else None
        if has_indexer:
            server.indexer = MagicMock()
            server.indexer.requirement_graph = MagicMock()
        else:
            server.indexer = None
        if has_pipeline:
            server.semantic_model = MagicMock()
            server.semantic_model.node_count.return_value = 10
            server.semantic_model.edge_count.return_value = 5
            pipeline = MagicMock()
            pipeline.get_pipeline_state.return_value = {
                "tier1FileCount": 3,
                "tier2FileCount": 2,
                "tier3FileCount": 0,
                "tier3Running": False,
                "semanticNodeCount": 10,
                "semanticEdgeCount": 5,
                "semanticModelReady": True,
            }
            server.analysis_pipeline = pipeline
        else:
            server.semantic_model = None
            server.analysis_pipeline = None
        return server

    def test_returns_features_and_pipeline(self):
        server = self._make_server()
        result = handle_feature_status(server)
        assert "features" in result
        assert "analysisPipeline" in result
        assert isinstance(result["features"], list)
        assert len(result["features"]) >= 4

    def test_all_ready_in_full_mode_with_indexer(self):
        server = self._make_server(full_mode=True, has_indexer=True)
        result = handle_feature_status(server)
        statuses = {f["id"]: f["status"] for f in result["features"]}
        assert statuses["codeLens"] == "ready"
        assert statuses["diagnostics"] == "ready"
        assert statuses["navigation"] == "ready"

    def test_light_mode_degrades_diagnostics(self):
        server = self._make_server(full_mode=False)
        result = handle_feature_status(server)
        statuses = {f["id"]: f["status"] for f in result["features"]}
        assert statuses["diagnostics"] == "degraded"

    def test_no_indexer_disables_codelens_and_navigation(self):
        server = self._make_server(has_indexer=False)
        result = handle_feature_status(server)
        statuses = {f["id"]: f["status"] for f in result["features"]}
        assert statuses["codeLens"] == "unavailable"
        assert statuses["navigation"] == "unavailable"

    def test_indexing_in_progress_shows_loading(self):
        server = self._make_server(indexing_state="indexing")
        result = handle_feature_status(server)
        statuses = {f["id"]: f["status"] for f in result["features"]}
        assert statuses["codeLens"] == "loading"
        assert statuses["navigation"] == "loading"

    def test_no_pipeline_disables_semantic_and_rfc(self):
        server = self._make_server(has_pipeline=False)
        result = handle_feature_status(server)
        statuses = {f["id"]: f["status"] for f in result["features"]}
        assert statuses["semanticAnalysis"] == "unavailable"
        assert statuses["rfcCoverage"] == "unavailable"

    def test_pipeline_state_forwarded(self):
        server = self._make_server()
        result = handle_feature_status(server)
        ps = result["analysisPipeline"]
        assert ps["tier1FileCount"] == 3
        assert ps["semanticModelReady"] is True

    def test_each_feature_has_required_fields(self):
        server = self._make_server()
        result = handle_feature_status(server)
        for f in result["features"]:
            assert "id" in f
            assert "name" in f
            assert "status" in f
            assert f["status"] in ("ready", "degraded", "unavailable", "loading")
            assert "reason" in f

    def _make_server_with_real_model(self, annotations, requirements):
        """Like _make_server(), but with a real, populated SemanticModel.

        Needed so the compute_coverage() call path in handle_feature_status
        actually executes -- the MagicMock-based _make_server never reaches
        it: its get_nodes_by_type() calls return an unrelated MagicMock,
        and iterating that raises inside the try/except, silently skipping
        the "coverage" payload entirely -- exactly the gap Fix round 3
        closes.
        """
        from ivy_lsp.core.semantic.model import SemanticModel

        server = MagicMock()
        server.state_tracker = ServerStateTracker()
        server.full_mode = True
        server.parser = MagicMock()
        server.indexer = MagicMock()
        server.indexer.requirement_graph = MagicMock()

        model = SemanticModel()
        for req in requirements:
            model.add_node(req)
        for ann in annotations:
            model.add_node(ann)
        server.semantic_model = model

        pipeline = MagicMock()
        pipeline.get_pipeline_state.return_value = {
            "tier1FileCount": 1,
            "tier2FileCount": 0,
            "tier3FileCount": 0,
            "tier3Running": False,
            "semanticNodeCount": model.node_count(),
            "semanticEdgeCount": 0,
            "semanticModelReady": True,
        }
        server.analysis_pipeline = pipeline
        return server

    def test_rfc_coverage_surfaces_drop_explanation_when_tag_is_coarse(self):
        """Fix round 3: a coarse tag's coverage drop must not vanish.

        This is the one live surface that renders compute_coverage()'s
        output.
        """
        from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement

        requirements = [
            RfcRequirement(
                id="rfc9000:6.1", rfc="RFC9000", section="6.1", text="t", level="MUST"
            ),
            RfcRequirement(
                id="rfc9000:6.2", rfc="RFC9000", section="6.2", text="t", level="MUST"
            ),
            RfcRequirement(
                id="rfc9000:8.1",
                rfc="RFC9000",
                section="8.1",
                text="t",
                level="SHOULD",
            ),
        ]
        annotations = [
            RfcAnnotation(id="a:0:0", file="a.ivy", line=0, tags=["rfc9000:6"]),
            RfcAnnotation(id="a:1:0", file="a.ivy", line=1, tags=["rfc9000:8.1"]),
        ]
        server = self._make_server_with_real_model(annotations, requirements)

        result = handle_feature_status(server)
        rfc_feature = next(f for f in result["features"] if f["id"] == "rfcCoverage")
        coverage = rfc_feature["coverage"]

        assert coverage["total"] == 3
        assert coverage["covered"] == 1  # only rfc9000:8.1, exact
        assert coverage["uncovered"] == 2

        # The drop from a coarse tag must be explained here, not silently
        # dropped -- this is the exact gap Fix round 3 closes.
        assert "summaryLine" in coverage
        assert "2" in coverage["summaryLine"]
        assert "warnings" in coverage
        assert any(w.startswith("Coarse tag [rfc9000:6]") for w in coverage["warnings"])

    def test_rfc_coverage_omits_summary_line_when_fully_exact(self):
        """summaryLine/warnings are additive.

        They are absent when there is nothing to explain, so a client
        reading only total/covered/uncovered/byLevel is unaffected.
        """
        from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement

        requirements = [
            RfcRequirement(
                id="rfc9000:4.1", rfc="RFC9000", section="4.1", text="t", level="MUST"
            ),
        ]
        annotations = [
            RfcAnnotation(id="a:0:0", file="a.ivy", line=0, tags=["rfc9000:4.1"]),
        ]
        server = self._make_server_with_real_model(annotations, requirements)

        result = handle_feature_status(server)
        rfc_feature = next(f for f in result["features"] if f["id"] == "rfcCoverage")
        coverage = rfc_feature["coverage"]

        assert coverage["covered"] == 1
        assert "summaryLine" not in coverage
        assert "warnings" not in coverage

    def test_rfc_coverage_gives_one_warning_per_coarse_tag_naming_its_sites(self):
        """The panel shows the grouped warnings ivy_coverage gives."""
        from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement

        requirements = [
            RfcRequirement(
                id=rid, rfc="RFC9000", section=rid.split(":")[1], text="t", level="MUST"
            )
            for rid in ("rfc9000:6.1", "rfc9000:6.2", "rfc9000:8.1")
        ]
        annotations = [
            RfcAnnotation(id="a:0:0", file="a.ivy", line=0, tags=["rfc9000:6"]),
            RfcAnnotation(id="a:1:0", file="a.ivy", line=1, tags=["rfc9000:8.1"]),
            RfcAnnotation(id="a:2:0", file="a.ivy", line=2, tags=["rfc9000:6"]),
        ]
        server = self._make_server_with_real_model(annotations, requirements)

        result = handle_feature_status(server)
        rfc_feature = next(f for f in result["features"] if f["id"] == "rfcCoverage")

        assert rfc_feature["coverage"]["warnings"] == [
            "Coarse tag [rfc9000:6] (2 sites) is not an exact requirement ID; it "
            "only resolves via prefix expansion to 2 requirement(s), none credited "
            "as covered: ['rfc9000:6.1', 'rfc9000:6.2']. Use an exact tag per "
            "requirement."
        ]


class TestAnalysisPipelineDetail:
    """Tests for the ivy/analysisPipelineDetail endpoint handler."""

    def test_tier3_includes_pending_field(self):
        """tier3 section should include 'pending' from pipeline state."""
        server = MagicMock()
        pipeline = MagicMock()
        pipeline.get_pipeline_state.return_value = {
            "tier1FileCount": 5,
            "tier2FileCount": 3,
            "tier3FileCount": 2,
            "tier3Running": False,
            "tier3Succeeded": 2,
            "tier3Failed": 0,
            "tier3CurrentFile": None,
            "tier3LastFile": "a.ivy",
            "tier3LastCompletedAt": 1700000000.0,
            "tier3Pending": 3,
            "semanticNodeCount": 10,
            "semanticEdgeCount": 5,
            "semanticModelReady": True,
            "bulkAnalysisRunning": False,
            "bulkAnalysisTotal": 0,
            "bulkAnalysisCompleted": 0,
        }
        pipeline.get_tier3_file_results.return_value = []
        server.analysis_pipeline = pipeline
        server.compiler_manager = None
        server._bulk_compile_running = False
        server._bulk_compile_total = 0
        server._bulk_compile_completed = 0

        result = handle_analysis_pipeline_detail(server)
        assert result["tier3"]["pending"] == 3

    def test_tier3_pending_defaults_to_zero_without_pipeline(self):
        """When no pipeline exists, pending should default to 0."""
        server = MagicMock()
        server.analysis_pipeline = None
        server.compiler_manager = None
        server._bulk_compile_running = False
        server._bulk_compile_total = 0
        server._bulk_compile_completed = 0

        result = handle_analysis_pipeline_detail(server)
        assert result["tier3"]["pending"] == 0


class TestRegister:
    @staticmethod
    def _registered_methods():
        from ivy_lsp.lsp.ui.monitoring import register

        server = MagicMock()
        registered = {}

        def fake_feature(method, _options=None):
            def decorator(fn):
                registered[method] = fn
                return fn

            return decorator

        server.feature = fake_feature
        register(server)
        return registered

    def test_compilation_status_not_registered(self):
        assert "ivy/compilationStatus" not in self._registered_methods()

    def test_include_graph_not_registered(self):
        assert "ivy/includeGraph" not in self._registered_methods()
