"""Tests for ivy/deepIndexProgress and ivy/testFeatureMatrix handlers."""

from unittest.mock import MagicMock

from ivy_lsp.core.analysis.test_scope import TestScope
from ivy_lsp.core.indexer.workspace_indexer import FileIndexStatus
from ivy_lsp.lsp.ui.monitoring import (
    handle_deep_index_progress,
    handle_test_feature_matrix,
)


class TestDeepIndexProgressHandler:
    def _make_server(self, running=False, total=5, completed=3, current="test3.ivy"):
        server = MagicMock()
        file_statuses = {
            "/ws/test1.ivy": FileIndexStatus(
                filepath="/ws/test1.ivy",
                shallow_indexed=True,
                deep_parse_attempted=True,
                deep_parse_succeeded=True,
            ),
            "/ws/test2.ivy": FileIndexStatus(
                filepath="/ws/test2.ivy",
                shallow_indexed=True,
                deep_parse_attempted=True,
                deep_parse_succeeded=False,
                parse_error="module x not found",
            ),
            "/ws/test3.ivy": FileIndexStatus(
                filepath="/ws/test3.ivy",
                shallow_indexed=True,
            ),
        }
        server.indexer = MagicMock()
        server.indexer.get_deep_index_progress.return_value = {
            "running": running,
            "total_test_files": total,
            "completed_test_files": completed,
            "current_file": current if running else None,
            "started_at": 1700000000.0 if running else None,
            "file_status_count": len(file_statuses),
            "file_statuses": dict(file_statuses),
        }
        return server

    def test_returns_progress_structure(self):
        server = self._make_server(running=True)
        result = handle_deep_index_progress(server, {"includeFileStatuses": True})
        assert result["running"] is True
        assert result["totalTests"] == 5
        assert result["completedTests"] == 3
        assert result["currentFile"] == "test3.ivy"
        assert len(result["fileStatuses"]) == 3

    def test_file_statuses_have_required_fields(self):
        server = self._make_server()
        result = handle_deep_index_progress(server, {"includeFileStatuses": True})
        for fs in result["fileStatuses"]:
            assert "file" in fs
            assert "shallowIndexed" in fs
            assert "deepParseAttempted" in fs
            assert "deepParseSucceeded" in fs
            assert "parseError" in fs

    def test_no_indexer_returns_empty(self):
        server = MagicMock()
        server.indexer = None
        result = handle_deep_index_progress(server, {"includeFileStatuses": True})
        assert result["running"] is False
        assert result["totalTests"] == 0
        assert result["fileStatuses"] == []


_ENTRY = "/ws/protocol-testing/quic/quic_tests/quic_server_test.ivy"
_HARNESS = "/ws/protocol-testing/quic/quic_stack/quic_verify.ivy"


def _scope(test_file, kind):
    return TestScope(
        test_file=test_file,
        include_closure=frozenset({test_file}),
        exported_actions=frozenset({"quic.send"}),
        imported_actions=frozenset(),
        tester_role="unknown",
        kind=kind,
    )


class TestTestFeatureMatrixHandler:
    def _make_server(self):
        server = MagicMock()

        file_statuses = {
            _ENTRY: FileIndexStatus(
                filepath=_ENTRY,
                shallow_indexed=True,
                deep_parse_succeeded=True,
            ),
            _HARNESS: FileIndexStatus(
                filepath=_HARNESS,
                shallow_indexed=True,
                deep_parse_succeeded=False,
            ),
        }
        server.indexer = MagicMock()
        server.indexer.get_deep_index_progress.return_value = {
            "running": False,
            "total_test_files": 0,
            "completed_test_files": 0,
            "current_file": None,
            "started_at": None,
            "file_status_count": len(file_statuses),
            "file_statuses": dict(file_statuses),
        }
        server.indexer.requirement_graph.iter_test_scopes.return_value = [
            (_ENTRY, _scope(_ENTRY, "entry_point")),
            (_HARNESS, _scope(_HARNESS, "harness")),
        ]
        server.full_mode = True
        return server

    def test_returns_an_entry_for_every_scope(self):
        server = self._make_server()
        result = handle_test_feature_matrix(server)
        assert "tests" in result
        assert len(result["tests"]) == 2

    def test_every_entry_carries_its_scope_kind(self):
        server = self._make_server()
        result = handle_test_feature_matrix(server)
        kinds = {t["file"]: t["kind"] for t in result["tests"]}
        assert kinds == {_ENTRY: "entry_point", _HARNESS: "harness"}

    def test_deep_parsed_file_has_ready_features(self):
        server = self._make_server()
        result = handle_test_feature_matrix(server)
        entry = next(t for t in result["tests"] if t["file"] == _ENTRY)
        assert entry["features"]["completion"] == "ready"
        assert entry["features"]["diagnostics"] == "ready"

    def test_shallow_only_file_has_degraded_features(self):
        server = self._make_server()
        result = handle_test_feature_matrix(server)
        harness = next(t for t in result["tests"] if t["file"] == _HARNESS)
        assert harness["features"]["completion"] == "degraded"
        assert harness["features"]["diagnostics"] == "unavailable"

    def test_no_indexer_returns_empty(self):
        server = MagicMock()
        server.indexer = None
        result = handle_test_feature_matrix(server)
        assert result["tests"] == []

    def test_no_requirement_graph_returns_empty(self):
        server = self._make_server()
        server.indexer.requirement_graph = None
        result = handle_test_feature_matrix(server)
        assert result["tests"] == []
