"""Tests for WorkspaceIndexer stats, reindex, and stale file detection."""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

from ivy_lsp.core.indexer.workspace_indexer import IndexerStats, WorkspaceIndexer
from tests.helpers.deep_index import index_to_the_end


def _make_indexer(workspace_root="/tmp/test"):
    parser = MagicMock()
    resolver = MagicMock()
    resolver.find_all_ivy_files.return_value = []
    return WorkspaceIndexer(workspace_root, parser, resolver)


def _index_one_file(indexer, path, text):
    """Write *text* to *path* and index a workspace of that one file."""
    Path(path).write_text(text)
    indexer.resolver.find_all_ivy_files.return_value = [str(path)]
    index_to_the_end(indexer)


class TestIndexerStats:
    def test_get_stats_returns_dataclass(self):
        indexer = _make_indexer()
        stats = indexer.get_stats()
        assert isinstance(stats, IndexerStats)

    def test_initial_stats_are_zero(self):
        indexer = _make_indexer()
        stats = indexer.get_stats()
        assert stats.file_count == 0
        assert stats.symbol_count == 0
        assert stats.include_edge_count == 0
        assert stats.test_scope_count == 0
        assert stats.per_file_errors == []
        assert stats.stale_files == []

    def test_stats_after_symbols_added(self, tmp_path):
        indexer = _make_indexer(str(tmp_path))
        _index_one_file(indexer, tmp_path / "a.ivy", "type foo\ntype bar\n")
        stats = indexer.get_stats()
        assert stats.symbol_count == 2
        assert stats.file_count == 1

    def test_stats_include_edges(self):
        indexer = _make_indexer()
        indexer.include_graph.add_edge("a.ivy", "b.ivy")
        indexer.include_graph.add_edge("b.ivy", "c.ivy")
        stats = indexer.get_stats()
        assert stats.include_edge_count == 2

    def test_index_workspace_records_timing(self):
        indexer = _make_indexer()
        indexer.resolver.find_all_ivy_files.return_value = []
        indexer.index_workspace()
        stats = indexer.get_stats()
        assert stats.last_index_duration is not None
        assert stats.last_index_duration >= 0

    def test_stale_file_detection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = os.path.join(tmpdir, "test.ivy")
            indexer = _make_indexer(workspace_root=tmpdir)
            # A file with a symbol is tracked
            _index_one_file(indexer, test_file, "#lang ivy1.7\ntype x\n")

            # File exists: no stale
            stale = indexer.detect_stale_files()
            assert len(stale) == 0

            # Remove the file
            os.remove(test_file)
            stale = indexer.detect_stale_files()
            assert test_file in stale

    def test_per_file_errors_tracked(self):
        indexer = _make_indexer()
        indexer._index_errors = [
            {"uri": "a.ivy", "error": "parse failed"},
        ]
        stats = indexer.get_stats()
        assert len(stats.per_file_errors) == 1
        assert stats.per_file_errors[0]["uri"] == "a.ivy"


class TestReindex:
    def test_reindex_clears_and_reindexes(self, tmp_path):
        indexer = _make_indexer(str(tmp_path))
        _index_one_file(indexer, tmp_path / "old.ivy", "type cid\n")
        assert indexer.get_stats().symbol_count == 1
        indexer.resolver.find_all_ivy_files.return_value = []

        # reindex() resets everything
        indexer.reindex()
        stats = indexer.get_stats()
        assert stats.last_index_duration is not None
        # After reindex with no files found, symbols should be zero
        assert stats.symbol_count == 0
