"""Test that compiler cache is invalidated when files change.

A re-index purges the compilation results of the changed file and of every
file that includes it, so no stale artifact is served afterwards.
"""

import os
from unittest.mock import MagicMock

from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer


def _make_indexer(workspace_root="/fake/workspace"):
    """Create a WorkspaceIndexer with mocked parser and resolver."""
    parser = MagicMock()
    resolver = MagicMock()
    resolver.find_all_ivy_files.return_value = []
    resolver.resolve.return_value = None
    indexer = WorkspaceIndexer(workspace_root, parser, resolver)
    return indexer, parser, resolver


class TestCompilerCacheInvalidation:
    """A re-index invalidates the compiler cache of every dirty file."""

    def test_reindex_skips_when_no_pipeline(self):
        """When no analysis pipeline is set, a re-index should not crash."""
        indexer, _, _ = _make_indexer()
        # _analysis_pipeline is None by default
        path = "/fake/workspace/file.ivy"

        # Should not raise
        indexer.reindex_file_with_dependents(
            path, indexer.next_reindex_generation(path)
        )

    def test_reindex_skips_when_no_compiler_manager(self):
        """When the pipeline has no compiler manager, a re-index should not crash."""
        indexer, _, _ = _make_indexer()

        mock_pipeline = MagicMock()
        mock_pipeline._compiler_manager = None
        indexer.set_analysis_pipeline(mock_pipeline)
        path = "/fake/workspace/file.ivy"

        # Should not raise
        indexer.reindex_file_with_dependents(
            path, indexer.next_reindex_generation(path)
        )

    def test_reindex_file_with_dependents_invalidates_compiler_cache(self):
        """reindex_file_with_dependents should also invalidate the compiler cache.

        It invalidates the compiler cache for every dirty file.
        """
        indexer, _, _ = _make_indexer()

        mock_compiler_manager = MagicMock()
        mock_pipeline = MagicMock()
        mock_pipeline._compiler_manager = mock_compiler_manager
        indexer.set_analysis_pipeline(mock_pipeline)

        base = os.path.abspath("/fake/workspace/base.ivy")
        dep = os.path.abspath("/fake/workspace/dep.ivy")

        # Set up include graph: dep includes base, so changing base dirties dep
        indexer.include_graph.get_included_by = MagicMock(
            side_effect=lambda f: [dep] if f == base else []
        )

        indexer.reindex_file_with_dependents(
            base, indexer.next_reindex_generation(base)
        )

        # Should be called for each dirty file
        calls = mock_compiler_manager.invalidate.call_args_list
        invalidated = {c.args[0] for c in calls}
        assert base in invalidated
        assert dep in invalidated
