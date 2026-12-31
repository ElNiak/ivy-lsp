"""Test that compiler cache is invalidated when files change.

A re-index purges the compilation results of the changed file and of the files
that include it directly.
"""

import os
from unittest.mock import MagicMock

from tests.helpers.mocked_indexer import make_mocked_indexer


class TestCompilerCacheInvalidation:
    """A re-index hands its file and its include graph to the compiler manager."""

    def test_reindex_skips_when_no_pipeline(self):
        """When no analysis pipeline is set, a re-index should not crash."""
        indexer, _, _ = make_mocked_indexer()
        # _analysis_pipeline is None by default
        path = "/fake/workspace/file.ivy"

        # Should not raise
        indexer.reindex_file_with_dependents(
            path, indexer.next_reindex_generation(path)
        )

    def test_reindex_skips_when_no_compiler_manager(self):
        """When the pipeline has no compiler manager, a re-index should not crash."""
        indexer, _, _ = make_mocked_indexer()

        mock_pipeline = MagicMock()
        mock_pipeline._compiler_manager = None
        indexer.set_analysis_pipeline(mock_pipeline)
        path = "/fake/workspace/file.ivy"

        # Should not raise
        indexer.reindex_file_with_dependents(
            path, indexer.next_reindex_generation(path)
        )

    def test_reindex_file_with_dependents_invalidates_compiler_cache(self):
        """The compiler manager drops the changed file and its direct includers.

        One call names the file and the graph; the manager reads the includers
        from the graph itself.
        """
        indexer, _, _ = make_mocked_indexer()

        mock_compiler_manager = MagicMock()
        mock_pipeline = MagicMock()
        mock_pipeline._compiler_manager = mock_compiler_manager
        indexer.set_analysis_pipeline(mock_pipeline)

        base = os.path.abspath("/fake/workspace/base.ivy")

        indexer.reindex_file_with_dependents(
            base, indexer.next_reindex_generation(base)
        )

        mock_compiler_manager.invalidate_dependents.assert_called_once_with(
            base, indexer.include_graph
        )
