"""A workspace indexer over a mocked parser and resolver."""

from __future__ import annotations

from unittest.mock import MagicMock

from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer


def make_mocked_indexer(workspace_root="/fake/workspace"):
    """Create a WorkspaceIndexer with mocked parser and resolver.

    Args:
        workspace_root: The indexer's root.

    Returns:
        ``(indexer, parser, resolver)``.
    """
    parser = MagicMock()
    resolver = MagicMock()
    resolver.find_all_ivy_files.return_value = []
    resolver.resolve.return_value = None
    indexer = WorkspaceIndexer(workspace_root, parser, resolver)
    return indexer, parser, resolver


def mock_parse_result(success=True, ast=None):
    """Create a mock parse result.

    Args:
        success: Whether the parse succeeded.
        ast: The tree it gave.

    Returns:
        The mock.
    """
    result = MagicMock()
    result.success = success
    result.ast = ast
    return result
