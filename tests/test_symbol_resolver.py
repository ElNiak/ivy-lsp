"""Tests for ivy_lsp.infra.utils.symbol_resolver shared helpers."""

from __future__ import annotations

from unittest.mock import MagicMock

from ivy_lsp.infra.utils.symbol_resolver import ensure_deep_parsed


class TestEnsureDeepParsed:
    """Test demand-driven deep parse guard."""

    def test_calls_deep_parse_when_available(self):
        indexer = MagicMock(spec=["deep_parse_on_demand"])
        ensure_deep_parsed(indexer, "/path/to/file.ivy")
        indexer.deep_parse_on_demand.assert_called_once_with("/path/to/file.ivy")

    def test_no_op_when_method_missing(self):
        indexer = MagicMock(spec=[])
        ensure_deep_parsed(indexer, "/path/to/file.ivy")  # should not raise

    def test_no_op_when_indexer_is_none(self):
        ensure_deep_parsed(None, "/path/to/file.ivy")  # should not raise
