"""Tests for demand-driven deep parsing of shared modules."""

from unittest.mock import MagicMock, patch

import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.indexer.workspace_indexer import FileIndexStatus, WorkspaceIndexer
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.symbols import IvySymbol
from tests.helpers.deep_index import index_to_the_end


def _make_indexer(workspace_root="/fake/workspace"):
    parser = MagicMock()
    resolver = MagicMock()
    resolver.find_all_ivy_files.return_value = []
    resolver.resolve.return_value = None
    indexer = WorkspaceIndexer(workspace_root, parser, resolver)
    return indexer, parser


class TestDemandDeepParse:
    def test_deep_parse_on_demand_upgrades_symbols(self, tmp_path):
        path = tmp_path / "quic_types.ivy"
        path.write_text("type cid\n")
        filepath = str(path)
        indexer, parser = _make_indexer(str(tmp_path))
        indexer.resolver.find_all_ivy_files.return_value = [filepath]
        index_to_the_end(indexer)
        (scanned,) = indexer.lookup_symbol("cid")
        ast_sym = IvySymbol(
            name="cid",
            kind=SymbolKind.Class,
            range=(0, 0, 1, 0),
            detail="type cid, as the parse reads it",
            file_path=filepath,
        )
        assert scanned.symbol.detail != ast_sym.detail
        parser.parse.return_value = MagicMock(success=True, ast=MagicMock())
        with patch(
            "ivy_lsp.core.parsing.ast_to_symbols.ast_to_symbols", return_value=[ast_sym]
        ):
            upgraded = indexer.deep_parse_on_demand(filepath)
        assert upgraded is True
        (parsed,) = indexer.lookup_symbol("cid")
        assert parsed.symbol.kind == SymbolKind.Class
        assert parsed.symbol.detail == ast_sym.detail

    @pytest.mark.parametrize("parse", ["deep_parse_on_demand", "parse_for_navigation"])
    def test_a_file_that_is_no_utf_8_since_the_scan_is_not_parsed(
        self, tmp_path, parse
    ):
        path = tmp_path / "quic_types.ivy"
        path.write_text("type cid\n")
        indexer, parser = _make_indexer(str(tmp_path))
        indexer.resolver.find_all_ivy_files.return_value = [str(path)]
        index_to_the_end(indexer)
        parser.parse.reset_mock()
        path.write_bytes("# caf\xe9\ntype cid\n".encode("latin-1"))
        assert getattr(indexer, parse)(str(path)) is False
        parser.parse.assert_not_called()

    def test_a_parse_that_a_reindex_overtook_writes_no_row(self, tmp_path):
        path = tmp_path / "quic_types.ivy"
        path.write_text("#lang ivy1.7\ntype first\n")
        indexer, parser = _make_indexer(str(tmp_path))
        indexer.resolver.find_all_ivy_files.return_value = [str(path)]
        index_to_the_end(indexer)
        ivy = IvyParserWrapper()

        def parse(source, filename):
            result = ivy.parse(source, filename)
            if "first" in source:
                path.write_text("#lang ivy1.7\ntype second\n")
                index_to_the_end(indexer)
            return result

        parser.parse.side_effect = parse
        assert indexer.deep_parse_on_demand(str(path)) is False
        assert indexer.lookup_symbol("second")
        assert not indexer.lookup_symbol("first")

    def test_deep_parse_on_demand_skips_already_deep_parsed(self):
        indexer, parser = _make_indexer()
        filepath = "/fake/quic_types.ivy"
        indexer._deep_index_progress.file_statuses[filepath] = FileIndexStatus(
            filepath=filepath,
            shallow_indexed=True,
            deep_parse_attempted=True,
            deep_parse_succeeded=True,
        )
        result = indexer.deep_parse_on_demand(filepath)
        assert result is False
        parser.parse.assert_not_called()

    def test_deep_parse_on_demand_skips_unknown_file(self):
        indexer, parser = _make_indexer()
        result = indexer.deep_parse_on_demand("/fake/unknown.ivy")
        assert result is False
