"""Tests for the symbols WorkspaceIndexer indexes, looks up and puts in scope."""

import logging
import sys
import time
from unittest import mock

import pytest

from tests.conftest import QUIC_STACK_DIR
from tests.helpers.module_table import packages_dropped


class TestWorkspaceIndexerImport:
    def test_import(self):
        from ivy_lsp.core.indexer.workspace_indexer import (
            SymbolLocation,
            WorkspaceIndexer,
        )

        assert WorkspaceIndexer is not None
        assert SymbolLocation is not None


class TestIndexWorkspace:
    def test_index_workspace_parses_all_files(self, tmp_path):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype a_type\n")
        (tmp_path / "b.ivy").write_text("#lang ivy1.7\ntype b_type\n")

        parser = IvyParserWrapper()
        resolver = IncludeResolver(str(tmp_path))
        indexer = WorkspaceIndexer(str(tmp_path), parser, resolver)
        indexer.index_workspace()

        syms_a = indexer.get_symbols(str(tmp_path / "a.ivy"))
        syms_b = indexer.get_symbols(str(tmp_path / "b.ivy"))
        assert any(s.name == "a_type" for s in syms_a)
        assert any(s.name == "b_type" for s in syms_b)

    @pytest.mark.parametrize("files", [3, 40], ids=["one-by-one", "in-parallel"])
    def test_a_file_that_is_not_utf_8_stops_only_itself(self, tmp_path, caplog, files):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        bad = tmp_path / "a.ivy"
        bad.write_bytes("#lang ivy1.7\n# caf\xe9\ntype a_type\n".encode("latin-1"))
        for n in range(files):
            (tmp_path / f"b{n}.ivy").write_text(f"#lang ivy1.7\ntype b{n}_type\n")
        indexer = WorkspaceIndexer(
            str(tmp_path), IvyParserWrapper(), IncludeResolver(str(tmp_path))
        )
        with caplog.at_level(logging.WARNING):
            indexer.index_workspace()

        for n in range(files):
            [symbol] = indexer.lookup_symbol(f"b{n}_type")
            assert symbol.filepath == str(tmp_path / f"b{n}.ivy")
        assert indexer.lookup_symbol("a_type") == []
        assert f"Cannot read {bad}; file will not be indexed" in caplog.text


class TestReindexFile:
    def test_a_file_saved_as_no_utf_8_leaves_the_index(self, tmp_path, caplog):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        path = tmp_path / "a.ivy"
        path.write_text("#lang ivy1.7\ntype a_type\n")
        indexer = WorkspaceIndexer(
            str(tmp_path), IvyParserWrapper(), IncludeResolver(str(tmp_path))
        )
        indexer.index_workspace()
        path.write_bytes("#lang ivy1.7\n# caf\xe9\n".encode("latin-1"))
        with caplog.at_level(logging.WARNING):
            indexer.reindex_file_with_dependents(
                str(path), indexer.next_reindex_generation(str(path))
            )

        assert indexer.lookup_symbol("a_type") == []
        assert f"Cannot read {path}; file will not be indexed" in caplog.text

    def test_reindex_updates_symbols(self, tmp_path):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        f = tmp_path / "a.ivy"
        f.write_text("#lang ivy1.7\ntype old_type\n")
        parser = IvyParserWrapper()
        resolver = IncludeResolver(str(tmp_path))
        indexer = WorkspaceIndexer(str(tmp_path), parser, resolver)
        indexer.index_workspace()
        assert any(s.name == "old_type" for s in indexer.get_symbols(str(f)))

        time.sleep(0.05)
        f.write_text("#lang ivy1.7\ntype new_type\n")
        indexer.reindex_file_with_dependents(
            str(f), indexer.next_reindex_generation(str(f))
        )
        names = [s.name for s in indexer.get_symbols(str(f))]
        assert "new_type" in names


class TestLookupSymbol:
    def test_lookup_finds_symbol_across_files(self, tmp_path):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        (tmp_path / "types.ivy").write_text("#lang ivy1.7\ntype cid\n")
        (tmp_path / "frame.ivy").write_text(
            "#lang ivy1.7\ninclude types\ntype frame_type\n"
        )
        parser = IvyParserWrapper()
        resolver = IncludeResolver(str(tmp_path))
        indexer = WorkspaceIndexer(str(tmp_path), parser, resolver)
        indexer.index_workspace()
        results = indexer.lookup_symbol("cid")
        assert len(results) >= 1
        filepaths = [r.filepath for r in results]
        assert str(tmp_path / "types.ivy") in filepaths

    def test_lookup_qualified_name(self, tmp_path):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        source = "#lang ivy1.7\n\nobject frame = {\n    type this\n}\n"
        (tmp_path / "a.ivy").write_text(source)
        parser = IvyParserWrapper()
        resolver = IncludeResolver(str(tmp_path))
        indexer = WorkspaceIndexer(str(tmp_path), parser, resolver)
        indexer.index_workspace()
        results = indexer.lookup_symbol("frame")
        assert len(results) >= 1


class TestGetSymbolsInScope:
    def test_includes_own_and_transitive_symbols(self, tmp_path):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        (tmp_path / "base.ivy").write_text("#lang ivy1.7\ntype base_t\n")
        (tmp_path / "mid.ivy").write_text("#lang ivy1.7\ninclude base\ntype mid_t\n")
        (tmp_path / "top.ivy").write_text("#lang ivy1.7\ninclude mid\ntype top_t\n")
        parser = IvyParserWrapper()
        resolver = IncludeResolver(str(tmp_path))
        indexer = WorkspaceIndexer(str(tmp_path), parser, resolver)
        indexer.index_workspace()

        scope_syms = indexer.get_symbols_in_scope(str(tmp_path / "top.ivy"))
        names = [s.name for s in scope_syms]
        assert "top_t" in names
        assert "mid_t" in names
        assert "base_t" in names

    def test_file_without_includes_only_own_symbols(self, tmp_path):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype a_t\n")
        (tmp_path / "b.ivy").write_text("#lang ivy1.7\ntype b_t\n")
        parser = IvyParserWrapper()
        resolver = IncludeResolver(str(tmp_path))
        indexer = WorkspaceIndexer(str(tmp_path), parser, resolver)
        indexer.index_workspace()
        scope_a = indexer.get_symbols_in_scope(str(tmp_path / "a.ivy"))
        names = [s.name for s in scope_a]
        assert "a_t" in names
        assert "b_t" not in names

    def test_walks_the_scope_files_in_sorted_order(self, tmp_path):
        """Every process meets a scope's rows in one order (engine-landing 388).

        A set's iteration order cannot be forced, so the scope comes as a list
        in an unsorted order; the second call reads the cached walk.
        """
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        for name in ("a", "b", "c"):
            (tmp_path / f"{name}.ivy").write_text(f"#lang ivy1.7\ntype {name}_t\n")
        parser = IvyParserWrapper()
        resolver = IncludeResolver(str(tmp_path))
        indexer = WorkspaceIndexer(str(tmp_path), parser, resolver)
        indexer.index_workspace()
        unsorted = [str(tmp_path / f"{name}.ivy") for name in ("c", "a", "b")]
        indexer.get_scope_files_for_file = lambda path: list(unsorted)

        first = indexer.get_symbols_in_scope(str(tmp_path / "a.ivy"))
        again = indexer.get_symbols_in_scope(str(tmp_path / "a.ivy"))

        assert [s.name for s in first] == ["a_t", "b_t", "c_t"]
        assert [s.name for s in again] == ["a_t", "b_t", "c_t"]


class TestWorkspaceIndexerQuicStack:
    def test_index_quic_stack(self, quic_stack_dir):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        parser = IvyParserWrapper()
        resolver = IncludeResolver(str(QUIC_STACK_DIR))
        indexer = WorkspaceIndexer(str(QUIC_STACK_DIR), parser, resolver)
        indexer.index_workspace()

        results = indexer.lookup_symbol("cid")
        assert len(results) >= 1

        frame_scope = indexer.get_symbols_in_scope(
            str(QUIC_STACK_DIR / "quic_frame.ivy")
        )
        assert len(frame_scope) > 5


class TestTryTokenize:
    """Tests for _try_tokenize exception handling (H-SF1 fix)."""

    def test_import_error_returns_none_silently(self):
        from ivy_lsp.core.indexer.workspace_indexer import _try_tokenize

        # Setting a module to None in sys.modules makes `from X import Y` raise
        # ImportError
        name = "ivy_lsp.core.parsing.token_stream"
        with packages_dropped(name):
            sys.modules[name] = None  # type: ignore[assignment]
            result = _try_tokenize("type foo", "test.ivy")
        assert result is None

    def test_unexpected_error_logs_and_returns_none(self, caplog):
        from ivy_lsp.core.indexer.workspace_indexer import _try_tokenize

        with mock.patch(
            "ivy_lsp.core.parsing.token_stream.tokenize_ivy",
            side_effect=RuntimeError("tokenizer bug"),
        ):
            with caplog.at_level(
                logging.DEBUG, logger="ivy_lsp.core.indexer.workspace_indexer"
            ):
                result = _try_tokenize("type foo", "test.ivy")
        assert result is None
        assert any("Tokenization failed" in r.message for r in caplog.records)
