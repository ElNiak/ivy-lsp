"""Tests for the index of the QUIC stack: includes, lookup, scope and definition."""

import re

import pytest
from lsprotocol.types import Position

from tests.conftest import QUIC_STACK_DIR
from tests.helpers.deep_index import index_to_the_end


class TestQuicStackIndex:
    @pytest.fixture
    def quic_indexer(self, quic_stack_dir):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        parser = IvyParserWrapper()
        resolver = IncludeResolver(str(QUIC_STACK_DIR))
        indexer = WorkspaceIndexer(str(QUIC_STACK_DIR), parser, resolver)
        index_to_the_end(indexer)
        return indexer

    def test_include_resolution_all_files(self, quic_indexer):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver

        resolver = IncludeResolver(str(QUIC_STACK_DIR))
        unresolved = []
        for f in sorted(QUIC_STACK_DIR.glob("*.ivy")):
            source = f.read_text()
            includes = re.findall(r"^include\s+(\w+)", source, re.MULTILINE)
            for inc in includes:
                result = resolver.resolve(inc, str(f))
                if result is None:
                    unresolved.append((f.name, inc))
        for fname, inc_name in unresolved:
            assert inc_name in {
                "byte_stream",
                "tls_record",
                "tls_msg",
                "tls_protocol",
                "quic_fsm_sending",
                "quic_fsm_receiving",
                "quic_ack_frequency_extension",
                "quic_time",
                "ip",
                "ipv6",
            }, f"Unexpected unresolved: {fname} -> {inc_name}"

    def test_lookup_pkt_num(self, quic_indexer):
        results = quic_indexer.lookup_symbol("pkt_num")
        assert len(results) >= 1

    def test_symbols_in_scope_includes_transitives(self, quic_indexer):
        frame_file = str(QUIC_STACK_DIR / "quic_frame.ivy")
        scope = quic_indexer.get_symbols_in_scope(frame_file)
        assert len(scope) >= 10

    def test_goto_definition_from_frame(self, quic_indexer):
        from ivy_lsp.lsp.navigation.definition import goto_definition

        frame_file = QUIC_STACK_DIR / "quic_frame.ivy"
        source = frame_file.read_text()
        lines = source.split("\n")
        for i, line in enumerate(lines):
            if "cid" in line and not line.strip().startswith("#"):
                col = line.index("cid")
                pos = Position(line=i, character=col + 1)
                result = goto_definition(quic_indexer, str(frame_file), pos, lines)
                if result is not None:
                    break

    def test_server_can_instantiate_with_features(self):
        from ivy_lsp.lsp.server import IvyLanguageServer

        server = IvyLanguageServer()
        assert server.indexer is None  # not initialized yet


class TestIndexerPackageImports:
    def test_import_from_package(self):
        from ivy_lsp.core.indexer import (
            CachedFile,
            FileCache,
            IncludeResolver,
            SymbolLocation,
            WorkspaceIndexer,
        )

        assert CachedFile is not None
        assert FileCache is not None
        assert IncludeResolver is not None
        assert SymbolLocation is not None
        assert WorkspaceIndexer is not None
