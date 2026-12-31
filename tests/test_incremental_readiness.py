"""Tests for incremental readiness signaling."""

import threading
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from lsprotocol import types as lsp

from ivy_lsp.lsp.document_symbols import compute_document_symbols, register


class TestParserReadyEvent:
    """parser_ready_event should exist and be set in the finally block."""

    def test_server_has_parser_ready_event(self):
        from ivy_lsp.lsp.server import IvyLanguageServer

        server = IvyLanguageServer()
        assert hasattr(server, "parser_ready_event")
        assert isinstance(server.parser_ready_event, threading.Event)
        assert not server.parser_ready_event.is_set()


class TestSetupIndexerSignaling:
    """_setup_indexer should set parser_ready_event after _create_parser."""

    def test_parser_ready_set_before_create_indexer(self, tmp_path, monkeypatch):
        """parser_ready_event fires between _create_parser and _create_indexer."""
        from ivy_lsp.lsp.server import IvyLanguageServer

        server = IvyLanguageServer()
        call_log = []

        original_create_parser = server._create_parser

        def mock_create_parser(resolver):
            original_create_parser(resolver)
            call_log.append(("create_parser", server.parser_ready_event.is_set()))

        def mock_create_indexer(ws_root, resolver):
            call_log.append(
                ("create_indexer_start", server.parser_ready_event.is_set())
            )
            return False  # no indexer: the start ends here

        # A server that no client has initialized has no workspace to ask.
        monkeypatch.chdir(tmp_path)
        with (
            patch.object(
                IvyLanguageServer,
                "workspace",
                new_callable=PropertyMock,
                return_value=SimpleNamespace(folders={}),
            ),
            patch.object(server, "_create_parser", side_effect=mock_create_parser),
            patch.object(server, "_create_indexer", side_effect=mock_create_indexer),
        ):
            server._setup_indexer()

        parser_entries = [e for e in call_log if e[0] == "create_parser"]
        indexer_entries = [e for e in call_log if e[0] == "create_indexer_start"]

        assert parser_entries, "_create_parser was never called"
        assert indexer_entries, "_create_indexer was never called"
        assert not parser_entries[0][
            1
        ], "parser_ready_event should not be set during _create_parser"
        assert indexer_entries[0][
            1
        ], "parser_ready_event should be set before _create_indexer"


class TestDocumentSymbolReadyGate:
    """documentSymbol should wait on parser_ready_event, not _ready_event."""

    def test_compute_returns_symbols_with_parser_only(self):
        """Parser alone (no indexer) should produce symbols."""
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        parser = IvyParserWrapper()
        source = "#lang ivy1.7\n\ntype cid\ntype pkt_num\n"
        result = compute_document_symbols(parser, None, source, "test.ivy")
        assert len(result) >= 2, f"Expected >=2 symbols, got {len(result)}"
        names = [s.name for s in result]
        assert "cid" in names
        assert "pkt_num" in names

    async def test_status_symbol_on_timeout(self):
        """When parser_ready_event times out, a status symbol should be returned."""
        handlers = {}
        waited = []

        def _time_out(timeout):
            waited.append(timeout)
            return False

        server = SimpleNamespace(
            feature=lambda method: lambda fn: handlers.setdefault(method, fn),
            parser_ready_event=SimpleNamespace(is_set=lambda: False, wait=_time_out),
        )
        register(server)

        (sym,) = await handlers[lsp.TEXT_DOCUMENT_DOCUMENT_SYMBOL](
            lsp.DocumentSymbolParams(lsp.TextDocumentIdentifier("file:///ws/a.ivy"))
        )

        assert waited == [30.0]
        assert isinstance(sym, lsp.DocumentSymbol)
        assert "still initializing" in sym.name
        assert sym.kind == lsp.SymbolKind.Namespace
