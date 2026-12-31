"""The diagnostics handlers on a mock server, and a diagnostic to publish."""

from __future__ import annotations

from unittest.mock import MagicMock

from lsprotocol import types as lsp

from ivy_lsp.lsp.diagnostics.publisher import DiagnosticCache, register


def make_diagnostic(message: str, line: int = 0, data=None) -> lsp.Diagnostic:
    """Create a minimal LSP Diagnostic.

    Args:
        message: Its message.
        line: Its line, from 0.
        data: Its ``data``.

    Returns:
        An error of ten characters at the line's start.
    """
    return lsp.Diagnostic(
        range=lsp.Range(
            start=lsp.Position(line=line, character=0),
            end=lsp.Position(line=line, character=10),
        ),
        message=message,
        severity=lsp.DiagnosticSeverity.Error,
        source="test",
        data=data,
    )


def diagnostics_server(cache=None):
    """Return a MagicMock server with all required attributes for diagnostics.

    Args:
        cache: Its diagnostic cache; None makes an empty one.

    Returns:
        The server, whose one document is a two-line Ivy file.
    """
    server = MagicMock()
    server.parser = None
    server.indexer = None
    server.semantic_model = None
    server.analysis_pipeline = None
    # Set-up has ended; a MagicMock attribute would read as still setting up.
    server.initializing = False
    server.diagnostic_cache = cache or DiagnosticCache()

    doc = MagicMock()
    doc.source = "#lang ivy1.7\ntype cid\n"
    doc.version = 1
    server.workspace.get_text_document.return_value = doc
    server.workspace.text_documents = {}
    return server


def diagnostics_handlers(server):
    """Call register(server) and return (handlers, options) dicts.

    Args:
        server: The server the handlers read.

    Returns:
        ``(handlers, options)``, both by method.
    """
    handlers = {}
    options_map = {}

    def fake_feature(method, options=None):
        def decorator(fn):
            handlers[method] = fn
            if options is not None:
                options_map[method] = options
            return fn

        return decorator

    server.feature = fake_feature
    register(server)
    return handlers, options_map
