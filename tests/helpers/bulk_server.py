"""A language server set up for its start-up bulk passes, with no editor."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from tests.helpers.compile_queue import on_disk
from tests.helpers.null_parser import NullParserAdapter


def bare_language_server():
    """A server made without its start, with no indexer.

    Returns:
        The server. Its ``protocol`` is a mock that keeps the notifications.
    """
    from ivy_lsp.lsp.server import IvyLanguageServer

    server = IvyLanguageServer.__new__(IvyLanguageServer)
    server.protocol = MagicMock()
    server._shutdown_event = threading.Event()
    server._indexer = None
    return server


def bulk_language_server(tmp_path, *, from_cache, status="fresh"):
    """A server over two files whose start-up workers run on daemon threads.

    Args:
        tmp_path: The workspace root.
        from_cache: Whether the model came from the stored index.
        status: The stored index's staleness.

    Returns:
        The server.
    """
    files = [
        on_disk(tmp_path, "a.ivy", "type cid\n"),
        on_disk(tmp_path, "b.ivy", "type cid\n"),
    ]
    model = SemanticModel()
    server = bare_language_server()
    server.event_loop = None  # as before ``initialize``: no loop is known
    server._indexer = SimpleNamespace(
        requirement_graph=None,
        resolver=None,
        covered_files=lambda: list(files),
        workspace_root=str(tmp_path),
    )
    server._semantic_model = model
    server._analysis_pipeline = AnalysisPipeline(
        model=model,
        parser_adapter=NullParserAdapter(),  # every T2 parse fails
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )
    server._semantic_model_from_cache = from_cache
    staleness = SimpleNamespace(status=status, file_changes=[])
    server._workspace_context = SimpleNamespace(
        protocol_indexes={
            "quic": SimpleNamespace(
                staleness=staleness,
                index_dir=str(tmp_path / "quic" / ".ivy-index"),
                protocol="quic",
            )
        }
    )
    server._bulk_analysis_cancel = threading.Event()
    server._client_supports_work_done_progress = False
    server._compiler_manager = None
    return server
