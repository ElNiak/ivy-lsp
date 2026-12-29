"""Tests for LSP 3.17 Pull-Model Diagnostics.

Covers DiagnosticCache, textDocument/diagnostic handler,
workspace/diagnostic handler, handler registration options,
push-pull interaction, and edge cases.
"""

import asyncio
import json
import logging
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from lsprotocol import types as lsp
from pygls.workspace import TextDocument

from ivy_lsp.core.ivy_run import ProcessRun
from ivy_lsp.infra.config import get_config
from ivy_lsp.lsp.diagnostics import publisher
from ivy_lsp.lsp.diagnostics.publisher import DiagnosticCache
from tests.helpers.include_editor import IncludeEditor
from tests.helpers.pull_diagnostics import (
    diagnostics_handlers,
    diagnostics_server,
    make_diagnostic,
)
from tests.helpers.spoiled_files import EACH_WAY_TO_SPOIL_A_FILE

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_hint(message: str) -> lsp.Diagnostic:
    """Create a minimal LSP Diagnostic of the severity ``strict`` alone shows."""
    hint = make_diagnostic(message)
    hint.severity = lsp.DiagnosticSeverity.Hint
    return hint


def _parser_spy() -> MagicMock:
    """Return a parser whose ``parse`` calls are counted; every parse succeeds."""
    parser = MagicMock()
    parser.parse.return_value = MagicMock(success=True, errors=[])
    return parser


def _records(caplog, phase: str) -> list[tuple[str, dict]]:
    """Return (message, data) for each structured record of ``[DIA:<phase>]``."""
    found = []
    prefix = f"[DIA:{phase}] "
    for record in caplog.records:
        text = record.getMessage()
        if text.startswith(prefix):
            message, _, data = text[len(prefix) :].partition(" | ")
            found.append((message, json.loads(data) if data else {}))
    return found


class _ComputeRecorder:
    """Stands for ``compute_diagnostics``: records each call, returns one diagnostic."""

    def __init__(self, side_effect=None):
        self.calls: list[dict] = []
        self._side_effect = side_effect

    def __call__(self, parser, source, filepath, indexer, semantic_model, parse):
        self.calls.append({"parser": parser, "source": source, "parse": parse})
        if self._side_effect is not None:
            self._side_effect()
        return [make_diagnostic("computed")]


# ===========================================================================
# 1. DiagnosticCache
# ===========================================================================


class TestDiagnosticCache:
    """Unit tests for DiagnosticCache in isolation."""

    # -- the result id of a text ---------------------------------------------

    @pytest.mark.parametrize(
        "source", ["", "hello", "type cid\n# \u00e9\u00e0\u00fc\n"]
    )
    def test_a_text_has_one_result_id_whichever_cache_stores_it(self, source):
        """A client that holds the id of a list is told that it is unchanged."""
        diags = [make_diagnostic("x")]
        first, second = (
            DiagnosticCache().update_fast("file:///a.ivy", source, diags)
            for _ in range(2)
        )
        assert first == second

    @pytest.mark.parametrize("other", ["b", "a\n", "\u00e0", ""])
    def test_another_text_has_another_result_id(self, other):
        cache = DiagnosticCache()
        diags = [make_diagnostic("x")]
        before = cache.update_fast("file:///a.ivy", "a", diags)
        assert cache.update_fast("file:///a.ivy", other, diags) != before
        assert cache.get_merged_for_text("file:///a.ivy", "a") is None

    # -- update_fast ---------------------------------------------------------

    def test_update_fast_returns_result_id(self):
        cache = DiagnosticCache()
        rid = cache.update_fast("file:///a.ivy", "src", [make_diagnostic("x")])
        assert isinstance(rid, str)
        assert rid == cache.get("file:///a.ivy").result_id

    def test_update_fast_stores_entry(self):
        cache = DiagnosticCache()
        diags = [make_diagnostic("x")]
        cache.update_fast("file:///a.ivy", "src", diags)
        entry = cache.get("file:///a.ivy")
        assert entry is not None
        assert entry.diagnostics == diags
        assert entry.deep_diagnostics is None

    def test_update_fast_preserves_deep_when_source_unchanged(self):
        cache = DiagnosticCache()
        source = "#lang ivy1.7\n"
        cache.update_fast("file:///a.ivy", source, [make_diagnostic("fast")])
        cache.update_deep("file:///a.ivy", [make_diagnostic("deep")])
        # Re-update fast with same source
        rid = cache.update_fast("file:///a.ivy", source, [make_diagnostic("fast2")])
        entry = cache.get("file:///a.ivy")
        assert entry.deep_diagnostics is not None
        assert rid == entry.result_id

    def test_update_fast_clears_deep_when_source_changed(self):
        cache = DiagnosticCache()
        cache.update_fast("file:///a.ivy", "v1", [make_diagnostic("fast")])
        deep_rid = cache.update_deep("file:///a.ivy", [make_diagnostic("deep")])
        # Update fast with different source
        rid = cache.update_fast("file:///a.ivy", "v2", [make_diagnostic("fast2")])
        entry = cache.get("file:///a.ivy")
        assert entry.deep_diagnostics is None
        assert rid == entry.result_id
        assert rid != deep_rid

    # -- update_deep ---------------------------------------------------------

    def test_update_deep_returns_result_id(self):
        cache = DiagnosticCache()
        fast_rid = cache.update_fast("file:///a.ivy", "src", [])
        rid = cache.update_deep("file:///a.ivy", [make_diagnostic("deep")])
        assert isinstance(rid, str)
        assert rid == cache.get("file:///a.ivy").result_id
        assert rid != fast_rid

    def test_update_deep_returns_none_for_missing_uri(self):
        cache = DiagnosticCache()
        assert cache.update_deep("file:///missing", []) is None

    def test_update_deep_overlays_deep_diagnostics(self):
        cache = DiagnosticCache()
        cache.update_fast("file:///a.ivy", "src", [])
        deep = [make_diagnostic("deep")]
        cache.update_deep("file:///a.ivy", deep)
        entry = cache.get("file:///a.ivy")
        assert entry.deep_diagnostics == deep

    # -- get -----------------------------------------------------------------

    def test_get_returns_none_for_unknown_uri(self):
        cache = DiagnosticCache()
        assert cache.get("file:///unknown") is None

    # -- get_merged ----------------------------------------------------------

    def test_get_merged_returns_none_for_unknown_uri(self):
        cache = DiagnosticCache()
        assert cache.get_merged("file:///unknown") is None

    def test_get_merged_returns_fast_only_when_no_deep(self):
        cache = DiagnosticCache()
        diags = [make_diagnostic("a"), make_diagnostic("b")]
        cache.update_fast("file:///a.ivy", "src", diags)
        result = cache.get_merged("file:///a.ivy")
        assert result is not None
        rid, merged = result
        assert len(merged) == 2

    def test_get_merged_combines_fast_and_deep(self):
        cache = DiagnosticCache()
        cache.update_fast(
            "file:///a.ivy", "src", [make_diagnostic("f1"), make_diagnostic("f2")]
        )
        cache.update_deep("file:///a.ivy", [make_diagnostic("d1")])
        result = cache.get_merged("file:///a.ivy")
        assert result is not None
        rid, merged = result
        assert len(merged) == 3
        assert rid == cache.get("file:///a.ivy").result_id

    # -- get_merged_for_text -------------------------------------------------

    def test_get_merged_for_text_returns_none_for_unknown_uri(self):
        cache = DiagnosticCache()
        assert cache.get_merged_for_text("file:///unknown", "src") is None

    def test_get_merged_for_text_returns_the_entry_of_that_text(self):
        cache = DiagnosticCache()
        cache.update_fast("file:///a.ivy", "src", [make_diagnostic("f1")])
        rid = cache.update_deep("file:///a.ivy", [make_diagnostic("d1")])
        result = cache.get_merged_for_text("file:///a.ivy", "src")
        assert result is not None
        got_rid, merged = result
        assert got_rid == rid
        assert [d.message for d in merged] == ["f1", "d1"]

    def test_get_merged_for_text_returns_none_for_other_text(self):
        cache = DiagnosticCache()
        cache.update_fast("file:///a.ivy", "v1", [make_diagnostic("f1")])
        assert cache.get_merged_for_text("file:///a.ivy", "v2") is None

    # -- invalidate ----------------------------------------------------------

    def test_invalidate_removes_entry(self):
        cache = DiagnosticCache()
        cache.update_fast("file:///a.ivy", "src", [])
        cache.invalidate("file:///a.ivy")
        assert cache.get("file:///a.ivy") is None

    def test_invalidate_noop_for_unknown_uri(self):
        cache = DiagnosticCache()
        cache.invalidate("file:///unknown")  # should not raise

    # -- thread safety -------------------------------------------------------

    def test_thread_safety_concurrent_updates(self):
        cache = DiagnosticCache()
        errors = []

        def worker(n):
            try:
                for i in range(50):
                    uri = f"file:///thread{n}_{i}.ivy"
                    cache.update_fast(
                        uri, f"src{n}_{i}", [make_diagnostic(f"d{n}_{i}")]
                    )
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        for n in range(4):
            for i in range(50):
                stored = cache.get_merged(f"file:///thread{n}_{i}.ivy")
                assert stored is not None
                assert [d.message for d in stored[1]] == [f"d{n}_{i}"]


class TestResultIdFollowsDiagnostics:
    """An entry's result id is a key over its text, fast and deep diagnostics."""

    URI = "file:///a.ivy"

    def test_same_text_and_equal_diagnostics_keep_the_id(self):
        cache = DiagnosticCache()
        rid1 = cache.update_fast(self.URI, "src", [make_diagnostic("x")])
        rid2 = cache.update_fast(self.URI, "src", [make_diagnostic("x")])
        assert rid1 == rid2

    def test_other_fast_diagnostics_for_the_same_text_change_the_id(self):
        cache = DiagnosticCache()
        rid1 = cache.update_fast(self.URI, "src", [make_diagnostic("x")])
        rid2 = cache.update_fast(self.URI, "src", [make_diagnostic("y")])
        assert rid1 != rid2

    def test_other_fast_diagnostics_beside_a_kept_deep_list_change_the_id(self):
        cache = DiagnosticCache()
        cache.update_fast(self.URI, "src", [make_diagnostic("x")])
        rid1 = cache.update_deep(self.URI, [make_diagnostic("deep")])
        rid2 = cache.update_fast(self.URI, "src", [make_diagnostic("y")])
        assert cache.get(self.URI).deep_diagnostics is not None
        assert rid1 != rid2

    def test_a_kept_deep_list_counts_in_the_id_a_fast_store_returns(self):
        """Storing the same fast list again keeps the deep list in the id."""
        cache = DiagnosticCache()
        fast_only = cache.update_fast(self.URI, "src", [make_diagnostic("x")])
        with_deep = cache.update_deep(self.URI, [make_diagnostic("deep")])
        again = cache.update_fast(self.URI, "src", [make_diagnostic("x")])
        assert cache.get(self.URI).deep_diagnostics is not None
        assert again == with_deep
        assert with_deep != fast_only

    def test_other_deep_diagnostics_change_the_id(self):
        cache = DiagnosticCache()
        cache.update_fast(self.URI, "src", [])
        rid1 = cache.update_deep(self.URI, [make_diagnostic("a")])
        rid2 = cache.update_deep(self.URI, [make_diagnostic("b")])
        assert rid1 != rid2

    def test_equal_deep_diagnostics_keep_the_id(self):
        cache = DiagnosticCache()
        cache.update_fast(self.URI, "src", [])
        rid1 = cache.update_deep(self.URI, [make_diagnostic("a")])
        rid2 = cache.update_deep(self.URI, [make_diagnostic("a")])
        assert rid1 == rid2

    def test_no_deep_check_and_an_empty_deep_check_differ(self):
        cache = DiagnosticCache()
        no_deep = cache.update_fast("file:///a.ivy", "src", [make_diagnostic("x")])
        cache.update_fast("file:///b.ivy", "src", [make_diagnostic("x")])
        empty_deep = cache.update_deep("file:///b.ivy", [])
        assert no_deep != empty_deep

    def test_other_text_with_equal_diagnostics_changes_the_id(self):
        cache = DiagnosticCache()
        rid1 = cache.update_fast(self.URI, "v1", [make_diagnostic("x")])
        rid2 = cache.update_fast(self.URI, "v2", [make_diagnostic("x")])
        assert rid1 != rid2

    def test_two_caches_agree_on_the_id(self):
        """A server that restarts gives the same text and diagnostics the same id."""
        ids = []
        for _ in range(2):
            cache = DiagnosticCache()
            fast_rid = cache.update_fast(self.URI, "src", [make_diagnostic("x")])
            deep_rid = cache.update_deep(self.URI, [make_diagnostic("deep")])
            ids.append((fast_rid, deep_rid))
        assert ids[0] == ids[1]

    def test_data_key_order_does_not_change_the_id(self):
        cache = DiagnosticCache()
        rid1 = cache.update_fast(
            self.URI, "src", [make_diagnostic("x", data={"a": 1, "b": 2})]
        )
        rid2 = cache.update_fast(
            self.URI, "src", [make_diagnostic("x", data={"b": 2, "a": 1})]
        )
        assert rid1 == rid2

    def test_data_holding_values_json_cannot_write_still_stores(self):
        """A ``data`` value that is not JSON never stops a store."""
        cache = DiagnosticCache()
        diag = make_diagnostic("x", data={"p": Path("x"), "s": {1}})

        rid = cache.update_fast(self.URI, "src", [diag])

        assert isinstance(rid, str)
        assert cache.get(self.URI).diagnostics == [diag]

    @pytest.mark.asyncio
    async def test_an_open_whose_data_json_cannot_write_still_pushes(self, monkeypatch):
        diag = make_diagnostic("x", data={"p": Path("x"), "s": {1}})
        monkeypatch.setattr(publisher, "compute_diagnostics", lambda *a, **k: [diag])
        server = diagnostics_server()
        handlers, _ = diagnostics_handlers(server)
        params = MagicMock()
        params.text_document.uri = self.URI

        await handlers[lsp.TEXT_DOCUMENT_DID_OPEN](params)

        published = server.text_document_publish_diagnostics.call_args.args[0]
        assert published.diagnostics == [diag]


# ===========================================================================
# 2. textDocument/diagnostic handler
# ===========================================================================


class TestTextDocumentDiagnosticHandler:
    """Tests for the textDocument/diagnostic pull handler."""

    def test_handler_registered_with_correct_method(self):
        server = diagnostics_server()
        handlers, _ = diagnostics_handlers(server)
        assert lsp.TEXT_DOCUMENT_DIAGNOSTIC in handlers

    def test_handler_is_async(self):
        server = diagnostics_server()
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC]
        assert asyncio.iscoroutinefunction(handler)

    @pytest.mark.asyncio
    async def test_returns_unchanged_when_previous_result_id_matches(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC]

        uri = "file:///test.ivy"
        rid = cache.update_fast(uri, "#lang ivy1.7\n", [make_diagnostic("x")])

        params = lsp.DocumentDiagnosticParams(
            text_document=lsp.TextDocumentIdentifier(uri=uri),
            previous_result_id=rid,
        )
        result = await handler(params)
        assert isinstance(result, lsp.RelatedUnchangedDocumentDiagnosticReport)
        assert result.result_id == rid

    @pytest.mark.asyncio
    async def test_returns_full_when_previous_result_id_mismatches(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC]

        uri = "file:///test.ivy"
        cache.update_fast(uri, "#lang ivy1.7\n", [])

        params = lsp.DocumentDiagnosticParams(
            text_document=lsp.TextDocumentIdentifier(uri=uri),
            previous_result_id="stale-id",
        )
        result = await handler(params)
        assert isinstance(result, lsp.RelatedFullDocumentDiagnosticReport)

    @pytest.mark.asyncio
    async def test_returns_full_when_no_previous_result_id(self):
        server = diagnostics_server()
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC]

        params = lsp.DocumentDiagnosticParams(
            text_document=lsp.TextDocumentIdentifier(uri="file:///test.ivy"),
        )
        result = await handler(params)
        assert isinstance(result, lsp.RelatedFullDocumentDiagnosticReport)

    @pytest.mark.asyncio
    async def test_full_report_includes_result_id(self):
        server = diagnostics_server()
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC]

        params = lsp.DocumentDiagnosticParams(
            text_document=lsp.TextDocumentIdentifier(uri="file:///test.ivy"),
        )
        result = await handler(params)
        assert isinstance(result, lsp.RelatedFullDocumentDiagnosticReport)
        assert result.result_id is not None
        assert len(result.result_id) > 0

    @pytest.mark.asyncio
    async def test_merges_deep_diagnostics_if_available(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC]

        uri = "file:///test.ivy"
        source = "#lang ivy1.7\ntype cid\n"
        server.workspace.get_text_document.return_value.source = source
        # Pre-populate cache with deep diagnostics
        cache.update_fast(uri, source, [])
        cache.update_deep(uri, [make_diagnostic("deep-error")])

        params = lsp.DocumentDiagnosticParams(
            text_document=lsp.TextDocumentIdentifier(uri=uri),
        )
        result = await handler(params)
        assert isinstance(result, lsp.RelatedFullDocumentDiagnosticReport)
        messages = [d.message for d in result.items]
        assert "deep-error" in messages
        assert result.result_id == cache.get(uri).result_id

    @pytest.mark.asyncio
    async def test_falls_back_to_disk_when_document_not_open(self, tmp_path):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC]

        # Write a real file
        ivy_file = tmp_path / "disk.ivy"
        ivy_file.write_text("#lang ivy1.7\ntype cid\n")
        uri = f"file://{ivy_file}"

        server.workspace.get_text_document.side_effect = TextDocument

        params = lsp.DocumentDiagnosticParams(
            text_document=lsp.TextDocumentIdentifier(uri=uri),
        )
        result = await handler(params)
        assert isinstance(result, lsp.RelatedFullDocumentDiagnosticReport)

    @pytest.mark.asyncio
    async def test_returns_empty_report_when_disk_read_fails(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC]

        server.workspace.get_text_document.side_effect = TextDocument
        uri = "file:///nonexistent/path/test.ivy"

        params = lsp.DocumentDiagnosticParams(
            text_document=lsp.TextDocumentIdentifier(uri=uri),
        )
        result = await handler(params)
        assert isinstance(result, lsp.RelatedFullDocumentDiagnosticReport)
        assert result.items == []
        assert result.result_id == "empty"

    @pytest.mark.asyncio
    async def test_updates_cache_on_fresh_computation(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC]

        uri = "file:///fresh.ivy"
        assert cache.get(uri) is None

        params = lsp.DocumentDiagnosticParams(
            text_document=lsp.TextDocumentIdentifier(uri=uri),
        )
        await handler(params)
        assert cache.get(uri) is not None


# ===========================================================================
# 3. workspace/diagnostic handler
# ===========================================================================


class TestWorkspaceDiagnosticHandler:
    """Tests for the workspace/diagnostic pull handler."""

    def test_handler_registered_with_correct_method(self):
        server = diagnostics_server()
        handlers, _ = diagnostics_handlers(server)
        assert lsp.WORKSPACE_DIAGNOSTIC in handlers

    def test_handler_is_async(self):
        server = diagnostics_server()
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.WORKSPACE_DIAGNOSTIC]
        assert asyncio.iscoroutinefunction(handler)

    @pytest.mark.asyncio
    async def test_returns_workspace_diagnostic_report(self):
        server = diagnostics_server()
        server.workspace.text_documents = {}
        server.indexer = None
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.WORKSPACE_DIAGNOSTIC]

        params = lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
        result = await handler(params)
        assert isinstance(result, lsp.WorkspaceDiagnosticReport)

    @pytest.mark.asyncio
    async def test_unchanged_report_for_matching_previous_result_id(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.WORKSPACE_DIAGNOSTIC]

        uri = "file:///a.ivy"
        rid = cache.update_fast(uri, "#lang ivy1.7\n", [make_diagnostic("x")])
        server.workspace.text_documents = {uri: MagicMock(uri=uri)}
        server.indexer = None

        params = lsp.WorkspaceDiagnosticParams(
            previous_result_ids=[
                lsp.PreviousResultId(uri=uri, value=rid),
            ],
        )
        result = await handler(params)
        assert len(result.items) == 1
        item = result.items[0]
        assert isinstance(item, lsp.WorkspaceUnchangedDocumentDiagnosticReport)
        assert item.result_id == rid

    @pytest.mark.asyncio
    async def test_full_report_for_mismatched_previous_result_id(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.WORKSPACE_DIAGNOSTIC]

        uri = "file:///a.ivy"
        cache.update_fast(uri, "#lang ivy1.7\n", [make_diagnostic("x")])
        server.workspace.text_documents = {uri: MagicMock(uri=uri)}
        server.indexer = None

        params = lsp.WorkspaceDiagnosticParams(
            previous_result_ids=[
                lsp.PreviousResultId(uri=uri, value="wrong-id"),
            ],
        )
        result = await handler(params)
        assert len(result.items) == 1
        item = result.items[0]
        assert isinstance(item, lsp.WorkspaceFullDocumentDiagnosticReport)

    @pytest.mark.asyncio
    async def test_returns_cached_merged_when_available(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.WORKSPACE_DIAGNOSTIC]

        uri = "file:///a.ivy"
        cache.update_fast(uri, "#lang ivy1.7\n", [make_diagnostic("fast")])
        cache.update_deep(uri, [make_diagnostic("deep")])
        server.workspace.text_documents = {uri: MagicMock(uri=uri)}
        server.indexer = None

        params = lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
        result = await handler(params)
        assert len(result.items) == 1
        item = result.items[0]
        assert isinstance(item, lsp.WorkspaceFullDocumentDiagnosticReport)
        assert len(item.items) == 2  # fast + deep

    @pytest.mark.asyncio
    async def test_computes_fresh_for_uncached_files(self, tmp_path):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.WORKSPACE_DIAGNOSTIC]

        ivy_file = tmp_path / "fresh.ivy"
        ivy_file.write_text("#lang ivy1.7\ntype t\n")
        uri = f"file://{ivy_file}"

        server.workspace.text_documents = {}
        server.workspace.get_text_document.side_effect = TextDocument
        indexer = MagicMock()
        indexer.get_all_ivy_file_paths.return_value = [str(ivy_file)]
        # The index holds no parse of this text.
        indexer.indexed_parse.return_value = None
        server.indexer = indexer

        params = lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
        result = await handler(params)
        assert len(result.items) == 1
        item = result.items[0]
        assert isinstance(item, lsp.WorkspaceFullDocumentDiagnosticReport)
        # Cache should now have the entry
        assert cache.get(uri) is not None

    @pytest.mark.asyncio
    async def test_collects_uris_from_open_docs_and_indexer(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.WORKSPACE_DIAGNOSTIC]

        uri_open = "file:///open.ivy"
        uri_indexed = "file:///indexed.ivy"
        cache.update_fast(uri_open, "src1", [])
        cache.update_fast(uri_indexed, "src2", [])

        server.workspace.text_documents = {uri_open: MagicMock(uri=uri_open)}
        indexer = MagicMock()
        indexer.get_all_ivy_file_paths.return_value = ["/indexed.ivy"]
        server.indexer = indexer

        params = lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
        result = await handler(params)
        assert len(result.items) == 2

    @pytest.mark.asyncio
    async def test_skips_files_with_oserror(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.WORKSPACE_DIAGNOSTIC]

        server.workspace.text_documents = {}
        server.workspace.get_text_document.side_effect = TextDocument
        indexer = MagicMock()
        indexer.get_all_ivy_file_paths.return_value = ["/nonexistent/path.ivy"]
        server.indexer = indexer

        params = lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
        result = await handler(params)
        assert result.items == []

    @pytest.mark.asyncio
    async def test_no_indexer_only_open_docs(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.WORKSPACE_DIAGNOSTIC]

        uri = "file:///a.ivy"
        cache.update_fast(uri, "src", [make_diagnostic("x")])
        server.workspace.text_documents = {uri: MagicMock(uri=uri)}
        server.indexer = None

        params = lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
        result = await handler(params)
        assert len(result.items) == 1

    @pytest.mark.asyncio
    async def test_empty_workspace_returns_empty_items(self):
        server = diagnostics_server()
        server.workspace.text_documents = {}
        server.indexer = None
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.WORKSPACE_DIAGNOSTIC]

        params = lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
        result = await handler(params)
        assert result.items == []


# ===========================================================================
# 3b. A pull reads what the document events stored
# ===========================================================================


class TestPullReadsTheCache:
    """A pull answers from the cache, and computes only what nothing stored."""

    URI = "file:///test.ivy"
    SOURCE = "#lang ivy1.7\ntype cid\n"

    def _server(self):
        server = diagnostics_server()
        server.workspace.get_text_document.return_value.source = self.SOURCE
        server.parser = _parser_spy()
        return server

    async def _pull(self, server, previous_result_id=None, uri=URI):
        handlers, _ = diagnostics_handlers(server)
        return await handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC](
            lsp.DocumentDiagnosticParams(
                text_document=lsp.TextDocumentIdentifier(uri=uri),
                previous_result_id=previous_result_id,
            )
        )

    @pytest.mark.asyncio
    async def test_a_pull_of_stored_text_parses_nothing(self):
        server = self._server()
        server.indexer = MagicMock()
        server.diagnostic_cache.update_fast(
            self.URI, self.SOURCE, [make_diagnostic("f")]
        )
        rid = server.diagnostic_cache.update_deep(self.URI, [make_diagnostic("d")])

        result = await self._pull(server)

        assert isinstance(result, lsp.RelatedFullDocumentDiagnosticReport)
        assert [d.message for d in result.items] == ["f", "d"]
        assert result.result_id == rid
        server.parser.parse.assert_not_called()
        server.indexer.indexed_parse.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_miss_with_an_indexed_parse_hands_it_over(self, monkeypatch):
        recorder = _ComputeRecorder()
        monkeypatch.setattr(publisher, "compute_diagnostics", recorder)
        server = self._server()
        indexed = object()
        server.indexer = MagicMock()
        server.indexer.indexed_parse.return_value = indexed

        result = await self._pull(server)

        assert [(c["parser"], c["parse"]) for c in recorder.calls] == [(None, indexed)]
        server.indexer.indexed_parse.assert_called_once_with("/test.ivy", self.SOURCE)
        server.parser.parse.assert_not_called()
        stored = server.diagnostic_cache.get_merged_for_text(self.URI, self.SOURCE)
        assert stored is not None
        assert (result.result_id, result.items) == stored

    @pytest.mark.asyncio
    async def test_a_miss_without_one_parses_once_and_is_cached(self):
        server = self._server()

        first = await self._pull(server)
        second = await self._pull(server)

        assert server.parser.parse.call_count == 1
        assert second.result_id == first.result_id
        assert second.items == first.items

    @pytest.mark.asyncio
    async def test_a_miss_over_another_texts_entry_stores_the_pulled_text(self, caplog):
        """An older text's entry, untouched while the pull computes, is replaced."""
        server = self._server()
        cache = server.diagnostic_cache
        cache.update_fast(self.URI, "#lang ivy1.7\n", [make_diagnostic("older")])

        with caplog.at_level(logging.DEBUG, logger=publisher.__name__):
            first = await self._pull(server)
        second = await self._pull(server)

        ((_message, data), *_rest) = _records(caplog, "pull")
        assert data["store"] == "stored"
        assert cache.get_merged_for_text(self.URI, self.SOURCE) == (
            first.result_id,
            first.items,
        )
        assert server.parser.parse.call_count == 1
        assert second.result_id == first.result_id

    @pytest.mark.asyncio
    async def test_an_event_store_racing_the_miss_is_kept_whole(
        self, monkeypatch, caplog
    ):
        """A document event that stores the same text while the pull computes wins."""
        server = self._server()
        cache = server.diagnostic_cache

        def change_job_lands():
            cache.update_fast(self.URI, self.SOURCE, [make_diagnostic("event")])
            cache.update_deep(self.URI, [make_diagnostic("deep")])

        monkeypatch.setattr(
            publisher, "compute_diagnostics", _ComputeRecorder(change_job_lands)
        )

        with caplog.at_level(logging.DEBUG, logger=publisher.__name__):
            result = await self._pull(server)

        assert [d.message for d in result.items] == ["event", "deep"]
        assert result.result_id == cache.get(self.URI).result_id
        assert [d.message for d in cache.get(self.URI).diagnostics] == ["event"]
        ((_message, data),) = _records(caplog, "pull")
        assert (data["way"], data["store"]) == ("own parse", "superseded")

    @pytest.mark.asyncio
    async def test_an_event_store_of_other_text_racing_the_miss_is_kept(
        self, monkeypatch, caplog
    ):
        """The pull answers for the text it read, and leaves the newer text's entry."""
        server = self._server()
        cache = server.diagnostic_cache
        newer = self.SOURCE + "type other\n"

        def change_job_lands():
            cache.update_fast(self.URI, newer, [make_diagnostic("event")])
            cache.update_deep(self.URI, [make_diagnostic("deep")])

        monkeypatch.setattr(
            publisher, "compute_diagnostics", _ComputeRecorder(change_job_lands)
        )

        with caplog.at_level(logging.DEBUG, logger=publisher.__name__):
            result = await self._pull(server)

        kept = cache.get_merged_for_text(self.URI, newer)
        assert kept is not None
        assert [d.message for d in kept[1]] == ["event", "deep"]
        assert [d.message for d in result.items] == ["computed"]
        # The id the cache would give the pulled text and its diagnostics.
        expected_id = DiagnosticCache().update_fast(
            self.URI, self.SOURCE, [make_diagnostic("computed")]
        )
        assert result.result_id == expected_id
        ((_message, data),) = _records(caplog, "pull")
        assert (data["way"], data["store"]) == ("own parse", "overtaken")

    @pytest.mark.asyncio
    async def test_a_pull_never_drives_the_pipeline(self):
        server = self._server()
        server.analysis_pipeline = MagicMock()

        await self._pull(server)
        await self._pull(server)
        handlers, _ = diagnostics_handlers(server)
        await handlers[lsp.WORKSPACE_DIAGNOSTIC](
            lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
        )
        server.workspace.text_documents = {
            "file:///other.ivy": MagicMock(uri="file:///other.ivy")
        }
        await handlers[lsp.WORKSPACE_DIAGNOSTIC](
            lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
        )

        assert server.analysis_pipeline.mock_calls == []

    # -- the record of each pull ---------------------------------------------

    async def _recorded_way(self, server, caplog, previous_result_id=None):
        with caplog.at_level(logging.DEBUG, logger=publisher.__name__):
            await self._pull(server, previous_result_id)
        ((message, data),) = _records(caplog, "pull")
        assert data["filepath"] == "/test.ivy"
        return data["way"], data["report"]

    @pytest.mark.asyncio
    async def test_a_cache_answer_is_recorded(self, caplog):
        server = self._server()
        server.diagnostic_cache.update_fast(self.URI, self.SOURCE, [])
        assert await self._recorded_way(server, caplog) == ("cache", "full")

    @pytest.mark.asyncio
    async def test_an_unchanged_answer_is_recorded(self, caplog):
        server = self._server()
        rid = server.diagnostic_cache.update_fast(self.URI, self.SOURCE, [])
        assert await self._recorded_way(server, caplog, rid) == ("cache", "unchanged")

    @pytest.mark.asyncio
    async def test_an_index_parse_is_recorded(self, caplog, monkeypatch):
        monkeypatch.setattr(publisher, "compute_diagnostics", _ComputeRecorder())
        server = self._server()
        server.indexer = MagicMock()
        server.indexer.indexed_parse.return_value = object()
        assert await self._recorded_way(server, caplog) == ("index parse", "full")

    @pytest.mark.asyncio
    async def test_an_own_parse_is_recorded(self, caplog):
        server = self._server()
        assert await self._recorded_way(server, caplog) == ("own parse", "full")

    @pytest.mark.asyncio
    async def test_no_parser_is_recorded(self, caplog):
        server = self._server()
        server.parser = None
        assert await self._recorded_way(server, caplog) == ("no parser", "full")

    @pytest.mark.asyncio
    async def test_an_unreadable_file_is_recorded(self, caplog):
        server = self._server()
        server.workspace.get_text_document.side_effect = TextDocument
        with caplog.at_level(logging.DEBUG, logger=publisher.__name__):
            result = await self._pull(server, uri="file:///nonexistent/test.ivy")
        assert result.result_id == "empty"
        ((_message, data),) = _records(caplog, "pull")
        assert data["filepath"] == "/nonexistent/test.ivy"
        assert (data["way"], data["report"]) == ("unreadable", "full")


class TestAPullFollowsTheDiagnosticMode:
    """A pull answers what the ``diagnostic_mode`` setting shows of what is stored."""

    URI = "file:///test.ivy"
    SOURCE = "#lang ivy1.7\ntype cid\n"

    @pytest.fixture
    def set_mode(self, monkeypatch):
        """Set the mode as a server started with that setting reads it."""
        from ivy_lsp.infra.config import reset_config

        def _set(mode: str) -> None:
            monkeypatch.setenv("IVY_LSP_DIAGNOSTIC_MODE", mode)
            reset_config()

        return _set

    def _server(self, stored=True):
        server = diagnostics_server()
        server.workspace.get_text_document.return_value.source = self.SOURCE
        server.workspace.text_documents = {self.URI: MagicMock(uri=self.URI)}
        if stored:
            server.diagnostic_cache.update_fast(
                self.URI, self.SOURCE, [make_diagnostic("error"), _make_hint("hint")]
            )
            server.diagnostic_cache.update_deep(
                self.URI, [_make_hint("deep hint"), make_diagnostic("deep error")]
            )
        return server

    async def _pull(self, server, whole_workspace, previous=None):
        """Pull the document, by the request named, and return its report."""
        handlers, _ = diagnostics_handlers(server)
        if whole_workspace:
            ids = [] if previous is None else [lsp.PreviousResultId(self.URI, previous)]
            answer = await handlers[lsp.WORKSPACE_DIAGNOSTIC](
                lsp.WorkspaceDiagnosticParams(previous_result_ids=ids)
            )
            [report] = answer.items
            return report
        return await handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC](
            lsp.DocumentDiagnosticParams(
                text_document=lsp.TextDocumentIdentifier(uri=self.URI),
                previous_result_id=previous,
            )
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("whole_workspace", [False, True])
    async def test_a_stored_answer_holds_what_the_mode_shows(
        self, set_mode, whole_workspace
    ):
        set_mode("standard")
        server = self._server()

        report = await self._pull(server, whole_workspace)

        assert [d.message for d in report.items] == ["error", "deep error"]
        # The cache keeps every one.
        _rid, stored = server.diagnostic_cache.get_merged(self.URI)
        assert [d.message for d in stored] == [
            "error",
            "hint",
            "deep hint",
            "deep error",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("whole_workspace", [False, True])
    async def test_a_computed_answer_holds_what_the_mode_shows(
        self, set_mode, monkeypatch, whole_workspace
    ):
        set_mode("standard")
        monkeypatch.setattr(
            publisher,
            "compute_diagnostics",
            lambda *_args: [_make_hint("hint"), make_diagnostic("error")],
        )
        server = self._server(stored=False)

        report = await self._pull(server, whole_workspace)

        assert [d.message for d in report.items] == ["error"]
        _rid, stored = server.diagnostic_cache.get_merged(self.URI)
        assert [d.message for d in stored] == ["hint", "error"]
        # Its id is the one a next pull is compared with.
        again = await self._pull(server, whole_workspace, report.result_id)
        assert again.kind == "unchanged"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("whole_workspace", [False, True])
    @pytest.mark.parametrize("mode", ["basic", "standard", "strict"])
    async def test_unchanged_is_answered_in_the_mode_the_id_was_given_in(
        self, set_mode, whole_workspace, mode
    ):
        set_mode(mode)
        server = self._server()

        first = await self._pull(server, whole_workspace)
        second = await self._pull(server, whole_workspace, first.result_id)

        assert (first.kind, second.kind) == ("full", "unchanged")
        assert second.result_id == first.result_id

    @pytest.mark.asyncio
    @pytest.mark.parametrize("whole_workspace", [False, True])
    @pytest.mark.parametrize(
        ("held", "now", "messages"),
        [
            ("strict", "standard", ["error", "deep error"]),
            ("standard", "strict", ["error", "hint", "deep hint", "deep error"]),
            ("standard", "basic", ["error", "deep error"]),
        ],
    )
    async def test_an_id_given_in_another_mode_is_answered_in_full(
        self, set_mode, whole_workspace, held, now, messages
    ):
        """A client that keeps its ids over a restart is not left the old list."""
        set_mode(held)
        first = await self._pull(self._server(), whole_workspace)
        set_mode(now)

        second = await self._pull(self._server(), whole_workspace, first.result_id)

        assert second.kind == "full"
        assert [d.message for d in second.items] == messages
        assert second.result_id != first.result_id


class TestWorkspacePullReadsTheCache:
    """The workspace pull's fallback computes like the per-document pull."""

    @pytest.mark.asyncio
    async def test_the_fallback_hands_over_the_indexed_parse(
        self, tmp_path, monkeypatch
    ):
        recorder = _ComputeRecorder()
        monkeypatch.setattr(publisher, "compute_diagnostics", recorder)
        ivy_file = tmp_path / "unopened.ivy"
        ivy_file.write_text("#lang ivy1.7\ntype t\n")
        uri = f"file://{ivy_file}"
        server = diagnostics_server()
        server.parser = _parser_spy()
        server.workspace.get_text_document.side_effect = TextDocument
        indexed = object()
        server.indexer = MagicMock()
        server.indexer.get_all_ivy_file_paths.return_value = [str(ivy_file)]
        server.indexer.indexed_parse.return_value = indexed
        handlers, _ = diagnostics_handlers(server)

        result = await handlers[lsp.WORKSPACE_DIAGNOSTIC](
            lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
        )

        assert [(c["parser"], c["parse"]) for c in recorder.calls] == [(None, indexed)]
        server.parser.parse.assert_not_called()
        (item,) = result.items
        stored = server.diagnostic_cache.get_merged_for_text(
            uri, "#lang ivy1.7\ntype t\n"
        )
        assert stored == (item.result_id, item.items)

    @pytest.mark.asyncio
    async def test_an_event_store_racing_the_fallback_is_kept_whole(self, monkeypatch):
        uri = "file:///open.ivy"
        source = "#lang ivy1.7\ntype cid\n"
        server = diagnostics_server()
        server.workspace.text_documents = {uri: MagicMock(uri=uri)}
        cache = server.diagnostic_cache

        def change_job_lands():
            cache.update_fast(uri, source, [make_diagnostic("event")])

        monkeypatch.setattr(
            publisher, "compute_diagnostics", _ComputeRecorder(change_job_lands)
        )
        handlers, _ = diagnostics_handlers(server)

        (item,) = (
            await handlers[lsp.WORKSPACE_DIAGNOSTIC](
                lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
            )
        ).items

        assert [d.message for d in item.items] == ["event"]
        assert item.result_id == cache.get(uri).result_id
        assert [d.message for d in cache.get(uri).diagnostics] == ["event"]

    @pytest.mark.asyncio
    async def test_an_event_store_of_other_text_racing_the_fallback_is_kept(
        self, monkeypatch
    ):
        uri = "file:///open.ivy"
        source = "#lang ivy1.7\ntype cid\n"
        newer = source + "type other\n"
        server = diagnostics_server()
        server.workspace.text_documents = {uri: MagicMock(uri=uri)}
        cache = server.diagnostic_cache

        def change_job_lands():
            cache.update_fast(uri, newer, [make_diagnostic("event")])

        monkeypatch.setattr(
            publisher, "compute_diagnostics", _ComputeRecorder(change_job_lands)
        )
        handlers, _ = diagnostics_handlers(server)

        (item,) = (
            await handlers[lsp.WORKSPACE_DIAGNOSTIC](
                lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
            )
        ).items

        kept = cache.get_merged_for_text(uri, newer)
        assert kept is not None
        assert [d.message for d in kept[1]] == ["event"]
        assert [d.message for d in item.items] == ["computed"]
        expected_id = DiagnosticCache().update_fast(
            uri, source, [make_diagnostic("computed")]
        )
        assert item.result_id == expected_id

    @pytest.mark.asyncio
    async def test_the_fallback_parses_once_and_a_second_poll_parses_nothing(self):
        server = diagnostics_server()
        server.parser = _parser_spy()
        server.workspace.text_documents = {
            "file:///open.ivy": MagicMock(uri="file:///open.ivy")
        }
        handlers, _ = diagnostics_handlers(server)
        poll = handlers[lsp.WORKSPACE_DIAGNOSTIC]

        (first,) = (
            await poll(lsp.WorkspaceDiagnosticParams(previous_result_ids=[]))
        ).items
        (second,) = (
            await poll(
                lsp.WorkspaceDiagnosticParams(
                    previous_result_ids=[
                        lsp.PreviousResultId(uri=first.uri, value=first.result_id)
                    ]
                )
            )
        ).items

        assert server.parser.parse.call_count == 1
        assert isinstance(second, lsp.WorkspaceUnchangedDocumentDiagnosticReport)

    @pytest.mark.asyncio
    async def test_a_poll_writes_one_record_with_the_count_of_each_way(
        self, caplog, monkeypatch
    ):
        monkeypatch.setattr(publisher, "compute_diagnostics", _ComputeRecorder())
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        server.parser = _parser_spy()
        unchanged_rid = cache.update_fast("file:///unchanged.ivy", "a", [])
        cache.update_fast("file:///cached.ivy", "b", [])
        docs = {
            "file:///unchanged.ivy": MagicMock(uri="file:///unchanged.ivy", source="a"),
            "file:///cached.ivy": MagicMock(uri="file:///cached.ivy", source="b"),
            "file:///fresh.ivy": MagicMock(uri="file:///fresh.ivy", source="c"),
        }
        server.workspace.text_documents = docs
        server.workspace.get_text_document.side_effect = lambda uri: (
            docs.get(uri) or TextDocument(uri)
        )
        # An indexed file that is not open and cannot be read from disk.
        server.indexer = MagicMock()
        server.indexer.get_all_ivy_file_paths.return_value = ["/nonexistent/gone.ivy"]
        server.indexer.indexed_parse.return_value = None
        handlers, _ = diagnostics_handlers(server)

        with caplog.at_level(logging.DEBUG, logger=publisher.__name__):
            await handlers[lsp.WORKSPACE_DIAGNOSTIC](
                lsp.WorkspaceDiagnosticParams(
                    previous_result_ids=[
                        lsp.PreviousResultId(
                            uri="file:///unchanged.ivy", value=unchanged_rid
                        )
                    ]
                )
            )

        ((_message, data),) = _records(caplog, "workspace_pull")
        # A record carries the call id of the request it answers, when one is set.
        data.pop("call_id", None)
        assert data == {
            "unchanged": 1,
            "cache": 1,
            "index parse": 0,
            "own parse": 1,
            "no parser": 0,
            "unreadable": 1,
        }
        assert _records(caplog, "pull") == []


# ===========================================================================
# 4. Handler registration options
# ===========================================================================


class TestHandlerRegistrationOptions:
    """Verify registration options match LSP 3.17 spec."""

    def test_text_document_diagnostic_options(self):
        server = diagnostics_server()
        _, options_map = diagnostics_handlers(server)
        opts = options_map.get(lsp.TEXT_DOCUMENT_DIAGNOSTIC)
        assert opts is not None
        assert isinstance(opts, lsp.DiagnosticOptions)
        assert opts.identifier == "ivy"
        assert opts.inter_file_dependencies is True
        assert opts.workspace_diagnostics is True

    def test_workspace_diagnostic_registered(self):
        server = diagnostics_server()
        handlers, _ = diagnostics_handlers(server)
        assert lsp.WORKSPACE_DIAGNOSTIC in handlers


# ===========================================================================
# 5. Push-pull interaction
# ===========================================================================


class TestPushPullInteraction:
    """Verify push handlers populate the cache that pull handlers read."""

    @pytest.mark.asyncio
    async def test_did_open_populates_cache(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)
        did_open = handlers[lsp.TEXT_DOCUMENT_DID_OPEN]

        uri = "file:///test.ivy"
        params = MagicMock()
        params.text_document.uri = uri
        await did_open(params)

        assert cache.get(uri) is not None

    @pytest.mark.asyncio
    async def test_did_open_then_pull_returns_unchanged(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)

        uri = "file:///test.ivy"
        # Trigger did_open to populate cache
        open_params = MagicMock()
        open_params.text_document.uri = uri
        await handlers[lsp.TEXT_DOCUMENT_DID_OPEN](open_params)

        # Get result_id from cache
        entry = cache.get(uri)
        assert entry is not None

        # Pull with matching result_id
        pull_params = lsp.DocumentDiagnosticParams(
            text_document=lsp.TextDocumentIdentifier(uri=uri),
            previous_result_id=entry.result_id,
        )
        result = await handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC](pull_params)
        assert isinstance(result, lsp.RelatedUnchangedDocumentDiagnosticReport)

    def test_did_close_invalidates_cache(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)

        uri = "file:///test.ivy"
        cache.update_fast(uri, "src", [])
        assert cache.get(uri) is not None

        params = MagicMock()
        params.text_document.uri = uri
        handlers[lsp.TEXT_DOCUMENT_DID_CLOSE](params)

        assert cache.get(uri) is None

    @pytest.mark.asyncio
    async def test_did_close_then_pull_returns_fresh(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)

        uri = "file:///test.ivy"
        old_rid = cache.update_fast(uri, "src", [])

        # Close invalidates cache
        close_params = MagicMock()
        close_params.text_document.uri = uri
        handlers[lsp.TEXT_DOCUMENT_DID_CLOSE](close_params)

        # Pull with old result_id should get fresh (not unchanged)
        pull_params = lsp.DocumentDiagnosticParams(
            text_document=lsp.TextDocumentIdentifier(uri=uri),
            previous_result_id=old_rid,
        )
        result = await handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC](pull_params)
        assert isinstance(result, lsp.RelatedFullDocumentDiagnosticReport)

    def test_cache_result_id_changes_after_source_update(self):
        cache = DiagnosticCache()
        rid1 = cache.update_fast("file:///a.ivy", "v1", [])
        rid2 = cache.update_fast("file:///a.ivy", "v2", [])
        assert rid1 != rid2

    def test_deep_update_changes_result_id(self):
        cache = DiagnosticCache()
        rid1 = cache.update_fast("file:///a.ivy", "src", [])
        rid2 = cache.update_deep("file:///a.ivy", [make_diagnostic("deep")])
        assert rid1 != rid2

    @pytest.mark.asyncio
    async def test_pull_after_deep_update_returns_full(self):
        cache = DiagnosticCache()
        server = diagnostics_server(cache=cache)
        handlers, _ = diagnostics_handlers(server)

        uri = "file:///test.ivy"
        source = "#lang ivy1.7\ntype cid\n"
        server.workspace.get_text_document.return_value.source = source
        fast_rid = cache.update_fast(uri, source, [])
        cache.update_deep(uri, [make_diagnostic("deep")])

        # Pull with old fast result_id should get full (result_id changed)
        params = lsp.DocumentDiagnosticParams(
            text_document=lsp.TextDocumentIdentifier(uri=uri),
            previous_result_id=fast_rid,
        )
        result = await handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC](params)
        assert isinstance(result, lsp.RelatedFullDocumentDiagnosticReport)


# ===========================================================================
# 6. Edge cases
# ===========================================================================


class TestEdgeCases:
    """Edge cases, error handling, and boundary conditions."""

    def test_empty_source_produces_result_id(self):
        cache = DiagnosticCache()
        rid = cache.update_fast("file:///empty.ivy", "", [])
        assert isinstance(rid, str)
        assert len(rid) > 0

    def test_multiple_uris_independent(self):
        cache = DiagnosticCache()
        diags_a = [make_diagnostic("a")]
        diags_b = [make_diagnostic("b")]
        cache.update_fast("file:///a.ivy", "src_a", diags_a)
        cache.update_fast("file:///b.ivy", "src_b", diags_b)
        assert cache.get("file:///a.ivy").diagnostics[0].message == "a"
        assert cache.get("file:///b.ivy").diagnostics[0].message == "b"

    def test_invalidate_one_uri_preserves_others(self):
        cache = DiagnosticCache()
        cache.update_fast("file:///a.ivy", "src", [])
        cache.update_fast("file:///b.ivy", "src", [])
        cache.invalidate("file:///a.ivy")
        assert cache.get("file:///a.ivy") is None
        assert cache.get("file:///b.ivy") is not None

    def test_update_deep_without_prior_fast_returns_none(self):
        cache = DiagnosticCache()
        assert cache.update_deep("file:///new.ivy", [make_diagnostic("d")]) is None

    def test_empty_deep_list_behavior(self):
        """Empty deep list is falsy, so get_merged won't extend merged list.

        The result_id still moves: a deep check that found nothing is not the
        same entry as one with no deep check stored.
        """
        cache = DiagnosticCache()
        fast_rid = cache.update_fast("file:///a.ivy", "src", [make_diagnostic("fast")])
        cache.update_deep("file:///a.ivy", [])
        entry = cache.get("file:///a.ivy")
        assert entry.result_id != fast_rid
        result = cache.get_merged("file:///a.ivy")
        _, merged = result
        assert len(merged) == 1  # Only fast, empty deep not extended

    def test_concurrent_update_fast_and_get_merged(self):
        cache = DiagnosticCache()
        errors = []

        def writer():
            try:
                for i in range(100):
                    cache.update_fast(
                        "file:///shared.ivy", f"src{i}", [make_diagnostic(f"d{i}")]
                    )
            except Exception as e:
                errors.append(e)

        def reader():
            try:
                for _ in range(100):
                    result = cache.get_merged("file:///shared.ivy")
                    if result is not None:
                        rid, diags = result
                        assert isinstance(diags, list)
            except Exception as e:
                errors.append(e)

        t_write = threading.Thread(target=writer)
        t_read = threading.Thread(target=reader)
        t_write.start()
        t_read.start()
        t_write.join()
        t_read.join()
        assert errors == []

    @pytest.mark.asyncio
    async def test_pull_handler_with_parser_none_and_indexer_none(self):
        server = diagnostics_server()
        server.parser = None
        server.indexer = None
        handlers, _ = diagnostics_handlers(server)
        handler = handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC]

        params = lsp.DocumentDiagnosticParams(
            text_document=lsp.TextDocumentIdentifier(uri="file:///test.ivy"),
        )
        result = await handler(params)
        assert isinstance(result, lsp.RelatedFullDocumentDiagnosticReport)
        assert isinstance(result.items, list)


# ---------------------------------------------------------------------------
# A store that changes an entry asks a pull client to pull again
# ---------------------------------------------------------------------------


class TestAStoreAsksForANewPull:
    """``store_and_ask_for_pull`` stores, and asks only when the entry's id changed."""

    URI = "file:///test.ivy"
    SOURCE = "#lang ivy1.7\ntype cid\n"

    def test_a_first_store_changes_the_entry_and_asks_once(self):
        server = diagnostics_server()

        changed = publisher.store_and_ask_for_pull(
            server, self.URI, self.SOURCE, fast=[make_diagnostic("f")]
        )

        assert changed is True
        server.ask_for_new_pull.assert_called_once_with()
        entry = server.diagnostic_cache.get(self.URI)
        assert [d.message for d in entry.diagnostics] == ["f"]

    def test_the_same_text_with_equal_diagnostics_asks_none(self):
        server = diagnostics_server()
        server.diagnostic_cache.update_fast(
            self.URI, self.SOURCE, [make_diagnostic("f")]
        )

        changed = publisher.store_and_ask_for_pull(
            server, self.URI, self.SOURCE, fast=[make_diagnostic("f")]
        )

        assert changed is False
        server.ask_for_new_pull.assert_not_called()

    def test_both_halves_store_and_ask_once(self):
        server = diagnostics_server()

        changed = publisher.store_and_ask_for_pull(
            server,
            self.URI,
            self.SOURCE,
            fast=[make_diagnostic("f")],
            deep=[make_diagnostic("d")],
        )

        assert changed is True
        server.ask_for_new_pull.assert_called_once_with()
        _rid, merged = server.diagnostic_cache.get_merged(self.URI)
        assert [d.message for d in merged] == ["f", "d"]

    def test_an_empty_deep_list_over_no_deep_check_asks(self):
        server = diagnostics_server()
        server.diagnostic_cache.update_fast(self.URI, self.SOURCE, [])

        changed = publisher.store_and_ask_for_pull(
            server, self.URI, self.SOURCE, deep=[]
        )

        assert changed is True
        server.ask_for_new_pull.assert_called_once_with()

    def test_a_deep_list_with_no_entry_stores_nothing_and_asks_none(self):
        server = diagnostics_server()

        changed = publisher.store_and_ask_for_pull(
            server, self.URI, self.SOURCE, deep=[make_diagnostic("d")]
        )

        assert changed is False
        assert server.diagnostic_cache.get(self.URI) is None
        server.ask_for_new_pull.assert_not_called()


class TestWhichStoresAskForANewPull:
    """Document events ask a pull client to pull again; its own pulls never do."""

    URI = "file:///test.ivy"
    SOURCE = "#lang ivy1.7\ntype cid\n"

    def _server(self):
        server = diagnostics_server()
        server.workspace.get_text_document.return_value.source = self.SOURCE
        return server

    @staticmethod
    def _event(handlers, method, uri=URI):
        params = MagicMock()
        params.text_document.uri = uri
        return handlers[method](params)

    @pytest.mark.asyncio
    async def test_an_open_that_stores_a_new_entry_asks_once(self):
        server = self._server()
        handlers, _ = diagnostics_handlers(server)

        await self._event(handlers, lsp.TEXT_DOCUMENT_DID_OPEN)

        assert server.diagnostic_cache.get(self.URI) is not None
        server.ask_for_new_pull.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_an_open_that_keeps_the_entry_asks_none(self, monkeypatch):
        monkeypatch.setattr(
            publisher, "compute_diagnostics", lambda *a, **k: [make_diagnostic("same")]
        )
        server = self._server()
        server.diagnostic_cache.update_fast(
            self.URI, self.SOURCE, [make_diagnostic("same")]
        )
        handlers, _ = diagnostics_handlers(server)

        await self._event(handlers, lsp.TEXT_DOCUMENT_DID_OPEN)

        server.text_document_publish_diagnostics.assert_called_once()
        server.ask_for_new_pull.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_changes_immediate_store_asks_none(self):
        server = self._server()
        handlers, _ = diagnostics_handlers(server)

        await self._event(handlers, lsp.TEXT_DOCUMENT_DID_CHANGE)

        assert server.diagnostic_cache.get(self.URI) is not None
        server.ask_for_new_pull.assert_not_called()
        # The change job is another test's: the close cancels it.
        self._event(handlers, lsp.TEXT_DOCUMENT_DID_CLOSE)

    @pytest.mark.asyncio
    async def test_the_change_jobs_store_asks_when_it_changes_the_entry(
        self, monkeypatch
    ):
        monkeypatch.setattr(
            publisher, "compute_diagnostics", lambda *a, **k: [make_diagnostic("full")]
        )
        server = self._server()
        handlers, _ = diagnostics_handlers(server)

        await self._event(handlers, lsp.TEXT_DOCUMENT_DID_CHANGE)
        server.ask_for_new_pull.assert_not_called()
        await asyncio.sleep(get_config().debounce_delay + 0.3)

        entry = server.diagnostic_cache.get(self.URI)
        assert [d.message for d in entry.diagnostics] == ["full"]
        server.ask_for_new_pull.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_a_documents_pull_stores_and_asks_none(self):
        server = self._server()
        handlers, _ = diagnostics_handlers(server)

        await handlers[lsp.TEXT_DOCUMENT_DIAGNOSTIC](
            lsp.DocumentDiagnosticParams(
                text_document=lsp.TextDocumentIdentifier(uri=self.URI)
            )
        )

        assert server.diagnostic_cache.get(self.URI) is not None
        server.ask_for_new_pull.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_workspace_pull_stores_and_asks_none(self, tmp_path):
        ivy_file = tmp_path / "unopened.ivy"
        ivy_file.write_text("#lang ivy1.7\ntype t\n")
        server = diagnostics_server()
        server.workspace.get_text_document.side_effect = TextDocument
        server.indexer = MagicMock()
        server.indexer.get_all_ivy_file_paths.return_value = [str(ivy_file)]
        server.indexer.indexed_parse.return_value = None
        handlers, _ = diagnostics_handlers(server)

        await handlers[lsp.WORKSPACE_DIAGNOSTIC](
            lsp.WorkspaceDiagnosticParams(previous_result_ids=[])
        )

        assert server.diagnostic_cache.get(f"file://{ivy_file}") is not None
        server.ask_for_new_pull.assert_not_called()


# ---------------------------------------------------------------------------
# Real documents and files
# ---------------------------------------------------------------------------


@pytest.fixture
def editor(tmp_path):
    """An editor on the test ``m.ivy``, which includes the broken ``low.ivy``."""
    folder = tmp_path.resolve()
    (folder / "low.ivy").write_text("#lang ivy1.7\nrelation r\nrelation = q\n")
    (folder / "m.ivy").write_text("#lang ivy1.7\ninclude low\naction go\nexport go\n")
    with IncludeEditor(folder) as made:
        yield made


@EACH_WAY_TO_SPOIL_A_FILE
@pytest.mark.asyncio
async def test_a_pull_of_a_closed_file_that_cannot_be_read_is_answered(spoil, editor):
    spoil(editor.folder / "low.ivy")
    assert await editor.pull("low.ivy") == []


@EACH_WAY_TO_SPOIL_A_FILE
@pytest.mark.asyncio
async def test_a_file_that_cannot_be_read_costs_a_workspace_pull_no_answer(
    spoil, editor
):
    spoil(editor.folder / "low.ivy")
    assert list(await editor.pull_workspace()) == [editor.uri("m.ivy")]


@pytest.mark.asyncio
async def test_an_unchanged_open_pushes_what_ivy_said_as_a_pull_answers(editor):
    path = editor.folder / "low.ivy"
    path.write_text("#lang ivy1.7\ntype t\n")
    await editor.open("low.ivy")
    await editor.close("low.ivy")
    said = f"{path}: line 2: error: only Ivy sees this"
    editor.ivy.reply = ProcessRun(False, [said], "failed", 1.0, False)
    await editor.verify("low.ivy")
    await editor.open("low.ivy")
    assert editor.lists("low.ivy")[-1] == [(2, "only Ivy sees this")]
    assert await editor.pull("low.ivy") == editor.lists("low.ivy")[-1]


@pytest.mark.asyncio
async def test_a_workspace_pull_gives_what_open_documents_report_in_a_closed_file(
    editor,
):
    """A client that pulls gets no push, and the file read alone has no such error."""
    low = editor.uri("low.ivy")
    for name, text in {
        "lib.ivy": "module q(t) = { relation r(X:t) }\n",
        "low.ivy": "type a\ninstance i : q(a,a)\n",
        "m.ivy": "include lib\ninclude low\naction go\nexport go\n",
    }.items():
        (editor.folder / name).write_text("#lang ivy1.7\n" + text)
    await editor.reindex()
    assert (await editor.pull_workspace())[low] == []

    await editor.open("m.ivy")
    reported = editor.reported_in("low.ivy")
    assert reported != []
    assert await editor.poll_workspace() == {low: reported}
    assert await editor.poll_workspace() == {}

    await editor.close("m.ivy")
    assert (await editor.poll_workspace())[low] == []


@pytest.mark.asyncio
async def test_an_error_that_the_closed_files_own_list_holds_is_given_once(editor):
    await editor.open("m.ivy")
    given = await editor.pull_workspace()
    assert given[editor.uri("low.ivy")] == editor.reported_in("low.ivy") != []

    await editor.open("low.ivy")
    await editor.edit("low.ivy", "#lang ivy1.7\n")
    assert (await editor.pull_workspace())[editor.uri("low.ivy")] == []


@pytest.mark.asyncio
async def test_a_workspace_pull_lists_a_file_no_test_includes_while_it_has_an_error(
    editor,
):
    """A pull leaves out a file no test reads, but not an error a document shows."""
    low = editor.uri("low.ivy")
    (editor.folder / "m.ivy").write_text("#lang ivy1.7\ninclude low\n")
    await editor.reindex()
    assert low not in await editor.pull_workspace()

    await editor.open("m.ivy")
    assert (await editor.poll_workspace())[low] == editor.reported_in("low.ivy") != []
    assert await editor.poll_workspace() == {}

    (editor.folder / "low.ivy").write_text("#lang ivy1.7\n")
    await editor.close("m.ivy")
    assert (await editor.poll_workspace())[low] == []
    assert await editor.poll_workspace() == {}


@pytest.mark.asyncio
async def test_a_first_workspace_pull_gives_what_an_open_document_reports(editor):
    for name, text in {
        "lib.ivy": "module q(t) = { relation r(X:t) }\n",
        "low.ivy": "type a\ninstance i : q(a,a)\n",
        "m.ivy": "include lib\ninclude low\naction go\nexport go\n",
    }.items():
        (editor.folder / name).write_text("#lang ivy1.7\n" + text)
    await editor.reindex()
    await editor.open("m.ivy")
    given = await editor.pull_workspace()
    assert given[editor.uri("low.ivy")] == editor.reported_in("low.ivy") != []


@pytest.mark.asyncio
async def test_a_workspace_pull_says_that_a_closed_file_is_not_text(editor):
    (editor.folder / "low.ivy").write_bytes(b"#lang ivy1.7\n# caf\xe9\n")
    await editor.open("m.ivy")
    given = await editor.pull_workspace()
    assert given[editor.uri("low.ivy")] == editor.lists("low.ivy")[-1] != []


@pytest.mark.asyncio
async def test_a_list_given_at_the_real_address_goes_when_the_link_is_opened(tmp_path):
    folder, link = tmp_path.resolve() / "there", tmp_path.resolve() / "link"
    folder.mkdir()
    link.symlink_to(folder)
    (folder / "low.ivy").write_text("#lang ivy1.7\nrelation r\nrelation = q\n")
    (folder / "m.ivy").write_text("#lang ivy1.7\ninclude low\naction go\nexport go\n")
    with IncludeEditor(link, folder) as editor:
        real = (folder / "low.ivy").as_uri()
        assert (await editor.pull_workspace())[real] != []
        await editor.open("low.ivy")
        assert (await editor.poll_workspace())[real] == []
