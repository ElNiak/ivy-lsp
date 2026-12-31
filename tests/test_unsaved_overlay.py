"""Tests for the unsaved overlay: the open documents that hold unsaved text."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.core.workspace.unsaved_overlay import UnsavedOverlay
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.diagnostics.publisher import DiagnosticCache, register
from tests.helpers.spoiled_files import EACH_WAY_TO_SPOIL_A_FILE

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

IVY_CONTENT_WITH_SYMBOLS = """\
#lang ivy1.7

type packet_type = {initial, handshake, retry}

action send_packet(pkt: packet_type) = {
    require pkt ~= retry;
}

relation connected(X: node, Y: node)
"""

IVY_CONTENT_WITH_INCLUDE = """\
#lang ivy1.7

include quic_connection

action foo = {
    require true;
}
"""

#: The file on disk in the document-event tests, and an edit of it.
ON_DISK = "#lang ivy1.7\ntype cid\n"
EDITED = "#lang ivy1.7\ntype cid\ntype pkt\n"


class _Document:
    """A stand-in for the server's open document, which changes in place."""

    def __init__(self, source: str, version: int = 1) -> None:
        self.source = source
        self.version = version

    def edit(self, source: str) -> None:
        """Take *source* as the client's next version."""
        self.source = source
        self.version += 1


@pytest.fixture
def extractions(monkeypatch):
    """Record the path of every no-parser extraction run during the test."""
    seen: list = []
    real_extract = TieredExtractor.extract

    def counting_extract(self, *args, **kwargs):
        seen.append(kwargs.get("filepath"))
        return real_extract(self, *args, **kwargs)

    monkeypatch.setattr(TieredExtractor, "extract", counting_extract)
    return seen


# ---------------------------------------------------------------------------
# UnsavedOverlay — basic operations
# ---------------------------------------------------------------------------


class TestUnsavedOverlayBasic:
    def test_modify_file_with_content_returns_parsed_symbols(self):
        """A changed document reads the symbols of its unsaved text."""
        overlay = UnsavedOverlay()
        overlay.note_change("/tmp/test.ivy", _Document(IVY_CONTENT_WITH_SYMBOLS))

        read = overlay.read("/tmp/test.ivy")
        assert read is not None
        names = {s.name for s in read.symbols}
        assert "packet_type" in names
        assert "send_packet" in names
        assert "connected" in names

    def test_modify_file_with_content_returns_parsed_includes(self):
        """A changed document reads the includes of its unsaved text."""
        overlay = UnsavedOverlay()
        overlay.note_change("/tmp/test.ivy", _Document(IVY_CONTENT_WITH_INCLUDE))

        read = overlay.read("/tmp/test.ivy")
        assert read is not None
        assert "quic_connection" in read.includes

    def test_modify_file_populates_exports(self):
        """A changed document reads the exports and imports of its unsaved text."""
        content = """\
#lang ivy1.7

export quic.send
import tls.handshake
"""
        overlay = UnsavedOverlay()
        overlay.note_change("/tmp/test.ivy", _Document(content))

        read = overlay.read("/tmp/test.ivy")
        assert read is not None
        assert "quic.send" in read.exports.exports
        assert "tls.handshake" in read.exports.imports


# ---------------------------------------------------------------------------
# unsaved_paths
# ---------------------------------------------------------------------------


class TestUnsavedPaths:
    def test_unsaved_paths_returns_every_changed_file(self):
        """unsaved_paths returns every changed file."""
        overlay = UnsavedOverlay()
        overlay.note_change("/tmp/new.ivy", _Document(IVY_CONTENT_WITH_INCLUDE))
        overlay.note_change("/tmp/existing.ivy", _Document(IVY_CONTENT_WITH_SYMBOLS))

        assert overlay.unsaved_paths() == {"/tmp/new.ivy", "/tmp/existing.ivy"}

    def test_unsaved_paths_empty_initially(self):
        overlay = UnsavedOverlay()
        assert overlay.unsaved_paths() == set()


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------


class TestClear:
    def test_clear_resets_all_state(self):
        """Clear forgets every recorded document."""
        overlay = UnsavedOverlay()
        overlay.note_change("/tmp/new.ivy", _Document(IVY_CONTENT_WITH_INCLUDE))
        overlay.note_change("/tmp/mod.ivy", _Document(IVY_CONTENT_WITH_SYMBOLS))

        overlay.clear()

        assert overlay.unsaved_paths() == set()
        assert overlay.read("/tmp/new.ivy") is None
        assert overlay.read("/tmp/mod.ivy") is None


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_unknown_file_returns_none(self):
        """A path that holds no unsaved text reads None (fall through to the index)."""
        overlay = UnsavedOverlay()
        assert overlay.read("/tmp/unknown.ivy") is None

    def test_modify_nonexistent_file_creates_entry(self, tmp_path):
        """A changed document whose file is not on disk is recorded and read."""
        path = str(tmp_path / "brand_new.ivy")
        overlay = UnsavedOverlay()
        overlay.note_change(path, _Document(IVY_CONTENT_WITH_SYMBOLS))

        read = overlay.read(path)
        assert read is not None
        assert len(read.symbols) > 0
        assert path in overlay.unsaved_paths()

    def test_empty_content_returns_empty_symbols(self):
        """Empty unsaved text reads no symbols."""
        overlay = UnsavedOverlay()
        overlay.note_change("/tmp/empty.ivy", _Document(""))

        read = overlay.read("/tmp/empty.ivy")
        assert read is not None
        assert read.symbols == ()


# ---------------------------------------------------------------------------
# Reading on demand
# ---------------------------------------------------------------------------


class TestReadOnDemand:
    def test_a_change_holds_the_document_and_extracts_nothing(self, extractions):
        """A change records the document; its text is read when a query asks."""
        overlay = UnsavedOverlay()
        document = _Document(IVY_CONTENT_WITH_SYMBOLS, version=3)

        overlay.note_change("/tmp/test.ivy", document)
        assert extractions == []

        read = overlay.read("/tmp/test.ivy")
        assert read is not None
        assert read.version == 3
        assert read.text == IVY_CONTENT_WITH_SYMBOLS
        assert extractions == ["/tmp/test.ivy"]

    def test_a_read_extracts_once_per_version(self, extractions):
        overlay = UnsavedOverlay()
        overlay.note_change("/tmp/test.ivy", _Document(IVY_CONTENT_WITH_SYMBOLS))

        first = overlay.read("/tmp/test.ivy")
        second = overlay.read("/tmp/test.ivy")

        assert second is first
        assert len(extractions) == 1

    def test_a_newer_version_is_read_again(self, extractions):
        """The client's latest text wins: a newer version is read and extracted."""
        overlay = UnsavedOverlay()
        document = _Document(IVY_CONTENT_WITH_SYMBOLS)
        overlay.note_change("/tmp/test.ivy", document)
        overlay.read("/tmp/test.ivy")

        document.edit(IVY_CONTENT_WITH_INCLUDE)
        read = overlay.read("/tmp/test.ivy")

        assert read is not None
        assert read.version == 2
        assert "quic_connection" in read.includes
        assert len(extractions) == 2

    def test_a_new_document_object_replaces_the_old(self):
        """A document opened again is read from its new object."""
        overlay = UnsavedOverlay()
        overlay.note_change("/tmp/test.ivy", _Document(IVY_CONTENT_WITH_SYMBOLS))
        overlay.note_change("/tmp/test.ivy", _Document(IVY_CONTENT_WITH_INCLUDE))

        read = overlay.read("/tmp/test.ivy")
        assert read is not None
        assert read.text == IVY_CONTENT_WITH_INCLUDE

    def test_a_dropped_document_reads_none(self):
        overlay = UnsavedOverlay()
        overlay.note_change("/tmp/test.ivy", _Document(IVY_CONTENT_WITH_SYMBOLS))

        overlay.drop("/tmp/test.ivy")

        assert overlay.read("/tmp/test.ivy") is None
        assert overlay.unsaved_paths() == set()


# ---------------------------------------------------------------------------
# A forced tier
# ---------------------------------------------------------------------------


class TestTheForcedTier:
    """The overlay reads by the no-parser tiers whatever tier is forced."""

    @pytest.mark.parametrize("forced", ["1", "2", "3"])
    def test_a_forced_tier_does_not_reach_the_overlay(
        self, monkeypatch, tmp_path, forced
    ):
        """A forced 2 or 3 would clear ``parser_unavailable``.

        A 1 can only show that the parser stays out of the overlay's reading.
        """
        readings: list = []
        real_extract = TieredExtractor.extract

        def recording_extract(self, *args, **kwargs):
            result = real_extract(self, *args, **kwargs)
            readings.append((result.tier_used, result.parser_unavailable))
            return result

        monkeypatch.setattr(TieredExtractor, "extract", recording_extract)
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(tmp_path))
        monkeypatch.setenv("IVY_LSP_FORCE_TIER", forced)
        reset_config()

        overlay = UnsavedOverlay()
        overlay.note_change("/tmp/test.ivy", _Document(EDITED))
        assert overlay.read("/tmp/test.ivy") is not None
        assert readings == [(2, True)]


# ---------------------------------------------------------------------------
# Opening a document
# ---------------------------------------------------------------------------


class TestOpeningADocument:
    def test_an_open_equal_to_the_file_on_disk_records_nothing(self, tmp_path):
        path = tmp_path / "doc.ivy"
        path.write_text(ON_DISK)
        overlay = UnsavedOverlay()

        overlay.note_open(str(path), _Document(ON_DISK))

        assert overlay.unsaved_paths() == set()

    def test_an_open_that_differs_from_disk_is_recorded(self, tmp_path):
        path = tmp_path / "doc.ivy"
        path.write_text(ON_DISK)
        overlay = UnsavedOverlay()

        overlay.note_open(str(path), _Document(EDITED))

        assert overlay.unsaved_paths() == {str(path)}

    @EACH_WAY_TO_SPOIL_A_FILE
    def test_an_open_of_a_file_that_cannot_be_read_is_recorded(self, spoil, tmp_path):
        path = tmp_path / "doc.ivy"
        path.write_text(ON_DISK)
        spoil(path)
        overlay = UnsavedOverlay()

        overlay.note_open(str(path), _Document(ON_DISK))

        assert overlay.unsaved_paths() == {str(path)}


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------


class TestThreadSafety:
    def test_concurrent_modifications_dont_crash(self):
        """Concurrent changes and reads from several threads don't crash."""
        overlay = UnsavedOverlay()
        errors: list = []
        barrier = threading.Barrier(4)

        def writer(idx: int) -> None:
            try:
                barrier.wait(timeout=5)
                for i in range(50):
                    path = f"/tmp/file_{idx}_{i}.ivy"
                    document = _Document(f"type t{idx}_{i} = {{a, b}}\n")
                    overlay.note_change(path, document)
                    document.edit(f"type u{idx}_{i} = {{a, b}}\n")
                    if i % 3 == 0:
                        overlay.drop(path)
            except Exception as exc:
                errors.append(exc)

        def reader() -> None:
            try:
                barrier.wait(timeout=5)
                for _ in range(100):
                    for path in list(overlay.unsaved_paths())[:5]:
                        overlay.read(path)
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=writer, args=(0,)),
            threading.Thread(target=writer, args=(1,)),
            threading.Thread(target=writer, args=(2,)),
            threading.Thread(target=reader),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert errors == [], f"Thread errors: {errors}"

    def test_clear_during_writes(self):
        """Clear during concurrent changes doesn't crash."""
        overlay = UnsavedOverlay()
        errors: list = []
        stop = threading.Event()

        def writer() -> None:
            try:
                i = 0
                while not stop.is_set():
                    overlay.note_change(
                        f"/tmp/file_{i}.ivy", _Document(f"type t{i} = {{a}}\n")
                    )
                    i += 1
            except Exception as exc:
                errors.append(exc)

        def clearer() -> None:
            try:
                for _ in range(10):
                    overlay.clear()
                    time.sleep(0.001)
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=clearer)
        t1.start()
        t2.start()
        t2.join(timeout=10)
        stop.set()
        t1.join(timeout=10)

        assert errors == [], f"Thread errors: {errors}"


# ---------------------------------------------------------------------------
# The document events that write the overlay
# ---------------------------------------------------------------------------


def _document_events(document: _Document):
    """Register the publisher's handlers on a server holding a real overlay.

    Returns:
        The handlers by LSP method, and the server's unsaved overlay.
    """
    server = MagicMock()
    server.parser = None
    server.indexer = None
    server.semantic_model = None
    server.analysis_pipeline = None
    server.initializing = False
    server.diagnostic_cache = DiagnosticCache()
    server.workspace.get_text_document.return_value = document
    server.workspace.text_documents = {}
    overlay = UnsavedOverlay()
    server.workspace_context = SimpleNamespace(unsaved_overlay=overlay)
    handlers: dict = {}

    def feature(*registration):
        def decorator(fn):
            handlers[registration[0]] = fn
            return fn

        return decorator

    server.feature = feature
    register(server)
    return handlers, overlay


def _on_disk(tmp_path: Path) -> tuple[str, str]:
    """Write ``ON_DISK`` to a file and return its path and URI."""
    path = tmp_path / "doc.ivy"
    path.write_text(ON_DISK)
    return str(path), path.as_uri()


def _params(uri: str) -> MagicMock:
    params = MagicMock()
    params.text_document.uri = uri
    return params


class TestTheDocumentEvents:
    async def test_a_save_drops_the_document(self, tmp_path):
        path, uri = _on_disk(tmp_path)
        handlers, overlay = _document_events(_Document(EDITED, version=2))
        await handlers[lsp.TEXT_DOCUMENT_DID_CHANGE](_params(uri))
        assert overlay.unsaved_paths() == {path}

        await handlers[lsp.TEXT_DOCUMENT_DID_SAVE](_params(uri))

        assert overlay.unsaved_paths() == set()
        handlers[lsp.TEXT_DOCUMENT_DID_CLOSE](_params(uri))

    async def test_a_close_drops_the_document(self, tmp_path):
        path, uri = _on_disk(tmp_path)
        handlers, overlay = _document_events(_Document(EDITED, version=2))
        await handlers[lsp.TEXT_DOCUMENT_DID_CHANGE](_params(uri))
        assert overlay.unsaved_paths() == {path}

        handlers[lsp.TEXT_DOCUMENT_DID_CLOSE](_params(uri))

        assert overlay.unsaved_paths() == set()

    async def test_a_change_runs_no_extraction(self, tmp_path, extractions):
        path, uri = _on_disk(tmp_path)
        handlers, overlay = _document_events(_Document(EDITED, version=2))

        await handlers[lsp.TEXT_DOCUMENT_DID_CHANGE](_params(uri))

        assert overlay.unsaved_paths() == {path}
        assert extractions == []
        handlers[lsp.TEXT_DOCUMENT_DID_CLOSE](_params(uri))

    async def test_an_open_equal_to_the_file_on_disk_records_nothing(self, tmp_path):
        _, uri = _on_disk(tmp_path)
        handlers, overlay = _document_events(_Document(ON_DISK))

        await handlers[lsp.TEXT_DOCUMENT_DID_OPEN](_params(uri))

        assert overlay.unsaved_paths() == set()
        handlers[lsp.TEXT_DOCUMENT_DID_CLOSE](_params(uri))

    async def test_an_open_that_differs_from_disk_is_recorded(self, tmp_path):
        path, uri = _on_disk(tmp_path)
        handlers, overlay = _document_events(_Document(EDITED))

        await handlers[lsp.TEXT_DOCUMENT_DID_OPEN](_params(uri))

        assert overlay.unsaved_paths() == {path}
        handlers[lsp.TEXT_DOCUMENT_DID_CLOSE](_params(uri))
