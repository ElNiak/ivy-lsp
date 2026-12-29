"""The unsaved overlay: the open documents that hold unsaved text.

A document holds unsaved text from the client's change until the document is
saved or closed. The overlay records such a document by its path, together with
the server's own open document, which the server updates in place on every
change. Recording reads and extracts nothing: :meth:`UnsavedOverlay.read` reads
the client's current text when a query first asks, and extracts its symbols,
includes and exports with the no-parser tiers, once per version.

Thread-safe: queries may come from worker threads while the event loop records
changes. The bookkeeping is guarded by one lock; extraction runs outside it.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, Optional, Protocol, Set, Tuple

from ivy_lsp.core.analysis.test_scope import ExportImportInfo
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.infra.observability import get_logger

logger = get_logger(__name__)


class OpenDocument(Protocol):
    """What the overlay reads of the server's open document."""

    @property
    def source(self) -> str:
        """The document's text as the client holds it now."""
        ...

    @property
    def version(self) -> Optional[int]:
        """The client's version of that text."""
        ...


@dataclass(frozen=True)
class UnsavedDocument:
    """What one document's unsaved text declares, read at one version.

    Attributes:
        path: The document's file path.
        text: The unsaved text.
        version: The client's version of that text.
        symbols: Its symbols, from the no-parser tiers.
        includes: The modules it includes.
        exports: Its exports and imports.
    """

    path: str
    text: str
    version: Optional[int]
    symbols: Tuple[IvySymbol, ...]
    includes: Tuple[str, ...]
    exports: ExportImportInfo


@dataclass
class _Held:
    """One recorded document and its last read, if any."""

    document: OpenDocument
    last_read: Optional[UnsavedDocument] = None


class UnsavedOverlay:
    """The engine's record of the open documents that hold unsaved text."""

    def __init__(self) -> None:
        """Start with no document recorded."""
        self._held: Dict[str, _Held] = {}
        self._guard = threading.Lock()

    def note_change(self, path: str, document: OpenDocument) -> None:
        """Record that *document*, open at *path*, holds unsaved text.

        Nothing is read or extracted here: :meth:`read` does that when a
        query first asks.

        Args:
            path: The document's file path.
            document: The server's open document for *path*.
        """
        with self._guard:
            held = self._held.get(path)
            if held is None or held.document is not document:
                self._held[path] = _Held(document)
        logger.debug(
            "unsaved overlay: %s holds unsaved text (version %s)",
            path,
            document.version,
        )

    def note_open(self, path: str, document: OpenDocument) -> None:
        """Record an opened document, but only when its text differs from disk.

        A document whose file cannot be read is recorded: its text is all the
        engine has.

        Args:
            path: The document's file path.
            document: The server's open document for *path*.
        """
        try:
            with open(path) as f:
                on_disk: Optional[str] = f.read()
        except (OSError, UnicodeDecodeError):
            on_disk = None
        if on_disk is not None and document.source == on_disk:
            return
        self.note_change(path, document)

    def drop(self, path: str) -> None:
        """Forget *path*: its document was saved or closed.

        Args:
            path: The document's file path.
        """
        with self._guard:
            self._held.pop(path, None)

    def read(self, path: str) -> Optional[UnsavedDocument]:
        """Return what *path*'s unsaved text declares, or None when it holds none.

        The client's version is read before its text, and the extraction is
        kept per version: a second read at the same version reuses it, and a
        newer version is read and extracted again.

        Args:
            path: The document's file path.

        Returns:
            The unsaved text with its version, symbols, includes and exports,
            or None when *path* holds no unsaved text.
        """
        with self._guard:
            held = self._held.get(path)
            if held is None:
                return None
            document, last_read = held.document, held.last_read
        version = document.version
        if last_read is not None and last_read.version == version:
            return last_read
        fresh = _extract(path, document.source, version)
        with self._guard:
            current = self._held.get(path)
            if current is not None and current.document is document:
                current.last_read = fresh
        return fresh

    def unsaved_paths(self) -> Set[str]:
        """Return the paths of every document that holds unsaved text."""
        with self._guard:
            return set(self._held)

    def clear(self) -> None:
        """Forget every recorded document."""
        with self._guard:
            self._held.clear()
        logger.debug("unsaved overlay: cleared")


def _extract(path: str, text: str, version: Optional[int]) -> UnsavedDocument:
    """Extract symbols, includes and exports from *text* with the no-parser tiers.

    Args:
        path: The document's file path.
        text: The unsaved text.
        version: The client's version of *text*.

    Returns:
        The text's :class:`UnsavedDocument`.
    """
    from ivy_lsp.core.analysis.light_mode_extractor import extract_exports_imports_light
    from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

    extractor = TieredExtractor(parser_timeout=0.0, skip_tier1=True)
    try:
        result = extractor.extract(source=text, filepath=path)
        symbols: Tuple[IvySymbol, ...] = tuple(result.symbols)
        includes: Tuple[str, ...] = tuple(result.includes)
    except Exception:
        logger.debug("unsaved overlay: extraction failed for %s", path, exc_info=True)
        symbols = ()
        includes = ()

    try:
        exports = extract_exports_imports_light(text, path)
    except Exception:
        logger.debug(
            "unsaved overlay: export extraction failed for %s", path, exc_info=True
        )
        exports = ExportImportInfo(file=path)

    return UnsavedDocument(
        path=path,
        text=text,
        version=version,
        symbols=symbols,
        includes=includes,
        exports=exports,
    )
