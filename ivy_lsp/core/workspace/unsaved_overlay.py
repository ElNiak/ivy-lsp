"""In-memory dirty layer tracking file mutations during an LSP session.

Tracks modified files with fast Tier 2/3 indexing so that overlay entries
are available within milliseconds of a ``didChange`` notification.  The
overlay sits in front of the persistent workspace index: queries check it
first, and ``None`` means "fall through to the cached index".

Thread-safe: all mutation methods acquire ``_lock``.  Read methods return
snapshots for eventual consistency.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from ivy_lsp.core.analysis.test_scope import ExportImportInfo
from ivy_lsp.core.parsing.symbols import IvySymbol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class UnsavedDocument:
    """Entry for a modified file in the overlay."""

    symbols: List[IvySymbol] = field(default_factory=list)
    includes: List[str] = field(default_factory=list)
    exports: Optional[ExportImportInfo] = None
    completeness: str = "partial"  # "complete" | "partial"
    dirty_since: float = 0.0  # time.time() when changed


# ---------------------------------------------------------------------------
# UnsavedOverlay
# ---------------------------------------------------------------------------


class UnsavedOverlay:
    """In-memory dirty layer tracking file mutations during a session.

    Thread-safe: all mutation methods acquire ``_lock``.  Read methods
    return snapshots for eventual consistency.
    """

    def __init__(self) -> None:
        """Initialize empty overlay state."""
        self._modified_files: Dict[str, UnsavedDocument] = {}
        self._lock = threading.Lock()

    # -- Mutation methods (acquire lock) ------------------------------------

    def notify_file_change(self, path: str, content: str) -> None:
        """Handle file modification.  Fast-indexes content immediately.

        Extracts symbols, includes, and exports outside the lock, then
        stores the resulting ``UnsavedDocument`` under the lock.
        """
        entry = self._fast_index(path, content)

        with self._lock:
            self._modified_files[path] = entry

        logger.debug(
            "overlay: file_change %s  symbols=%d includes=%d completeness=%s",
            path,
            len(entry.symbols),
            len(entry.includes),
            entry.completeness,
        )

    def clear(self) -> None:
        """Reset all overlay state."""
        with self._lock:
            self._modified_files.clear()

        logger.debug("overlay: cleared")

    # -- Read methods (return snapshots) ------------------------------------

    def get_effective_symbols(self, path: str) -> Optional[List[IvySymbol]]:
        """Return overlay symbols for *path*, or ``None`` to fall through."""
        entry = self._modified_files.get(path)
        if entry is not None:
            return list(entry.symbols)
        return None

    def get_effective_includes(self, path: str) -> Optional[List[str]]:
        """Return overlay includes for *path*, or ``None`` to fall through."""
        entry = self._modified_files.get(path)
        if entry is not None:
            return list(entry.includes)
        return None

    def get_effective_exports(self, path: str) -> Optional[ExportImportInfo]:
        """Return overlay export/import info for *path*, or ``None``."""
        entry = self._modified_files.get(path)
        if entry is not None:
            return entry.exports
        return None

    def unsaved_paths(self) -> Set[str]:
        """Return all files with overlay entries."""
        return set(self._modified_files.keys())

    # -- Internal -----------------------------------------------------------

    @staticmethod
    def _fast_index(path: str, content: str) -> UnsavedDocument:
        """Extract symbols, includes, and exports using Tier 2/3 only.

        Runs *outside* the lock so that extraction does not block
        concurrent readers.
        """
        from ivy_lsp.core.analysis.light_mode_extractor import (
            extract_exports_imports_light,
        )
        from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

        now = time.time()

        # Use Tier 2/3 only (skip parser to keep latency low).
        extractor = TieredExtractor(parser_timeout=0.0, skip_tier1=True)

        try:
            result = extractor.extract(source=content, filepath=path)
            symbols = result.symbols
            includes = result.includes
            completeness = "partial"
        except Exception:
            logger.debug(
                "overlay: fast-index extraction failed for %s", path, exc_info=True
            )
            symbols = []
            includes = []
            completeness = "partial"

        try:
            exports = extract_exports_imports_light(content, path)
        except Exception:
            logger.debug(
                "overlay: fast-index export extraction failed for %s",
                path,
                exc_info=True,
            )
            exports = ExportImportInfo(file=path)

        return UnsavedDocument(
            symbols=symbols,
            includes=includes,
            exports=exports,
            completeness=completeness,
            dirty_since=now,
        )
