"""In-memory dirty layer tracking file mutations during an LSP session.

Tracks created/modified/deleted files with fast Tier 2/3 indexing so that
overlay entries are available within milliseconds of a ``didChange`` or
``didCreate`` notification.  The overlay sits in front of the persistent
workspace index: queries check it first, and ``None`` means "fall through
to the cached index".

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
class OverlayEntry:
    """Entry for a created or modified file in the overlay."""

    symbols: List[IvySymbol] = field(default_factory=list)
    includes: List[str] = field(default_factory=list)
    exports: Optional[ExportImportInfo] = None
    completeness: str = "partial"  # "complete" | "partial"
    dirty_since: float = 0.0  # time.time() when changed


# ---------------------------------------------------------------------------
# SessionOverlay
# ---------------------------------------------------------------------------


class SessionOverlay:
    """In-memory dirty layer tracking file mutations during a session.

    Thread-safe: all mutation methods acquire ``_lock``.  Read methods
    return snapshots for eventual consistency.
    """

    def __init__(self) -> None:
        """Initialize empty overlay state."""
        self._created_files: Dict[str, OverlayEntry] = {}
        self._modified_files: Dict[str, OverlayEntry] = {}
        self._deleted_files: Set[str] = set()
        self._lock = threading.Lock()

    # -- Mutation methods (acquire lock) ------------------------------------

    def notify_file_change(self, path: str, content: str) -> None:
        """Handle file modification.  Fast-indexes content immediately.

        Extracts symbols, includes, and exports outside the lock, then
        stores the resulting ``OverlayEntry`` under the lock.
        """
        entry = self._fast_index(path, content)

        with self._lock:
            # If the file was previously deleted, un-delete it.
            self._deleted_files.discard(path)

            if path in self._created_files:
                # File was created this session -- update the created entry.
                self._created_files[path] = entry
            else:
                self._modified_files[path] = entry

        logger.debug(
            "overlay: file_change %s  symbols=%d includes=%d completeness=%s",
            path,
            len(entry.symbols),
            len(entry.includes),
            entry.completeness,
        )

    def notify_file_create(self, path: str) -> None:
        """Handle file creation.  Creates an empty entry (no content yet).

        The entry will be populated when ``notify_file_change`` is called
        with the file's content (typically from the next ``didChange``).
        """
        entry = OverlayEntry(
            completeness="partial",
            dirty_since=time.time(),
        )

        with self._lock:
            self._deleted_files.discard(path)
            self._created_files[path] = entry
            # Remove from modified if it was there (fresh create supersedes).
            self._modified_files.pop(path, None)

        logger.debug("overlay: file_create %s (empty entry)", path)

    def notify_file_delete(self, path: str) -> None:
        """Handle file deletion."""
        with self._lock:
            self._created_files.pop(path, None)
            self._modified_files.pop(path, None)
            self._deleted_files.add(path)

        logger.debug("overlay: file_delete %s", path)

    def clear(self) -> None:
        """Reset all overlay state."""
        with self._lock:
            self._created_files.clear()
            self._modified_files.clear()
            self._deleted_files.clear()

        logger.debug("overlay: cleared")

    # -- Read methods (return snapshots) ------------------------------------

    def get_effective_symbols(self, path: str) -> Optional[List[IvySymbol]]:
        """Return overlay symbols for *path*, or ``None`` to fall through.

        Deleted files return an empty list (not ``None``) to prevent the
        caller from falling through to a stale cached index entry.
        """
        if path in self._deleted_files:
            return []

        entry = self._created_files.get(path) or self._modified_files.get(path)
        if entry is not None:
            return list(entry.symbols)
        return None

    def get_effective_includes(self, path: str) -> Optional[List[str]]:
        """Return overlay includes for *path*, or ``None`` to fall through.

        Deleted files return an empty list (not ``None``) to prevent the
        caller from falling through to a stale cached index entry.
        """
        if path in self._deleted_files:
            return []

        entry = self._created_files.get(path) or self._modified_files.get(path)
        if entry is not None:
            return list(entry.includes)
        return None

    def get_effective_exports(self, path: str) -> Optional[ExportImportInfo]:
        """Return overlay export/import info for *path*, or ``None``."""
        if path in self._deleted_files:
            return ExportImportInfo(file=path)

        entry = self._created_files.get(path) or self._modified_files.get(path)
        if entry is not None:
            return entry.exports
        return None

    def is_deleted(self, path: str) -> bool:
        """Return ``True`` if *path* is marked as deleted in the overlay."""
        return path in self._deleted_files

    def dirty_files(self) -> Set[str]:
        """Return all files with overlay entries (created + modified)."""
        return set(self._created_files.keys()) | set(self._modified_files.keys())

    # -- Internal -----------------------------------------------------------

    @staticmethod
    def _fast_index(path: str, content: str) -> OverlayEntry:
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

        return OverlayEntry(
            symbols=symbols,
            includes=includes,
            exports=exports,
            completeness=completeness,
            dirty_since=now,
        )
