"""Mtime-based file parse cache with LRU eviction."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any, List, Optional

from ivy_lsp.infra.engine_code import LIVE_FALLBACK, LIVE_OPTIN, PINNED, running_engine
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.hashing import file_sha256

logger = get_logger(__name__)


@dataclass
class CachedFile:
    """Cached parse result for a single file."""

    filepath: str
    mtime: float
    parse_result: Any
    symbols: List[Any]
    includes: List[str] = field(default_factory=list)
    requirements: List[Any] = field(default_factory=list)
    writes: List[Any] = field(default_factory=list)
    export_import_info: Any = None


class FileCache:
    """LRU cache of parsed Ivy file results, keyed by filepath.

    All access to the internal ``_cache`` is guarded by a lock so that
    concurrent threads (init, deep-index daemon, LSP handler) can
    safely read and write without data races.
    """

    def __init__(self, max_size: int = 500) -> None:
        """Initialize an empty LRU cache with the given capacity."""
        self._max_size = max_size
        self._cache: OrderedDict[str, CachedFile] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, filepath: str) -> Optional[CachedFile]:
        """Return cached entry if it exists and mtime still matches.

        Moves the entry to the end of the LRU order on hit.
        Returns None and removes the entry if the file was modified
        or deleted since caching.
        """
        with self._lock:
            entry = self._cache.get(filepath)
            if entry is None:
                return None
            try:
                current_mtime = os.path.getmtime(filepath)
            except OSError:
                self._cache.pop(filepath, None)
                return None
            if current_mtime != entry.mtime:
                self._cache.pop(filepath, None)
                return None
            self._cache.move_to_end(filepath)
            return entry

    def put(
        self,
        filepath: str,
        result: Any,
        symbols: List[Any],
        includes: Optional[List[str]] = None,
        requirements: Optional[List[Any]] = None,
        writes: Optional[List[Any]] = None,
        export_import_info: Any = None,
    ) -> None:
        """Store a parse result with the file's current mtime.

        Evicts the oldest entry if the cache exceeds *max_size*.
        Silently returns if the file cannot be stat'd.
        """
        with self._lock:
            try:
                mtime = os.path.getmtime(filepath)
            except OSError:
                logger.debug("Cannot stat %s; parse result not cached", filepath)
                return
            entry = CachedFile(
                filepath=filepath,
                mtime=mtime,
                parse_result=result,
                symbols=symbols,
                includes=includes or [],
                requirements=requirements or [],
                writes=writes or [],
                export_import_info=export_import_info,
            )
            self._cache[filepath] = entry
            self._cache.move_to_end(filepath)
            while len(self._cache) > self._max_size:
                self._cache.popitem(last=False)

    def invalidate(self, filepath: str) -> None:
        """Remove *filepath* from the cache. No error if absent."""
        with self._lock:
            self._cache.pop(filepath, None)

    def invalidate_dependents(self, filepath: str, include_graph: Any) -> None:
        """Invalidate all files that directly include *filepath*.

        Uses ``include_graph.get_included_by(filepath)`` to discover
        dependents.  The file itself is **not** invalidated.
        """
        dependents = include_graph.get_included_by(filepath)
        with self._lock:
            for dep in dependents:
                self._cache.pop(dep, None)


def _running_commit() -> Optional[str]:
    """Return the commit that names all the engine code running here, or None.

    None when the launcher told this process no commit, or when it runs
    uncommitted engine files, or may: no commit names that code.
    """
    engine = running_engine()
    if engine.mode == PINNED:
        # A snapshot of the commit: the uncommitted files counted do not run.
        return engine.commit
    if engine.mode in (LIVE_OPTIN, LIVE_FALLBACK) and engine.uncommitted == 0:
        return engine.commit
    return None


#: The modules whose code makes the scan's tokens: Ivy's lexer, the Ivy module
#: that reads the language version for it, and the lexer library it runs on.
_LEXER_MODULES = ("ivy.ivy_lexer", "ivy.ivy_utils", "ply.lex")


def _lexer_digest() -> str:
    """Return a digest of the content of the installed lexer's files.

    The package's version would not do: a source checkout of Ivy keeps it while
    its files change. The files are read as they are now: an edit made after this
    process loaded the lexer, and before this call, is taken for the loaded one.

    Raises:
        ImportError: One of the modules has no file to read.
        OSError: A file cannot be read.
    """
    digest = hashlib.sha256()
    for name in _LEXER_MODULES:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise ImportError(f"{name} has no file")
        digest.update(file_sha256(spec.origin).encode())
    return digest.hexdigest()


def _is_utf8(filepath: str) -> bool:
    """Report whether *filepath* can be a key of the database, which takes UTF-8."""
    try:
        filepath.encode()
    except UnicodeEncodeError:
        return False
    return True


class PersistentFileCache:
    """SQLite-backed file cache with in-memory LRU hot layer.

    Data path: ``~/.cache/ivy-lsp/<hash>/index.db``

    Only the workspace scan's rows are stored: they come from the file's own text
    alone. A parse's rows also hold what the included files declare, and an edit of
    one of those would leave them stale unseen, so they stay in memory. A parse
    also removes the file's stored row, and the next start scans the file again.

    A stored row is used only while the file's content, the engine's commit and
    the content of the installed Ivy's lexer are the ones it was stored under.
    When the engine's commit does not name the code that runs, the lexer's files
    cannot be read, or the database cannot be opened, read or written, the
    in-memory layer serves alone, and one warning says why. A file whose path is
    not valid UTF-8 is never stored.
    """

    SCHEMA_VERSION = "2"

    def __init__(
        self,
        workspace_root: str,
        max_memory: int = 500,
        cache_dir: Optional[str] = None,
    ) -> None:
        """Initialize SQLite-backed cache for the given workspace."""
        self._workspace_root = workspace_root
        self._memory = FileCache(max_size=max_memory)
        self._db_path = self._get_db_path(workspace_root, cache_dir)
        self._db_lock = threading.Lock()
        # None while the in-memory layer serves alone; read and set under the lock.
        self._db: Optional[sqlite3.Connection] = None
        # The engine's commit and the lexer's digest; None when either is unknown.
        # The value of the column engine_commit: a row that holds a commit alone,
        # stored before the lexer was named, matches none.
        self._made_by: Optional[str] = None
        # The content digest each miss found, until the scan's rows are put.
        self._missed: dict[str, str] = {}
        commit = _running_commit()
        if commit is None:
            logger.warning(
                "The file cache stays in memory: no engine commit names the code "
                "this server runs, so a stored entry could not be trusted"
            )
            return
        try:
            self._made_by = f"{commit} {_lexer_digest()}"
        except Exception as exc:
            logger.warning(
                "The file cache stays in memory: the files of Ivy's lexer cannot be "
                "read (%s: %s), so a stored entry could not be trusted",
                type(exc).__name__,
                exc,
            )
            return
        try:
            os.makedirs(os.path.dirname(self._db_path), exist_ok=True)
            self._db = sqlite3.connect(self._db_path, check_same_thread=False)
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA journal_mode=WAL")
            self._init_schema(self._db)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self._use_memory_only(exc)

    def _use_memory_only(self, reason: Exception) -> None:
        """Stop using the database, with one warning.

        Call it with the lock held, or from the constructor.
        """
        logger.warning(
            "The file cache at %s is not usable (%s); it stays in memory until the "
            "server restarts",
            self._db_path,
            reason,
        )
        if self._db is not None:
            try:
                self._db.close()
            except sqlite3.Error:
                logger.debug("SQLite close failed", exc_info=True)
            self._db = None

    def _get_db_path(self, workspace_root: str, cache_dir: Optional[str] = None) -> str:
        root = os.path.abspath(workspace_root).encode(errors="surrogatepass")
        h = hashlib.sha256(root).hexdigest()[:16]
        if cache_dir is not None:
            cache_base = os.path.join(cache_dir, h)
        else:
            cache_base = os.path.join(
                os.path.expanduser("~"),
                ".cache",
                "ivy-lsp",
                h,
            )
        return os.path.join(cache_base, "index.db")

    def _init_schema(self, db: sqlite3.Connection) -> None:
        cur = db.cursor()
        cur.execute(
            """CREATE TABLE IF NOT EXISTS cache_meta (
                key TEXT PRIMARY KEY, value TEXT)"""
        )
        row = cur.execute(
            "SELECT value FROM cache_meta WHERE key='schema_version'"
        ).fetchone()
        stored_version = row[0] if row else None
        if stored_version != self.SCHEMA_VERSION:
            # Dropped, not emptied: another version's table has other columns.
            cur.execute("DROP TABLE IF EXISTS file_cache")
            cur.execute(
                "INSERT OR REPLACE INTO cache_meta (key, value) "
                "VALUES ('schema_version', ?)",
                (self.SCHEMA_VERSION,),
            )
        cur.execute(
            """CREATE TABLE IF NOT EXISTS file_cache (
                filepath TEXT PRIMARY KEY,
                mtime REAL NOT NULL,
                content_sha256 TEXT NOT NULL,
                engine_commit TEXT NOT NULL,
                symbols_json TEXT NOT NULL,
                includes_json TEXT NOT NULL,
                cached_at REAL NOT NULL)"""
        )
        db.commit()

    def get(self, filepath: str) -> Optional[CachedFile]:
        """Look up a file in memory then SQLite; return None if stale.

        A stored row is stale when the file's content, the engine's commit or the
        lexer is not the one it was stored under. The file's modification time
        decides nothing here: an edit can keep it.
        """
        cached = self._memory.get(filepath)
        if cached is not None:
            return cached
        if not _is_utf8(filepath):
            return None
        with self._db_lock:
            if self._db is None:
                return None
            try:
                row = self._db.execute(
                    "SELECT * FROM file_cache WHERE filepath=?",
                    (filepath,),
                ).fetchone()
            except sqlite3.Error as exc:
                self._use_memory_only(exc)
                return None
        try:
            current_mtime = os.path.getmtime(filepath)
            digest = file_sha256(filepath)
        except OSError:
            return None
        if (
            row is None
            or row["content_sha256"] != digest
            or row["engine_commit"] != self._made_by
        ):
            with self._db_lock:
                self._missed.setdefault(filepath, digest)
            return None
        try:
            from ivy_lsp.core.parsing.symbols import IvySymbol

            symbols = [IvySymbol.from_dict(d) for d in json.loads(row["symbols_json"])]
            includes = list(json.loads(row["includes_json"]))
        except (AttributeError, KeyError, TypeError, ValueError):
            logger.debug("Corrupt cache entry for %s", filepath, exc_info=True)
            return None
        entry = CachedFile(
            filepath=filepath,
            mtime=current_mtime,
            parse_result=None,
            symbols=symbols,
            includes=includes,
        )
        self._memory.put(filepath, None, symbols, includes)
        return entry

    def put(
        self,
        filepath: str,
        result: Any,
        symbols: List[Any],
        includes: Optional[List[str]] = None,
        requirements: Optional[List[Any]] = None,
        writes: Optional[List[Any]] = None,
        export_import_info: Any = None,
    ) -> None:
        """Store a file's rows in memory, and the workspace scan's in SQLite too.

        The scan alone passes *requirements*, a list that may be empty. Rows put
        without one are a parse's: they stay in memory, and the file's stored row
        goes.
        """
        self._memory.put(
            filepath,
            result,
            symbols,
            includes,
            requirements=requirements,
            writes=writes,
            export_import_info=export_import_info,
        )
        if requirements is None:
            self._delete_rows([filepath])
            return
        if not _is_utf8(filepath):
            return
        try:
            mtime = os.path.getmtime(filepath)
        except OSError:
            return
        with self._db_lock:
            # Two kinds of a scan's rows stay in memory. Without an include list
            # the next start would read a file that includes nothing. And the rows
            # of a file edited since its miss in get() are of the earlier content.
            missed = self._missed.pop(filepath, None)
            try:
                if self._db is not None and includes is not None:
                    digest = file_sha256(filepath)
                    syms_json = json.dumps([s.to_dict() for s in symbols])
                    incs_json = json.dumps(includes)
                    if missed in (None, digest):
                        self._db.execute(
                            """INSERT OR REPLACE INTO file_cache
                               (filepath, mtime, content_sha256, engine_commit,
                                symbols_json, includes_json, cached_at)
                               VALUES (?, ?, ?, ?, ?, ?, ?)""",
                            (
                                filepath,
                                mtime,
                                digest,
                                self._made_by,
                                syms_json,
                                incs_json,
                                time.time(),
                            ),
                        )
                        self._db.commit()
            except sqlite3.Error as exc:
                self._use_memory_only(exc)
            except (OSError, TypeError):
                logger.debug("SQLite write failed for %s", filepath, exc_info=True)

    def invalidate(self, filepath: str) -> None:
        """Remove a file from both memory and SQLite caches."""
        self._memory.invalidate(filepath)
        self._delete_rows([filepath])

    def _delete_rows(self, filepaths: Collection[str]) -> None:
        """Remove the stored rows of *filepaths*, unless memory serves alone."""
        with self._db_lock:
            if self._db is None:
                return
            try:
                self._db.executemany(
                    "DELETE FROM file_cache WHERE filepath=?",
                    [(filepath,) for filepath in filepaths if _is_utf8(filepath)],
                )
                self._db.commit()
            except sqlite3.Error as exc:
                self._use_memory_only(exc)

    def invalidate_dependents(
        self,
        filepath: str,
        include_graph: Any,
    ) -> None:
        """Invalidate files that include the given file."""
        self._memory.invalidate_dependents(filepath, include_graph)
        dependents = include_graph.get_included_by(filepath)
        self._delete_rows(dependents)

    def clear_all(self) -> None:
        """Wipe both memory and SQLite caches entirely."""
        self._memory = FileCache(max_size=self._memory._max_size)
        with self._db_lock:
            try:
                if self._db is not None:
                    self._db.execute("DELETE FROM file_cache")
                    self._db.commit()
            except sqlite3.Error as exc:
                self._use_memory_only(exc)

    def close(self) -> None:
        """Close the underlying SQLite connection; memory serves from then on."""
        with self._db_lock:
            if self._db is None:
                return
            try:
                self._db.close()
            except sqlite3.Error:
                logger.debug("SQLite close failed", exc_info=True)
            self._db = None
