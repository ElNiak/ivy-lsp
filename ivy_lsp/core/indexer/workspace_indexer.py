"""Workspace-wide Ivy file indexer and cross-file symbol lookup."""

from __future__ import annotations

import atexit
import math
import os
import threading
import time
import weakref
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from ivy_lsp.core.analysis.light_mode_extractor import (
    extract_exports_imports_light,
    extract_requirements_light,
)
from ivy_lsp.core.analysis.mirror import MirrorRegistry
from ivy_lsp.core.analysis.test_scope import ExportImportInfo, ScopedRequirementModel
from ivy_lsp.core.indexer.deep_indexer import DeepIndexMixin
from ivy_lsp.core.indexer.file_cache import FileCache
from ivy_lsp.core.indexer.include_resolver import DiskRefresh, IncludeResolver
from ivy_lsp.core.indexer.scope_manager import (
    ScopeManagerMixin,
    content_hash,
    real_protocol_directories,
)
from ivy_lsp.core.parsing.symbols import IncludeGraph, IvySymbol, SymbolTable
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import (
    LogCategory,
    LogEvent,
    StructuredLogAdapter,
    get_logger,
)

logger = get_logger(__name__)
slog = StructuredLogAdapter(logger, {})

#: Phase 1's progress sentinel: ``[INDEX-PROGRESS] <phase> k/N`` lines in the LSP
#: log. panther-ivy-plugin's ``hooks/scripts/lib/server_evidence.py`` reads the
#: last one into the statusline's ``lsp:idx <phase> k/N`` (Statusline Repair map,
#: ticket 21). Keep it a string LITERAL ending in "]": the plugin's
#: ``TestReadinessTokensMatchTheEngine`` looks for it in this file's source, and
#: its readers match by substring. Logged plainly (no structured suffix) so the
#: line's shape stays ``<token> <phase> <k>/<N>``.
INDEX_PROGRESS_TOKEN = "[INDEX-PROGRESS]"

#: The two phases a progress line names. ``scan``: the thread pool has read and
#: lexed k files. ``merge``: k files are in the symbol table and include graph --
#: the main-thread loop that resolves every include, measured at about half the
#: indexing window, so a scan-only count sat at N/N for most of it (ticket 21).
#: The sequential path does both per file and logs ``merge`` alone.
SCAN_PHASE = "scan"
MERGE_PHASE = "merge"


class _ScanProgress:
    """Log ``[INDEX-PROGRESS] <phase> k/N`` for one phase over *total* files.

    One line each time k crosses a multiple of ``ceil(total / 20)``, and one at
    ``total``: at most 21 lines a phase whatever the workspace's size, so a
    646-file scan does not flood the log (ticket 21's ruling R4).
    """

    def __init__(self, total: int, phase: str) -> None:
        self._total = total
        self._phase = phase
        self._step = max(1, math.ceil(total / 20))
        self._done = 0

    def advance(self) -> None:
        """Count one more file through this phase; log at each step and at the end."""
        self._done += 1
        if self._done % self._step == 0 or self._done == self._total:
            logger.info(
                "%s %s %d/%d",
                INDEX_PROGRESS_TOKEN,
                self._phase,
                self._done,
                self._total,
            )


def _try_tokenize(source: str, filepath: str) -> Optional[Any]:
    """Best-effort tokenization for shared token stream caching.

    Returns a TokenStream or None if the lexer is unavailable.
    Each consumer (fallback_scan, extract_requirements_light,
    extract_exports_imports_light) falls back to its own tokenization
    when None is passed.
    """
    try:
        from ivy_lsp.core.parsing.token_stream import tokenize_ivy

        return tokenize_ivy(source, filepath)
    except ImportError:
        return None
    except Exception:
        logger.debug("Tokenization failed for %s", filepath, exc_info=True)
        return None


@dataclass
class SymbolLocation:
    """A symbol together with its source file and range."""

    symbol: IvySymbol
    filepath: str
    range: Tuple[int, int, int, int]


@dataclass
class IndexerStats:
    """Snapshot of indexer statistics for monitoring."""

    file_count: int = 0
    symbol_count: int = 0
    include_edge_count: int = 0
    test_scope_count: int = 0
    per_file_errors: List[Dict[str, str]] = field(default_factory=list)
    stale_files: List[str] = field(default_factory=list)
    last_index_time: Optional[str] = None
    last_index_duration: Optional[float] = None


@dataclass
class FileIndexStatus:
    """Per-file index depth tracking."""

    filepath: str
    shallow_indexed: bool = False
    deep_parse_attempted: bool = False
    deep_parse_succeeded: bool = False
    last_indexed_at: Optional[float] = None
    parse_error: Optional[str] = None
    parse_duration: Optional[float] = None


@dataclass
class DeepIndexProgress:
    """Progress of background deep indexing: one record per run of the deep index.

    The indexer holds the current run's record, and a start or a Re-index
    replaces it with a fresh one. A run's thread keeps the record it was opened
    on, so once a Re-index has replaced it the old run writes into a record
    nobody reads.

    Attributes:
        total_test_files: The files the run set out to read.
        completed_test_files: The files it has read so far, however each parse
            went.
        current_file: The file being read, or None between files.
        started_at: When the run's thread began reading, or None before.
        file_statuses: Every file's index depth, the scan's and the run's.
        run: The run's number, counted from 1 over the indexer's life; 0 while
            no run has been opened on this record.
        files: The run's files: the active test scopes (test entry points and
            verification harnesses) when it was opened.
        ended_at: When the run's thread ended, however it ended, or None while
            it runs.
    """

    total_test_files: int = 0
    completed_test_files: int = 0
    current_file: Optional[str] = None
    started_at: Optional[float] = None
    file_statuses: Dict[str, FileIndexStatus] = field(default_factory=dict)
    run: int = 0
    files: Tuple[str, ...] = ()
    ended_at: Optional[float] = None


@dataclass(frozen=True)
class DeepIndexWindow:
    """A run of the deep index as the graph's readers see it.

    The window is open from the run's start until its thread ends, by its end,
    an exception, the interpreter's end or a stop. While it is open a search and
    a reading of the test scopes answer that they are still computing.

    Attributes:
        run: The run's number.
        open: Whether the run's thread is still running.
        files: The run's files, the test entry points and verification
            harnesses it set out to read.
        attempted: The files whose full parse has been attempted, by the run or
            on demand.
        reread: How many of the run's files it has read.
        of: How many files it set out to read.
    """

    run: int
    open: bool
    files: FrozenSet[str]
    attempted: FrozenSet[str]
    reread: int
    of: int

    @property
    def ended_early(self) -> bool:
        """Whether the run ended with fewer files read than it set out to read."""
        return not self.open and self.reread < self.of


@dataclass(frozen=True)
class ParsedFile:
    """One file's text parsed for the index, with nothing written yet.

    Attributes:
        source: The text read from disk.
        content_hash: The hash of *source*, as :func:`content_hash` gives it.
        result: The parser's result for *source*.
        symbols: The symbols built from *result*, or from the lexer scan when
            the parse did not succeed.
        includes: The bare names the text includes.
    """

    source: str
    content_hash: str
    result: Any
    symbols: List[IvySymbol]
    includes: List[str]


class WorkspaceIndexer(DeepIndexMixin, ScopeManagerMixin):
    """Central cross-file index for the Ivy workspace.

    Maintains a :class:`SymbolTable` and :class:`IncludeGraph` spanning
    every ``.ivy`` file discovered by the :class:`IncludeResolver`.
    Supports incremental re-indexing of individual files and
    cross-file symbol lookup with transitive include scoping.
    """

    def __init__(
        self,
        workspace_root: str,
        parser: Any,
        resolver: IncludeResolver,
        persistent_cache: bool = False,
        progress_callback: Optional[Callable[[int, int, Optional[str]], None]] = None,
        done_callback: Optional[Callable[[], None]] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        """Initialize indexer with parser, resolver, and empty indices."""
        # Its files are known by their real paths, as the resolver's walk lists them.
        self._workspace_root = os.path.realpath(workspace_root)
        self._parser = parser
        self._resolver = resolver
        self._progress_callback = progress_callback
        self._done_callback = done_callback
        if persistent_cache:
            from ivy_lsp.core.indexer.file_cache import PersistentFileCache

            self._cache = PersistentFileCache(workspace_root, cache_dir=cache_dir)
        else:
            self._cache = FileCache()
        self._symbol_table = SymbolTable()
        self._table_lock = threading.Lock()  # guards _symbol_table swaps
        self._include_graph = IncludeGraph()
        self._requirement_graph = ScopedRequirementModel(self._workspace_root)
        self._file_export_imports: Dict[str, ExportImportInfo] = {}
        self._exports_lock = threading.Lock()
        self._index_errors: List[Dict[str, str]] = []
        self._last_index_duration: Optional[float] = None
        self._last_index_time: Optional[float] = None
        self._deep_index_running = False
        self._deep_index_progress = DeepIndexProgress()
        self._deep_index_runs = 0  # the last run's number; 0 before the first
        self._progress_lock = threading.Lock()
        # Rows of files parsed for navigation alone, kept apart from the symbol
        # table (``parse_for_navigation``): a file's rows, or None where there
        # is nothing to keep (its parse failed, or the index holds its parse).
        # One lock per file, made under the guard, keeps a file's check, parse
        # and record together; a file's count of rewrites by the index tells a
        # parse that its rows are of a text the index replaced.
        self._navigation_rows: Dict[str, Optional[List[IvySymbol]]] = {}
        self._navigation_locks: Dict[str, threading.Lock] = {}
        self._navigation_writes: Dict[str, int] = {}
        self._navigation_guard = threading.Lock()
        self._stop_requested = threading.Event()
        # Use weakref to avoid preventing GC of the indexer.
        # atexit.register(self._stop_requested.set) retains a strong
        # reference to the bound method (and thus the Event and the
        # WorkspaceIndexer), keeping the entire object tree alive until
        # interpreter shutdown.
        stop_ref = weakref.ref(self._stop_requested)
        atexit.register(lambda: (e := stop_ref()) is not None and e.set())
        self._analysis_pipeline: Optional[Any] = None
        # Mtime-validated source cache to avoid re-reading files across
        # pipeline phases.  Maps filepath -> (content, mtime).
        # Cleared after the full pipeline completes.
        self._source_cache: Dict[str, Tuple[str, float]] = {}
        self._source_cache_lock = threading.Lock()
        # Cache for mirror-scope symbol lookups (filepath → list of symbols).
        # Selectively invalidated when dirty_files is provided to
        # _compute_test_scopes; fully cleared on initial/full rebuilds.
        self._mirror_scope_cache: Dict[str, List[IvySymbol]] = {}
        self._mirror_registry = MirrorRegistry()
        # One scope recompute at a time, from reading the export rows to the
        # swap of the test scopes and the mirrors, so the last recompute to
        # swap is the last one to read. Never taken while the re-index lock or
        # the requirement graph's lock is held.
        self._scope_recompute_lock = threading.Lock()
        # Re-index bookkeeping. One lock makes "check, then write" a single
        # step for a re-index pass. A pass holds it to read a file and to
        # write one, never while it parses.
        self._reindex_lock = threading.Lock()
        # The newest re-index generation started for each file.
        self._reindex_generations: Dict[str, int] = {}
        # A clock that advances each time a pass reads a file from disk, and
        # for each file the reading whose parse the index holds.
        self._read_clock = 0
        self._indexed_read: Dict[str, int] = {}
        # Hash of the disk content each file was last re-indexed from.
        self._indexed_content_hash: Dict[str, str] = {}
        # Hash of the disk content the index last read from each file, by the
        # fast index or a re-index. Apart from the hash above: a lexer scan
        # leaves no parse that content could be served from.
        self._last_read_hash: Dict[str, str] = {}

    # -- Public accessors (Phase 3.2) ----------------------------------------

    @property
    def requirement_graph(self):
        """Public accessor for the requirement graph."""
        return self._requirement_graph

    @property
    def include_graph(self):
        """Public accessor for the include graph."""
        return self._include_graph

    @property
    def resolver(self):
        """Public accessor for the include resolver."""
        return self._resolver

    @property
    def workspace_root(self) -> str:
        """The absolute workspace root a relative path is read against."""
        return self._workspace_root

    @property
    def mirror_registry(self) -> MirrorRegistry:
        """Registry of NCT mirrors computed from test scopes."""
        return self._mirror_registry

    def lookup_all_symbols(self):
        """Return all symbols in the symbol table."""
        with self._table_lock:
            return self._symbol_table.all_symbols()

    def lookup_qualified_symbols(self, name: str):
        """Lookup symbols by qualified name."""
        with self._table_lock:
            results = self._symbol_table.lookup_qualified(name)
            if not results:
                results = self._symbol_table.lookup(name)
            return results

    def get_deep_index_progress(self):
        """Thread-safe snapshot of deep indexing progress.

        Returns a dict with all progress fields captured under
        ``_progress_lock`` so callers never see a mix of old/new values.
        """
        with self._progress_lock:
            p = self._deep_index_progress
            return {
                "running": self._deep_index_running,
                "total_test_files": p.total_test_files,
                "completed_test_files": p.completed_test_files,
                "current_file": p.current_file,
                "started_at": p.started_at,
                "file_status_count": len(p.file_statuses),
                "file_statuses": dict(p.file_statuses),
            }

    def deep_index_window(self) -> Optional[DeepIndexWindow]:
        """The current run of the deep index, as its readers see it.

        Returns:
            The window of the run the current progress record holds, open until
            its thread ends; or None when no run has been opened on it: before
            the first, on a server with no Ivy parser, which never starts one,
            and from a Re-index's start until its own run opens.
        """
        with self._progress_lock:
            p = self._deep_index_progress
            if p.run == 0:
                return None
            attempted = frozenset(
                path
                for path, status in p.file_statuses.items()
                if status.deep_parse_attempted
            )
            return DeepIndexWindow(
                run=p.run,
                open=p.ended_at is None,
                files=frozenset(p.files),
                attempted=attempted,
                reread=p.completed_test_files,
                of=len(p.files),
            )

    def get_cached_file(self, filepath: str):
        """Get cached file data by path."""
        return self._cache.get(filepath) if self._cache else None

    # -- Lifecycle ----------------------------------------------------------

    def request_stop(self) -> None:
        """Signal background threads to stop at the next safe point."""
        self._stop_requested.set()

    def set_analysis_pipeline(self, pipeline: Any) -> None:
        """Inject the analysis pipeline for inline T1/T2 during deep indexing."""
        self._analysis_pipeline = pipeline

    @property
    def analysis_pipeline(self) -> Optional[Any]:
        """The analysis pipeline :meth:`set_analysis_pipeline` handed in, or None."""
        return self._analysis_pipeline

    def replace_requirement_graph(self, graph: ScopedRequirementModel) -> None:
        """Make *graph* the requirement graph, carrying every test's compile set.

        *graph* names its nodes by this workspace's protocols, a graph loaded
        from a stored index included. The graph it replaces hands *graph* each
        test's compile-found actions and passes on any recorded later, so a
        compile that took the old graph just before the replacement still
        reaches this one.

        Args:
            graph: The graph that replaces the current one.
        """
        graph.set_workspace_root(self._workspace_root)
        self._requirement_graph.hand_over_compile_found(graph)
        self._requirement_graph = graph

    def _read_source(self, filepath: str) -> Optional[str]:
        """Read file content with mtime-validated caching.

        Returns the file content or None if the file cannot be read.
        Cached results are validated against the file's mtime to ensure
        freshness.  Thread-safe.
        """
        try:
            current_mtime = os.path.getmtime(filepath)
        except OSError:
            return None

        with self._source_cache_lock:
            cached = self._source_cache.get(filepath)
            if cached is not None:
                content, cached_mtime = cached
                if cached_mtime == current_mtime:
                    return content

        try:
            with open(filepath) as f:
                content = f.read()
        except (OSError, UnicodeDecodeError):
            return None

        with self._source_cache_lock:
            self._source_cache[filepath] = (content, current_mtime)
        return content

    def _clear_source_cache(self) -> None:
        """Clear the source content cache after pipeline completion."""
        with self._source_cache_lock:
            self._source_cache.clear()

    # ------------------------------------------------------------------
    # Full workspace indexing (two-mode: fast scan + background deep parse)
    # ------------------------------------------------------------------

    def index_workspace(self) -> None:
        """Index the workspace in two phases for responsiveness.

        Phase 1 (synchronous, fast): lexer-only scan of the covered ``.ivy``
        files (every file when no workspace is active).
        Populates the symbol table with degraded but usable symbols,
        builds the include graph, extracts requirements and
        export/import info with light-mode extractors.
        The server is marked "ready" immediately after this phase.

        Phase 2 (background, progressive): full-parse ONLY from the active
        test scopes (:meth:`active_test_scopes`), computed before it starts.
        Runs in a daemon thread.  As each test file completes, its symbols
        are upgraded with AST-quality data under ``_table_lock``.
        """
        start = time.time()
        self._index_errors = []
        self._symbol_table = SymbolTable()
        self._include_graph = IncludeGraph()
        self.replace_requirement_graph(ScopedRequirementModel())
        self._file_export_imports = {}
        self._mirror_scope_cache = {}
        # The rebuilt tables come from the lexer scan, so no file's indexed
        # content is on record until a re-index pass writes it again. The scan
        # puts what it reads back on record as last read.
        with self._reindex_lock:
            self._indexed_read = {}
            self._indexed_content_hash = {}
            self._last_read_hash = {}
        # A fresh progress record: a Re-index's counts and per-file statuses are
        # its own run's, and a run still going on the replaced record stops at
        # its next file and writes only into that record.
        with self._progress_lock:
            self._deep_index_progress = DeepIndexProgress()
            self._deep_index_running = False
        # The rows kept for navigation were this index's files': a fresh record,
        # as for the statuses.
        with self._navigation_guard:
            self._navigation_rows = {}

        # Phase 1: fast lexer-only scan (no lock needed)
        self._fast_index_all_files()

        # Post-indexing wiring
        self._wire_requirement_graph()
        self._load_requirement_manifests()
        self._wire_coverage_edges()
        self._compute_test_scopes()
        self._last_index_duration = time.time() - start
        self._last_index_time = time.time()

        # Phase 2: background full-parse from the active test scopes
        self._start_deep_index()

    # ------------------------------------------------------------------
    # Phase 1: Fast lexer-only scan
    # ------------------------------------------------------------------

    def _fast_index_all_files(self) -> None:
        """Scan the covered .ivy files using the fallback lexer scanner.

        With no workspace active that is every .ivy file. With one active it
        is the files of its layers, then the workspace files its tests include
        from other layers (see :meth:`covered_files`).

        Completes in seconds (no background lock contention).
        Provides usable symbols for completion, navigation, and document
        outline immediately.

        When ``IVY_LSP_FAST_INDEX_WORKERS`` > 1 (default 4), file scanning
        runs in a thread pool for faster I/O throughput.  All shared-state
        mutations are performed on the calling thread after collection.
        """
        from ivy_lsp.core.parsing.fallback_scanner import fallback_scan

        num_workers = get_config().fast_index_workers

        def _scan(batch: List[str]) -> None:
            if num_workers > 1 and len(batch) > 5:
                self._fast_index_parallel(batch, num_workers, fallback_scan)
            else:
                self._fast_index_sequential(batch, fallback_scan)

        files = self._resolver.find_all_ivy_files(filter_active=True)
        _scan(files)
        self._fast_index_included_files(set(files), _scan)

    def _fast_index_included_files(
        self, scanned: Set[str], scan: Callable[[List[str]], None]
    ) -> None:
        """Scan the workspace files the active layers' tests include elsewhere.

        Test scopes are computed only once the scan is over, and a test whose
        exports all sit in another layer shows none until that layer's files
        are read. So the walk starts from what the active layers' own rows
        already show: each file placed as a test, and each file with export
        lines of its own. Choosing these seeds decides no test's identity;
        ``_compute_test_scopes`` does that afterwards.

        The include graph grows only as files are scanned, so a file two
        includes away is known only once the file between has been read. Each
        round scans what the seeds are now known to include, until a round
        finds nothing new. The standard library is never scanned: only files
        the resolver discovers in the workspace are.

        Args:
            scanned: The files the scan has already read, all of them the
                active layers' own; updated in place.
            scan: Scans one batch of files.
        """
        workspace_files = set(self._resolver.find_all_ivy_files())
        if scanned >= workspace_files:
            return
        with self._exports_lock:
            with_exports = {
                f for f, info in self._file_export_imports.items() if info.has_exports
            }
        real_protocol_dirs = real_protocol_directories(self._workspace_root)
        seeds = sorted(
            f
            for f in scanned
            if f in with_exports
            or self.is_file_placed_as_test(f, real_protocol_dirs=real_protocol_dirs)
        )
        while not scanned >= workspace_files:
            included: Set[str] = set()
            for seed in seeds:
                included |= self._include_graph.get_transitive_includes(seed)
            batch = sorted((included & workspace_files) - scanned)
            if not batch:
                return
            scan(batch)
            scanned.update(batch)

    def _fast_index_sequential(
        self,
        files: List[str],
        fallback_scan: Any,
    ) -> None:
        """Sequential fast index (original path)."""
        progress = _ScanProgress(len(files), MERGE_PHASE)
        for filepath in files:
            self._fast_index_file(filepath, fallback_scan)
            progress.advance()

    def _fast_index_file(self, filepath: str, fallback_scan: Any) -> None:
        """Fast-index one file, sequentially: from the cache, else a lexer scan."""
        cached = self._cache.get(filepath)
        if cached is not None:
            for sym in cached.symbols:
                if sym.detail != "include":
                    self._symbol_table.add_symbol(sym)
            for inc_name in cached.includes:
                resolved = self._resolver.resolve(inc_name, filepath)
                if resolved:
                    self._include_graph.add_edge(filepath, resolved)
            with self._progress_lock:
                self._deep_index_progress.file_statuses[filepath] = FileIndexStatus(
                    filepath=filepath,
                    shallow_indexed=True,
                    last_indexed_at=time.time(),
                )
            # Restore requirements from cache if available
            if cached.requirements:
                self._requirement_graph.add_file_requirements(
                    filepath, cached.requirements, cached.writes
                )
                if cached.export_import_info is not None:
                    with self._exports_lock:
                        self._file_export_imports[filepath] = cached.export_import_info
                return
            # Fallback: re-extract if cache entry predates this feature
            source = self._read_source(filepath)
            if source is None:
                return
            self._record_read(filepath, source)
            # Tokenize once for requirement + export extraction
            stream = _try_tokenize(source, filepath)
            reqs, writes = extract_requirements_light(
                source, filepath, token_stream=stream
            )
            self._requirement_graph.add_file_requirements(filepath, reqs, writes)
            info = extract_exports_imports_light(source, filepath, token_stream=stream)
            with self._exports_lock:
                self._file_export_imports[filepath] = info
            return

        source = self._read_source(filepath)
        if source is None:
            logger.warning("Cannot read %s; file will not be indexed", filepath)
            return
        self._record_read(filepath, source)

        # Tokenize once for symbol scanning + requirement + export extraction
        stream = _try_tokenize(source, filepath)
        symbols, _error_info = fallback_scan(source, filepath, token_stream=stream)
        includes = self._extract_includes(source)

        with self._progress_lock:
            self._deep_index_progress.file_statuses[filepath] = FileIndexStatus(
                filepath=filepath,
                shallow_indexed=True,
                last_indexed_at=time.time(),
            )

        for sym in symbols:
            if sym.detail != "include":
                self._symbol_table.add_symbol(sym)

        for inc_name in includes:
            resolved = self._resolver.resolve(inc_name, filepath)
            if resolved:
                self._include_graph.add_edge(filepath, resolved)

        reqs, writes = extract_requirements_light(source, filepath, token_stream=stream)
        self._requirement_graph.add_file_requirements(filepath, reqs, writes)

        info = extract_exports_imports_light(source, filepath, token_stream=stream)
        with self._exports_lock:
            self._file_export_imports[filepath] = info

        # Cache after extraction so requirements/exports are stored too
        self._cache.put(
            filepath,
            None,
            symbols,
            includes,
            requirements=reqs,
            writes=writes,
            export_import_info=info,
        )

        slog.debug(
            "Indexed %s",
            filepath,
            extra={"event": LogEvent(LogCategory.ACTIVITY, "indexing")},
        )

    def _fast_index_parallel(
        self,
        files: List[str],
        num_workers: int,
        fallback_scan: Any,
    ) -> None:
        """Parallel fast index: scan in threads, merge on main thread.

        Thread workers perform I/O (file reads) and CPU-bound scanning
        (PLY lexer + regex extraction) without mutating shared state.
        The calling thread merges results into the symbol table, include
        graph, and requirement graph sequentially.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _process_file(
            filepath: str,
        ) -> Tuple[
            str,
            bool,
            Optional[list],
            Optional[List[str]],
            Optional[str],
            Optional[tuple],
            Optional[Any],
        ]:
            """Thread worker: read + scan + light extract.  No shared state mutation."""
            cached = self._cache.get(filepath)
            if cached is not None:
                # Restore requirements from cache if available
                if cached.requirements:
                    return (
                        filepath,
                        True,
                        cached.symbols,
                        cached.includes,
                        None,
                        (cached.requirements, cached.writes),
                        cached.export_import_info,
                    )
                # Fallback: re-extract if cache entry predates this feature
                source = self._read_source(filepath)
                reqs_writes = None
                info = None
                if source is not None:
                    # Tokenize once for requirement + export extraction
                    stream = _try_tokenize(source, filepath)
                    reqs, writes = extract_requirements_light(
                        source, filepath, token_stream=stream
                    )
                    reqs_writes = (reqs, writes)
                    info = extract_exports_imports_light(
                        source, filepath, token_stream=stream
                    )
                return (
                    filepath,
                    True,
                    cached.symbols,
                    cached.includes,
                    source,
                    reqs_writes,
                    info,
                )

            source = self._read_source(filepath)
            if source is None:
                return filepath, False, None, None, None, None, None

            # Tokenize once for symbol scanning + requirement + export extraction
            stream = _try_tokenize(source, filepath)
            symbols, _error_info = fallback_scan(source, filepath, token_stream=stream)
            includes = self._extract_includes(source)
            reqs, writes = extract_requirements_light(
                source, filepath, token_stream=stream
            )
            info = extract_exports_imports_light(source, filepath, token_stream=stream)
            return filepath, False, symbols, includes, source, (reqs, writes), info

        # Collect results from thread pool, counted as the scan phase.
        results = []
        progress = _ScanProgress(len(files), SCAN_PHASE)
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = {pool.submit(_process_file, fp): fp for fp in files}
            for future in as_completed(futures):
                results.append(future.result())
                progress.advance()

        # Merge on main thread (all shared-state mutations), counted as the merge
        # phase: it resolves every include and takes about half the window.
        merged = _ScanProgress(len(results), MERGE_PHASE)
        for (
            filepath,
            from_cache,
            symbols,
            includes,
            source,
            reqs_writes,
            info,
        ) in results:
            if symbols is None and not from_cache:
                logger.warning("Cannot read %s; file will not be indexed", filepath)
                merged.advance()
                continue

            if source is not None:
                self._record_read(filepath, source)

            if not from_cache and symbols is not None:
                reqs_data = reqs_writes if reqs_writes is not None else ([], [])
                self._cache.put(
                    filepath,
                    None,
                    symbols,
                    includes or [],
                    requirements=reqs_data[0],
                    writes=reqs_data[1],
                    export_import_info=info,
                )

            with self._progress_lock:
                self._deep_index_progress.file_statuses[filepath] = FileIndexStatus(
                    filepath=filepath,
                    shallow_indexed=True,
                    last_indexed_at=time.time(),
                )

            if symbols is not None:
                for sym in symbols:
                    if sym.detail != "include":
                        self._symbol_table.add_symbol(sym)

            if includes is not None:
                for inc_name in includes:
                    resolved = self._resolver.resolve(inc_name, filepath)
                    if resolved:
                        self._include_graph.add_edge(filepath, resolved)

            if reqs_writes is not None:
                reqs, writes = reqs_writes
                self._requirement_graph.add_file_requirements(filepath, reqs, writes)

            if info is not None:
                with self._exports_lock:
                    self._file_export_imports[filepath] = info

            slog.debug(
                "Indexed %s",
                filepath,
                extra={"event": LogEvent(LogCategory.ACTIVITY, "indexing")},
            )
            merged.advance()

    # ------------------------------------------------------------------
    # Single-file indexing (used by the incremental re-index)
    # ------------------------------------------------------------------

    def _record_read(self, filepath: str, source: str) -> None:
        """Put *source* on record as the content the index last read from *filepath*.

        Args:
            filepath: The file the scan read.
            source: The text it read from disk.
        """
        with self._reindex_lock:
            self._last_read_hash[os.path.abspath(filepath)] = content_hash(source)

    def _read_for_index(self, filepath: str) -> Optional[str]:
        """Return the text of *filepath* as the re-index reads it from disk.

        Returns:
            The text, or None when the file cannot be read.
        """
        try:
            with open(filepath) as f:
                return f.read()
        except (OSError, UnicodeDecodeError):
            logger.warning("Cannot read %s; file will not be indexed", filepath)
            return None

    def _parse_for_index(self, filepath: str, source: str) -> ParsedFile:
        """Parse one file's text for the index without writing anything.

        Args:
            filepath: Absolute path of the file.
            source: The text read from it.

        Returns:
            The parse, with the symbols and includes built from it.

        Raises:
            TimeoutError: The parser lock stayed busy for the whole wait.
        """
        from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
        from ivy_lsp.core.parsing.fallback_scanner import fallback_scan

        result = self._parser.parse(source, filepath)
        if result.success:
            symbols = ast_to_symbols(result.ast, filepath, source)
        else:
            symbols, _error_info = fallback_scan(source, filepath)

        return ParsedFile(
            source=source,
            content_hash=content_hash(source),
            result=result,
            symbols=symbols,
            includes=self._extract_includes(source),
        )

    def _write_parsed_file(self, filepath: str, parsed: Optional[ParsedFile]) -> None:
        """Replace one file's rows in the index with those of *parsed*.

        The file's previous symbols go here and nowhere earlier, so they stay
        in place until the new parse has returned. Its include edges become
        the ones its text now names: an ``include`` line removed, or one that
        no longer resolves, takes its edge with it, as a fresh index would
        never have made it.

        Args:
            filepath: Absolute path of the file.
            parsed: The file's new parse, or None for a file that could not
                be read, which is left with no symbols and no cache entry. Its
                include edges stay, as its requirement and export rows do, until
                the file is forgotten.
        """
        self._remove_file_symbols(filepath)
        # Rows kept for navigation were of the file's earlier text.
        self._forget_navigation_rows(
            filepath, parsed=parsed is not None and bool(parsed.result.success)
        )
        if parsed is None:
            self._cache.invalidate(filepath)
            return

        self._cache.put(filepath, parsed.result, parsed.symbols, parsed.includes)

        for sym in parsed.symbols:
            if sym.detail != "include":
                self._symbol_table.add_symbol(sym)

        targets = []
        for inc_name in parsed.includes:
            resolved = self._resolver.resolve(inc_name, filepath)
            if resolved:
                targets.append(resolved)
        self._include_graph.replace_includes(filepath, targets)

        # Requirement extraction
        self._extract_file_requirements(filepath, parsed.result, parsed.source)

        # Export/import extraction
        self._extract_file_exports_imports(filepath, parsed.result, parsed.source)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def get_symbols(self, filepath: str) -> List[IvySymbol]:
        """Return symbols for *filepath*, preferring the cache."""
        abs_path = os.path.abspath(filepath)
        cached = self._cache.get(abs_path)
        if cached:
            return cached.symbols
        return self._symbol_table.symbols_in_file(abs_path)

    def lookup_symbol(self, name: str) -> List[SymbolLocation]:
        """Look up a symbol by name across the entire workspace.

        Uses :meth:`SymbolTable.lookup_qualified` for dotted names,
        :meth:`SymbolTable.lookup` otherwise.  Falls back to
        :meth:`SymbolTable.lookup_unqualified` for plain names that
        are only registered as children (e.g. nested object members).
        """
        if "." in name:
            symbols = self._symbol_table.lookup_qualified(name)
        else:
            symbols = self._symbol_table.lookup(name)
            if not symbols:
                symbols = self._symbol_table.lookup_unqualified(name)
        return [
            SymbolLocation(
                symbol=sym,
                filepath=sym.file_path or "",
                range=sym.range,
            )
            for sym in symbols
        ]

    # ------------------------------------------------------------------
    # Full re-index and stats
    # ------------------------------------------------------------------

    def get_all_ivy_file_paths(self) -> List[str]:
        """Return all ``.ivy`` file paths known to the resolver."""
        return self._resolver.find_all_ivy_files()

    def active_entry_points(self) -> List[str]:
        """Return the active layers' test entry points, for the start-up bulk compile.

        Only the bulk compile started after the deep index reads this list.
        The "Recompile all" command reads the requirement graph's
        ``list_test_entry_points()`` itself, with no layer filter.

        A file is one when its test scope in the requirement graph has the
        entry-point kind and its own layer is active; with no workspace active
        every layer is. A verification harness is not one, and neither is the
        scope of a file in an inactive layer, such as one a test only
        includes. Empty until the test scopes are computed.

        Returns:
            Sorted absolute paths.
        """
        own_files = set(self._resolver.find_all_ivy_files(filter_active=True))
        return [
            filepath
            for filepath in self._requirement_graph.list_test_entry_points()
            if filepath in own_files
        ]

    def active_test_scopes(self) -> List[str]:
        """Return the active layers' test scopes, where the start-up passes start.

        The files with a test scope of either kind, test entry point or
        verification harness, read from the requirement graph. A file's own
        layer must be active; with no workspace active every layer is. Empty
        until the test scopes are computed.

        Returns:
            Sorted absolute paths.
        """
        own_files = set(self._resolver.find_all_ivy_files(filter_active=True))
        return sorted(
            filepath
            for filepath in self._requirement_graph.list_test_files()
            if filepath in own_files
        )

    def covered_files(self) -> List[str]:
        """Return the files the start-up passes cover.

        The active workspace's own files, plus the workspace files its test
        scopes include from other layers. With no workspace active this is
        every file. Standard-library files are never part of it.

        Returns:
            Sorted absolute paths.
        """
        covered = set(self._resolver.find_all_ivy_files(filter_active=True))
        workspace_files = set(self._resolver.find_all_ivy_files())
        if not covered >= workspace_files:
            for test_file in self.active_test_scopes():
                closure = self._include_graph.get_transitive_includes(test_file)
                covered |= closure & workspace_files
        return sorted(covered)

    def reindex(self) -> DiskRefresh:
        """Read the workspace from disk again, clear caches and fully re-index it.

        The resolver first walks the workspace again and re-links its staging
        folder in place, so the scan covers the files on disk now: an added
        file is indexed, and a removed one leaves every table the scan
        rebuilds. The analysis pipeline's running bulk pass is stopped and
        its record of analysed files cleared, so its next pass analyses every
        covered file through Tier 1, and every one in a test scope through
        Tier 2. Each test's compile-found actions are carried
        into the graph the scan builds.

        Returns:
            The files the resolver found added and removed.
        """
        refresh = self._resolver.refresh_from_disk()
        self._cache = FileCache()
        if self._analysis_pipeline is not None:
            self._analysis_pipeline.restart_tracking()
        self.index_workspace()
        return refresh

    def forget_files(self, paths: Iterable[str]) -> List[str]:
        """Forget files gone from disk as a full rebuild of the index would.

        Each file's symbols and cache entry, its requirement rows, its
        export/import record, the record of what the index last read from it
        and its include edges go; the requirement graph is wired and the test
        scopes recomputed once. The files that included a gone file are
        returned, not re-indexed: their includes of it now resolve to nothing,
        and the caller re-indexes them as a pass of its event
        (:meth:`reindex_named`), since the edges that led to them are gone.

        Args:
            paths: The files gone from disk.

        Returns:
            The remaining files that included any of them, sorted.
        """
        gone = sorted({os.path.abspath(p) for p in paths})
        includers: Set[str] = set()
        for path in gone:
            includers |= self._include_graph.get_included_by(path)
        # A Re-index forgets through here after its rebuild, which already
        # left these files out: nothing to drop, and no wiring to redo.
        gone = [
            path
            for path in gone
            if self._cache.get(path) is not None
            or path in self._file_export_imports
            or self._include_graph.get_transitive_includes(path)
            or self._include_graph.get_included_by(path)
        ]
        if not gone:
            return []
        with self._reindex_lock:
            for path in gone:
                self._write_parsed_file(path, None)
                self._indexed_read.pop(path, None)
                self._indexed_content_hash.pop(path, None)
                self._last_read_hash.pop(path, None)
        for path in gone:
            self._requirement_graph.remove_file(path)
            with self._exports_lock:
                self._file_export_imports.pop(path, None)
            self._include_graph.remove_file(path)
        self._wire_requirement_graph()
        self._compute_test_scopes(dirty_files={*gone, *includers})
        return sorted(includers - set(gone))

    def detect_stale_files(self) -> List[str]:
        """Return indexed file paths that no longer exist on disk."""
        stale = []
        for filepath in list(self._symbol_table._by_file):
            if not os.path.exists(filepath):
                stale.append(filepath)
        return stale

    def get_stats(self) -> IndexerStats:
        """Return a snapshot of current indexer statistics."""
        all_symbols = len(self._symbol_table._all)
        file_count = len(self._symbol_table._by_file)

        # Count include edges from the _includes adjacency dict
        edge_count = sum(
            len(targets) for targets in list(self._include_graph._includes.values())
        )

        test_scope_count = len(getattr(self._requirement_graph, "_test_scopes", {}))

        last_time_str = None
        if self._last_index_time is not None:
            last_time_str = datetime.fromtimestamp(
                self._last_index_time, tz=timezone.utc
            ).isoformat()

        return IndexerStats(
            file_count=file_count,
            symbol_count=all_symbols,
            include_edge_count=edge_count,
            test_scope_count=test_scope_count,
            per_file_errors=list(self._index_errors),
            stale_files=self.detect_stale_files(),
            last_index_time=last_time_str,
            last_index_duration=self._last_index_duration,
        )
