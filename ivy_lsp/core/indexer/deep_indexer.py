"""Deep indexing mixin for WorkspaceIndexer.

Extracts background full-parse methods that upgrade shallow-indexed symbols
to AST quality.  All methods operate on ``self`` which is a
:class:`~ivy_lsp.core.indexer.workspace_indexer.WorkspaceIndexer` instance at
runtime.
"""

from __future__ import annotations

import os
import threading
import time
from typing import TYPE_CHECKING, Any, List, Optional

from ivy_lsp.core.parsing.symbols import IvySymbol, SymbolTable
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import LogCategory, LogEvent, get_logger, timed_phase

if TYPE_CHECKING:
    from ivy_lsp.core.indexer._protocols import WorkspaceIndexerHost
    from ivy_lsp.core.indexer.workspace_indexer import DeepIndexProgress

    _DeepIndexBase = WorkspaceIndexerHost
else:
    _DeepIndexBase = object

logger = get_logger(__name__)


class DeepIndexMixin(_DeepIndexBase):
    """Deep indexing methods: background parse upgrade and on-demand deep parsing."""

    # ------------------------------------------------------------------
    # Phase 2: Background full-parse from the test scopes
    # ------------------------------------------------------------------

    def _start_deep_index(self) -> bool:
        """Open a run of the deep index and start its thread.

        Only the real Ivy parser can deep-index: with the
        ``FallbackOnlyParser``, which always fails, no run is opened, so the
        server has no deep-index window.

        Returns:
            Whether a run was started.
        """
        from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser

        if isinstance(self._parser, FallbackOnlyParser):
            return False
        progress = self._open_deep_index_run()
        threading.Thread(
            target=self._deep_index_from_tests,
            args=(progress,),
            daemon=True,
            name="ivy-deep-index",
        ).start()
        return True

    def _open_deep_index_run(self) -> "DeepIndexProgress":
        """Open a run on the current progress record: its window opens now.

        The run's files are the active test scopes, computed before the run as
        every start does.

        Returns:
            The record the run reads and writes.
        """
        files = tuple(self.active_test_scopes())
        with self._progress_lock:
            self._deep_index_runs += 1
            progress = self._deep_index_progress
            progress.run = self._deep_index_runs
            progress.files = files
            progress.ended_at = None
            self._deep_index_running = True
        return progress

    def _end_deep_index_run(self, progress: "DeepIndexProgress") -> None:
        """Mark *progress*'s run ended; its window closes if it is still current.

        Called however the run's thread ends, and safe to call twice: the first
        call's time stands. A run whose record a Re-index has replaced leaves the
        new run's state alone.
        """
        with self._progress_lock:
            if progress.ended_at is None:
                progress.ended_at = time.time()
            progress.current_file = None
            if self._deep_index_progress is progress:
                self._deep_index_running = False

    def _deep_index_run_stopped(self, progress: "DeepIndexProgress") -> bool:
        """Whether *progress*'s run must stop: a shutdown, or a Re-index replaced it."""
        return (
            self._stop_requested.is_set() or self._deep_index_progress is not progress
        )

    def _notify_progress(self) -> None:
        """Invoke the progress callback with current deep-index state.

        Thread-safe: reads progress under lock, calls back outside lock.
        """
        if self._progress_callback is None:
            return
        with self._progress_lock:
            completed = self._deep_index_progress.completed_test_files
            total = self._deep_index_progress.total_test_files
            current = self._deep_index_progress.current_file
        try:
            self._progress_callback(completed, total, current)
        except Exception:
            logger.warning(
                "Deep index progress callback failed at %d/%d (%s)",
                completed,
                total,
                current,
                exc_info=True,
            )

    def _deep_index_from_tests(self, progress: "DeepIndexProgress") -> None:
        """Full-parse from the test scopes in a background thread.

        Only the active test scopes are parsed: the files of the active
        workspace's layers with a test scope, entry point or verification
        harness, or every such file when no workspace is active.  As each
        completes, its symbols are upgraded to AST quality.  This
        progressively enriches the symbol table while keeping lock
        contention to a minimum.

        The run ends here however it ends -- its end, an exception, the
        interpreter's end or a stop -- and its window closes with it.

        Args:
            progress: The record of the run :meth:`_start_deep_index` opened.
        """
        try:
            self._deep_index_from_tests_impl(progress)
        except RuntimeError as e:
            if "shutdown" in str(e).lower() or "interpreter" in str(e).lower():
                return
            logger.exception("Unexpected error in deep indexer thread")
        except Exception:
            if self._stop_requested.is_set():
                return
            logger.exception("Unexpected error in deep indexer thread")
        finally:
            self._end_deep_index_run(progress)

    def _deep_index_from_tests_impl(self, progress: "DeepIndexProgress") -> None:
        """Inner implementation of deep indexing (separated for clean shutdown).

        Args:
            progress: The run's record.
        """
        from ivy_lsp.infra.observability import StructuredLogAdapter

        slog = StructuredLogAdapter(logger, {})

        test_files = list(progress.files)
        slog.info(
            "Deep index: %d test scopes out of %d files",
            len(test_files),
            len(self._file_export_imports),
            extra={
                "event": LogEvent(
                    LogCategory.MILESTONE,
                    "deep_index",
                    {
                        "test_files": len(test_files),
                        "total_files": len(self._file_export_imports),
                    },
                )
            },
        )

        # One phase row for the whole index, complete or interrupted, with its
        # files done and total (ivy-lsp-performance 04, R4).
        with timed_phase(
            logger,
            category=LogCategory.PERFORMANCE,
            phase="deep_index",
            name="deep_index",
            channel="index",
        ) as phase:
            try:
                reached_end = self._deep_index_scopes(test_files, slog, progress)
            finally:
                done = progress.completed_test_files
                phase.fields["files_done"] = done
                phase.fields["files_total"] = len(test_files)
                phase.status = "complete" if done >= len(test_files) else "interrupted"
        if not reached_end:
            return

        if self._done_callback is not None:
            try:
                self._done_callback()
            except Exception:
                logger.warning("Deep index done callback failed", exc_info=True)

    def _deep_index_scopes(
        self, test_files: List[str], slog: Any, progress: "DeepIndexProgress"
    ) -> bool:
        """Deep-index *test_files*, then re-wire the graphs and log the end.

        Args:
            test_files: The run's files.
            slog: The structured logger the run's lines go through.
            progress: The run's record.

        Returns:
            Whether the run reached its end; ``False`` when a stop before the
            start, an interpreter shutdown, or a Re-index that replaced the
            run's record ended it first.
        """
        with self._progress_lock:
            progress.total_test_files = len(test_files)
            progress.started_at = time.time()

        # Signal progress start (0/total)
        self._notify_progress()

        num_workers = get_config().parse_workers
        use_parallel = num_workers != 1 and len(test_files) > 3

        if self._deep_index_run_stopped(progress):
            return False

        if use_parallel:
            try:
                self._deep_index_parallel(test_files, num_workers, progress)
            except RuntimeError as e:
                if "shutdown" in str(e).lower():
                    logger.debug("Parallel indexer interrupted by interpreter shutdown")
                    return False
                raise
        else:
            self._deep_index_serial(test_files, progress)

        # A Re-index replaced the run's record: the new run re-wires the graphs,
        # clears the source cache and starts what follows the deep index.
        if self._deep_index_progress is not progress:
            slog.info(
                "Deep index run %d replaced by a Re-index after %d of %d test files",
                progress.run,
                progress.completed_test_files,
                len(test_files),
            )
            return False

        # Re-wire graphs after all upgrades
        if not self._stop_requested.is_set():
            self._wire_requirement_graph()
            self._compute_test_scopes()

        # Release source cache memory now that all phases are done.
        self._clear_source_cache()

        self._end_deep_index_run(progress)
        # Signal progress end (total/total)
        self._notify_progress()
        deep_duration = time.time() - (progress.started_at or 0.0)
        done = progress.completed_test_files
        event = LogEvent(
            LogCategory.PERFORMANCE,
            "deep_index",
            {
                "test_files": len(test_files),
                "files_done": done,
                "duration_s": round(deep_duration, 3),
            },
        )
        # The line agrees with the phase row: an interrupted index never
        # reports itself complete (ivy-lsp-performance 14, constraint 2).
        if done < len(test_files):
            slog.info(
                "Deep index interrupted after %d of %d test files",
                done,
                len(test_files),
                extra={"event": event},
            )
        else:
            slog.info(
                "Deep index complete for %d test files",
                len(test_files),
                extra={"event": event},
            )
        return True

    def _deep_index_serial(
        self, test_files: List[str], progress: "DeepIndexProgress"
    ) -> None:
        """Serial deep indexing of test files, recorded on the run's *progress*.

        Args:
            test_files: The files to read.
            progress: The run's record.
        """
        from ivy_lsp.core.indexer.workspace_indexer import FileIndexStatus
        from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols

        for test_file in test_files:
            if self._deep_index_run_stopped(progress):
                if self._stop_requested.is_set():
                    logger.info(
                        "Deep index interrupted by shutdown after %d files",
                        progress.completed_test_files,
                    )
                break
            file_start = time.time()
            with self._progress_lock:
                progress.current_file = test_file

            source = self._read_source(test_file)
            if source is None:
                with self._progress_lock:
                    status = progress.file_statuses.get(
                        test_file, FileIndexStatus(filepath=test_file)
                    )
                    status.deep_parse_attempted = True
                    status.deep_parse_succeeded = False
                    status.parse_error = "Cannot read file"
                    status.parse_duration = time.time() - file_start
                    progress.file_statuses[test_file] = status
                    progress.completed_test_files += 1
                self._notify_progress()
                continue

            result = None
            try:
                result = self._parser.parse(source, test_file)
            except Exception:
                logger.warning(
                    "Deep index parse failed for %s",
                    test_file,
                    exc_info=True,
                )

            # A Re-index during the parse may have read a newer text of the file.
            # Its rows stand: nothing of this run goes into its tables.
            if self._deep_index_progress is not progress:
                break

            if result is not None and result.success and result.ast is not None:
                ast_symbols = ast_to_symbols(result.ast, test_file, source)
                self._upgrade_file_symbols(test_file, ast_symbols, result)
                # The Phase 2 full requirements replace the Phase 1 light ones
                # in one hold of the graph's lock; a failed extraction leaves
                # the file with none.
                if not self._extract_file_requirements(test_file, result, source):
                    self._requirement_graph.remove_file(test_file)
                self._extract_file_exports_imports(test_file, result, source)
                # Inline T1+T2 if pipeline is available.  Each tier is wrapped
                # individually so a failure in one does not prevent the other
                # from running.  The deep index compiles nothing: the bulk
                # compile, started when the deep index ends, compiles each
                # entry point once.
                if self._analysis_pipeline is not None:
                    t1_annotations = None
                    try:
                        t1_annotations = self._analysis_pipeline.run_tier1(
                            source, test_file
                        )
                    except Exception:
                        logger.warning(
                            "Inline T1 failed for %s", test_file, exc_info=True
                        )
                    try:
                        self._analysis_pipeline.run_tier2(
                            source,
                            test_file,
                            parse_result=result,
                            rfc_annotations=t1_annotations,
                        )
                    except Exception:
                        logger.warning(
                            "Inline T2 failed for %s", test_file, exc_info=True
                        )
            elif self._analysis_pipeline is not None:
                # For failed parse, still run T1 (regex-only, no AST needed)
                try:
                    self._analysis_pipeline.run_tier1(source, test_file)
                except Exception:
                    logger.warning(
                        "Inline T1 failed for %s after a failed deep parse",
                        test_file,
                        exc_info=True,
                    )

            with self._progress_lock:
                status = progress.file_statuses.get(
                    test_file, FileIndexStatus(filepath=test_file)
                )
                status.deep_parse_attempted = True
                status.deep_parse_succeeded = (
                    result is not None and result.success and result.ast is not None
                )
                status.last_indexed_at = time.time()
                status.parse_duration = time.time() - file_start
                if not status.deep_parse_succeeded and result is not None:
                    if hasattr(result, "errors") and result.errors:
                        from ivy_lsp.infra.utils.ivy_output import format_ivy_error

                        err_msg = format_ivy_error(result.errors[0])
                        status.parse_error = err_msg
                        self._index_errors.append(
                            {
                                "uri": test_file,
                                "error": err_msg,
                            }
                        )
                progress.file_statuses[test_file] = status
                progress.completed_test_files += 1
            self._notify_progress()

    def _deep_index_parallel(
        self,
        test_files: List[str],
        num_workers: int,
        progress: "DeepIndexProgress",
    ) -> None:
        """Parallel deep indexing using ProcessPoolExecutor, recorded on *progress*.

        When the system refuses the pool, this thread reads the files one by one
        instead, so the run still reads them all. When the pool breaks, it reads
        the files that have no result, after it has recorded the others. A file whose
        parse ended its worker is one of these, and is then parsed in this process.

        Args:
            test_files: The files to read.
            num_workers: The process pool's size.
            progress: The run's record.
        """
        from ivy_lsp.core.indexer.workspace_indexer import FileIndexStatus

        if self._deep_index_run_stopped(progress):
            return

        from ivy_lsp.core.analysis.requirement_graph import RequirementNode
        from ivy_lsp.core.analysis.test_scope import ExportImportInfo
        from ivy_lsp.core.indexer.parallel_indexer import ParallelDeepIndexer
        from ivy_lsp.core.parsing.symbols import IvySymbol as _IvySymbol
        from ivy_lsp.infra.utils.process import POOL_REFUSALS

        indexer = ParallelDeepIndexer(
            num_workers=num_workers,
            resolver_config=self._resolver.to_config_dict(),
            stop_event=self._stop_requested,
        )
        try:
            results = indexer.parse_files(test_files)
        except POOL_REFUSALS as exc:
            logger.warning(
                "Deep index: the system refuses a process pool (%s: %s); "
                "reading its %d files one by one",
                type(exc).__name__,
                exc,
                len(test_files),
            )
            self._deep_index_serial(test_files, progress)
            return

        for filepath, worker_result in results.items():
            if self._deep_index_run_stopped(progress):
                if self._stop_requested.is_set():
                    logger.info(
                        "Deep index (parallel) interrupted by shutdown after %d files",
                        progress.completed_test_files,
                    )
                break
            with self._progress_lock:
                progress.current_file = filepath
            if worker_result.success:
                symbols = [_IvySymbol.from_dict(d) for d in worker_result.symbols]
                self._upgrade_file_symbols(filepath, symbols, None)
                # Requirements and exports were already extracted in the
                # worker (which still had the AST) so parallel indexing
                # stamps "ast", exactly like the serial path -- no
                # test-file count may change the tier.  On worker-side
                # extraction failure, worker_result.requirements/exports
                # ship empty/None, matching what serial does when
                # _extract_file_requirements's try/except swallows a
                # failure: the file's old nodes are removed and nothing
                # new is added. The new rows replace the old in one hold of
                # the graph's lock; a row that cannot be read leaves none.
                try:
                    try:
                        reqs = [
                            RequirementNode.from_dict(d)
                            for d in worker_result.requirements
                        ]
                        self._requirement_graph.add_file_requirements(
                            filepath, reqs, worker_result.writes
                        )
                    except Exception:
                        self._requirement_graph.remove_file(filepath)
                        raise
                    if worker_result.exports is not None:
                        info = ExportImportInfo.from_dict(worker_result.exports)
                        with self._exports_lock:
                            self._file_export_imports[filepath] = info

                    source = self._read_source(filepath)
                    if source is None:
                        raise OSError(f"Cannot read {filepath}")
                    # Inline T1+T2 (same pattern as serial path) so the
                    # subsequent bulk T1+T2 run can skip these files.
                    if self._analysis_pipeline is not None:
                        t1_annotations = None
                        try:
                            t1_annotations = self._analysis_pipeline.run_tier1(
                                source, filepath
                            )
                        except Exception:
                            logger.warning(
                                "Parallel inline T1 failed for %s",
                                filepath,
                                exc_info=True,
                            )
                        try:
                            self._analysis_pipeline.run_tier2(
                                source,
                                filepath,
                                rfc_annotations=t1_annotations,
                            )
                        except Exception:
                            logger.warning(
                                "Parallel inline T2 failed for %s",
                                filepath,
                                exc_info=True,
                            )
                except Exception:
                    logger.warning(
                        "Parallel: indexing the worker's result failed for %s",
                        filepath,
                        exc_info=True,
                    )
            elif self._analysis_pipeline is not None:
                # For failed parse, still run T1 (regex-only, no AST needed)
                try:
                    source = self._read_source(filepath)
                    if source is not None:
                        self._analysis_pipeline.run_tier1(source, filepath)
                except Exception:
                    logger.warning(
                        "Parallel inline T1 failed for %s after a failed worker parse",
                        filepath,
                        exc_info=True,
                    )
            with self._progress_lock:
                status = progress.file_statuses.get(
                    filepath, FileIndexStatus(filepath=filepath)
                )
                status.deep_parse_attempted = True
                status.deep_parse_succeeded = worker_result.success
                status.last_indexed_at = time.time()
                if not worker_result.success and worker_result.errors:
                    status.parse_error = worker_result.errors[0]
                    self._index_errors.append(
                        {
                            "uri": filepath,
                            "error": status.parse_error,
                        }
                    )
                progress.file_statuses[filepath] = status
                progress.completed_test_files += 1
            self._notify_progress()

        unread = [path for path in test_files if path not in results]
        if unread and not self._deep_index_run_stopped(progress):
            logger.warning(
                "Deep index: the process pool gave no result for %d of %d files; "
                "reading them one by one",
                len(unread),
                len(test_files),
            )
            self._deep_index_serial(unread, progress)

    def _upgrade_file_symbols(
        self,
        filepath: str,
        new_symbols: List[IvySymbol],
        parse_result: Any,
    ) -> None:
        """Replace fallback-scanned symbols with AST-quality symbols for a file."""
        # The _table_lock serializes concurrent writers (e.g. two
        # _upgrade_file_symbols calls from parallel deep indexing).
        # The assignment to self._symbol_table is atomic at the Python
        # level (GIL), so unsynchronized readers see either the old
        # table or the new one -- never a partially-built one.
        with self._table_lock:
            old_symbols = list(self._symbol_table.all_symbols())
            new_table = SymbolTable()
            for sym in old_symbols:
                if sym.file_path != filepath:
                    new_table.add_symbol(sym)
            for sym in new_symbols:
                new_table.add_symbol(sym)
            self._symbol_table = new_table

        # Update cache - reuse includes from existing cache entry
        cached = self._cache.get(filepath)
        includes = cached.includes if cached else []
        self._cache.put(filepath, parse_result, new_symbols, includes)
        # The index holds the file's own parse: rows kept for navigation are spent.
        self._forget_navigation_rows(filepath, parsed=True)

    def parse_for_navigation(self, filepath: str) -> bool:
        """Parse a file the index has only lexer-scanned, and keep its rows apart.

        The rows are for a method call's walk alone (:meth:`navigation_rows`). The
        symbol table, the file cache and the file's status stay as they are, so no
        other reader of the index (the requirement graph, the coverage hints, the
        workspace search, a lookup by a word) reads this parse.

        A parse is recorded whether it succeeds or not, and the file is not
        parsed this way again while the record stands: a save whose own parse
        fails drops it, and so does indexing the workspace again. Nothing is
        recorded, and a later request parses again, for a file that cannot be
        read, for a parse the parser's lock refused, and for a parse overtaken by
        a rewrite of the file's rows. Two requests for one file at once give one
        parse: the second waits for the first and then finds the file read. A
        file already read answers at once, whatever parse is running for another
        file. A file whose rows in the index are a parse's (the index's parse on
        demand, its background pass, a save whose parse succeeded), and one the
        index tried to parse on demand or in its background pass, is not parsed
        here: its rows in the index stand. Each parse recorded is logged with its
        duration, a failed one too.

        Args:
            filepath: The file to parse.

        Returns:
            True if this call parsed the file and kept its rows; False if the file
            was read this way before, if its rows in the index are a parse's or
            the index tried to parse it, if it is not an indexed file, cannot be
            read or does not parse, or if its rows in the index were rewritten,
            or the workspace indexed again, while it was being parsed.

        Raises:
            TimeoutError: The parser's lock was not acquired in time. Nothing is
                kept, so a later request parses the file.
        """
        from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
        from ivy_lsp.infra.observability import StructuredLogAdapter

        slog = StructuredLogAdapter(logger, {})

        abs_path = os.path.abspath(filepath)
        # This index's own record: a re-index replaces both, and a parse still
        # running then writes into a record nobody reads.
        status = self._deep_index_progress.file_statuses.get(abs_path)
        kept = self._navigation_rows
        if status is None or status.deep_parse_attempted or abs_path in kept:
            return False
        with self._navigation_guard:
            file_lock = self._navigation_locks.setdefault(abs_path, threading.Lock())
        # One file's check, parse and record together: a second request for the
        # file waits here, then finds it read.
        with file_lock:
            # The check and the count are read together: a parse of the index's
            # own landing between them would go unseen, and this parse's rows
            # would replace the record of it.
            with self._navigation_guard:
                if status.deep_parse_attempted or abs_path in kept:
                    return False
                written = self._navigation_writes.get(abs_path, 0)

            try:
                with open(abs_path) as f:
                    source = f.read()
            except (OSError, UnicodeDecodeError):
                return False

            started = time.perf_counter()
            # These rows join no index: where the parser can, the parse leaves
            # Ivy's label counter as it found it, so the index's own later parses
            # number their monitors and assertions as they would have.
            apart = getattr(self._parser, "parse_labels_apart", None)
            result = (apart or self._parser.parse)(source, abs_path)
            rows = (
                ast_to_symbols(result.ast, abs_path, source) if result.success else None
            )
            with self._navigation_guard:
                if self._navigation_writes.get(abs_path, 0) != written:
                    # The index rewrote the file's rows meanwhile: these are of
                    # a text it has replaced.
                    return False
                kept[abs_path] = rows
            slog.info(
                (
                    "On-demand deep parse: %s (%.2f s, rows kept for navigation)"
                    if rows is not None
                    else "On-demand deep parse failed: %s (%.2f s, for navigation)"
                ),
                os.path.basename(abs_path),
                time.perf_counter() - started,
            )
            # A workspace indexed again meanwhile reads another record.
            return rows is not None and kept is self._navigation_rows

    def navigation_rows(self, filepath: str) -> Optional[List[IvySymbol]]:
        """The rows :meth:`parse_for_navigation` kept for a file, if they stand.

        Args:
            filepath: The file.

        Returns:
            The file's rows as Ivy's parser gives them; None for a file not read
            that way, one whose parse failed, and one whose rows the index has
            rewritten since (a save, a parse of the index's own): the index's
            rows are then the ones to read.
        """
        return self._navigation_rows.get(os.path.abspath(filepath))

    def _forget_navigation_rows(self, filepath: str, parsed: bool = False) -> None:
        """Drop a file's rows kept for navigation: the index rewrote the file's own.

        A parse of the file under way for navigation keeps nothing either.

        Args:
            filepath: The file.
            parsed: Whether the rows the index wrote are a parse's. The file is
                then recorded as read with nothing to keep, so no request parses
                it again for navigation: the index's rows are that parse.
        """
        filepath = os.path.abspath(filepath)
        with self._navigation_guard:
            if parsed:
                self._navigation_rows[filepath] = None
            else:
                self._navigation_rows.pop(filepath, None)
            # Only a file a parse for navigation has locked can have one under
            # way: the lock is made before the count is read.
            if filepath in self._navigation_locks:
                self._navigation_writes[filepath] = (
                    self._navigation_writes.get(filepath, 0) + 1
                )

    def deep_parse_on_demand(self, filepath: str) -> bool:
        """Parse a file with the full AST parser if it was only shallow-indexed.

        Returns True if the file was upgraded, False if already deep-parsed,
        not eligible, or indexed again while it was being parsed.
        """
        from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
        from ivy_lsp.infra.observability import StructuredLogAdapter

        slog = StructuredLogAdapter(logger, {})

        abs_path = os.path.abspath(filepath)
        progress = self._deep_index_progress
        status = progress.file_statuses.get(abs_path)
        if status is None:
            return False
        if status.deep_parse_attempted:
            return False

        try:
            with open(abs_path) as f:
                source = f.read()
        except (OSError, UnicodeDecodeError):
            return False

        result = self._parser.parse(source, abs_path)
        # A Re-index during the parse: its rows stand, as in the background run.
        if self._deep_index_progress is not progress:
            return False
        status.deep_parse_attempted = True
        if not result.success:
            status.deep_parse_succeeded = False
            return False

        symbols = ast_to_symbols(result.ast, abs_path, source)
        status.deep_parse_succeeded = True
        self._upgrade_file_symbols(abs_path, symbols, result)

        slog.info(
            "On-demand deep parse: %s",
            os.path.basename(abs_path),
        )
        return True
