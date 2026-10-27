"""Deep indexing mixin for WorkspaceIndexer.

Extracts background full-parse methods that upgrade shallow-indexed symbols
to AST quality.  All methods operate on ``self`` which is a
:class:`~ivy_lsp.core.indexer.workspace_indexer.WorkspaceIndexer` instance at
runtime.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import TYPE_CHECKING, Any, List, Optional

from ivy_lsp.core.parsing.symbols import IvySymbol, SymbolTable
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import LogCategory, LogEvent, timed_phase

if TYPE_CHECKING:
    from ivy_lsp.core.indexer._protocols import WorkspaceIndexerHost
    from ivy_lsp.core.indexer.workspace_indexer import DeepIndexProgress

    _DeepIndexBase = WorkspaceIndexerHost
else:
    _DeepIndexBase = object

logger = logging.getLogger(__name__)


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

    def _adopt_or_open_deep_index_run(self) -> "DeepIndexProgress":
        """The open run on the current record, or a new run when none is open.

        For a caller that runs the deep index itself instead of through
        :meth:`_start_deep_index`'s thread.
        """
        with self._progress_lock:
            current = self._deep_index_progress
            if current.run and current.ended_at is None:
                return current
        return self._open_deep_index_run()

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

    def _deep_index_from_tests(
        self, progress: Optional["DeepIndexProgress"] = None
    ) -> None:
        """Full-parse from the test scopes in a background thread.

        Only the active test scopes are parsed: the files of the active
        workspace's layers with a test scope, entry point or verification
        harness, or every such file when no workspace is active.  As each
        completes, its symbols are upgraded to AST quality.  This
        progressively enriches the symbol table while keeping lock
        contention to a minimum.

        The run ends here however it ends -- its end, an exception, a refused
        process pool or a stop -- and its window closes with it.

        Args:
            progress: The record of the run :meth:`_start_deep_index` opened;
                None for a caller that runs the deep index itself, which then
                runs the open run of the current record, or opens one.
        """
        if progress is None:
            progress = self._adopt_or_open_deep_index_run()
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

    def _deep_index_from_tests_impl(
        self, progress: Optional["DeepIndexProgress"] = None
    ) -> None:
        """Inner implementation of deep indexing (separated for clean shutdown).

        Args:
            progress: The run's record; None runs on the current record, from
                the active test scopes when no run was opened on it.
        """
        from ivy_lsp.infra.observability import StructuredLogAdapter

        slog = StructuredLogAdapter(logger, {})

        if progress is None:
            progress = self._deep_index_progress
        test_files = list(progress.files) if progress.run else self.active_test_scopes()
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
        self, test_files: List[str], progress: Optional["DeepIndexProgress"] = None
    ) -> None:
        """Serial deep indexing of test files, recorded on the run's *progress*.

        Args:
            test_files: The files to read.
            progress: The run's record; None for the current record.
        """
        from ivy_lsp.core.indexer.workspace_indexer import FileIndexStatus
        from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols

        if progress is None:
            progress = self._deep_index_progress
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
        progress: Optional["DeepIndexProgress"] = None,
    ) -> None:
        """Parallel deep indexing using ProcessPoolExecutor, recorded on *progress*.

        Args:
            test_files: The files to read.
            num_workers: The process pool's size.
            progress: The run's record; None for the current record.
        """
        from ivy_lsp.core.indexer.workspace_indexer import FileIndexStatus

        if progress is None:
            progress = self._deep_index_progress
        if self._deep_index_run_stopped(progress):
            return

        from ivy_lsp.core.analysis.requirement_graph import RequirementNode
        from ivy_lsp.core.analysis.test_scope import ExportImportInfo
        from ivy_lsp.core.indexer.parallel_indexer import ParallelDeepIndexer
        from ivy_lsp.core.parsing.symbols import IvySymbol as _IvySymbol

        indexer = ParallelDeepIndexer(
            num_workers=num_workers,
            resolver_config=self._resolver.to_config_dict(),
            stop_event=self._stop_requested,
        )
        results = indexer.parse_files(test_files)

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

    def deep_parse_on_demand(self, filepath: str) -> bool:
        """Parse a file with the full AST parser if it was only shallow-indexed.

        Returns True if the file was upgraded, False if already deep-parsed
        or not eligible.
        """
        from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
        from ivy_lsp.infra.observability import StructuredLogAdapter

        slog = StructuredLogAdapter(logger, {})

        abs_path = os.path.abspath(filepath)
        status = self._deep_index_progress.file_statuses.get(abs_path)
        if status is None:
            return False
        if status.deep_parse_attempted:
            return False

        try:
            with open(abs_path) as f:
                source = f.read()
        except OSError:
            return False

        result = self._parser.parse(source, abs_path)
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
