"""Mixin providing bulk analysis and compilation orchestration.

Methods on this mixin operate on ``self`` attributes from
:class:`~ivy_lsp.lsp.server.IvyLanguageServer` via Python's MRO.
"""

import asyncio
import contextlib
import contextvars
import logging
import os
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Set

from lsprotocol import types as lsp

from ivy_lsp.core.parsing.symbols import IncludeGraph
from ivy_lsp.core.workspace.context import StalenessInfo
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import (
    LogCategory,
    LogEvent,
    StructuredLogAdapter,
    get_logger,
)
from ivy_lsp.infra.utils.hashing import file_sha256
from ivy_lsp.infra.utils.path_normalize import PathResolver

logger = get_logger(__name__)
slog = StructuredLogAdapter(logger, {})

CASCADE_BUDGET_RATIO = 0.5


def _validate_changes(staleness: StalenessInfo, protocol_dir: str) -> Set[str]:
    """Hash-validate mtime-flagged files. Returns truly changed files' real paths."""
    dirty: Set[str] = set()
    paths = PathResolver(protocol_dir)
    for fc in staleness.file_changes:
        # Another protocol's or the standard library's file reads "../...";
        # its real path is the include graph's key, so its includers are found.
        abs_path = paths.to_absolute(fc.rel_path)
        if fc.reason == "removed":
            dirty.add(abs_path)
            continue
        if fc.cached_sha256 is None:
            dirty.add(abs_path)
            continue
        try:
            current_sha = file_sha256(abs_path)
        except OSError:
            dirty.add(abs_path)
            continue
        if current_sha != fc.cached_sha256:
            dirty.add(abs_path)
    return dirty


def _reads_every_layer(indexer: Any, context: Any) -> bool:
    """Return whether a server reads every layer of a layered workspace.

    True when the indexer's resolver maps files to layers, the predicate
    ``staging_target_for`` reads, and the workspace context's selection is
    not set.  A missing resolver, context or selection answers False: that
    server compiles as before.

    Args:
        indexer: The server's workspace indexer.
        context: The server's workspace context, or None.

    Returns:
        Whether the start-up bulk compile would build every layer's tests.
    """
    resolver = getattr(indexer, "resolver", None)
    selection = getattr(context, "active_workspace", None)
    if resolver is None or selection is None:
        return False
    lock = getattr(resolver, "staging_lock", None)
    with lock if lock is not None else contextlib.nullcontext():
        layered = bool(getattr(resolver, "file_to_layer", None))
    return layered and not selection.is_set()


def _expand_dirty_set(dirty_files: Set[str], include_graph: IncludeGraph) -> Set[str]:
    """Expand dirty files with all transitive reverse dependents."""
    expanded = set(dirty_files)
    for f in dirty_files:
        expanded |= include_graph.get_transitive_included_by(f)
    return expanded


def expand_with_budget(
    dirty_files: Set[str],
    include_graph: IncludeGraph,
    total_files: int,
    budget_ratio: float = CASCADE_BUDGET_RATIO,
) -> Optional[Set[str]]:
    """Expand dirty set; return None if cascade exceeds budget."""
    expanded = _expand_dirty_set(dirty_files, include_graph)
    if total_files > 0 and len(expanded) / total_files > budget_ratio:
        return None
    return expanded


async def run_on_shared_threads(
    server: Any,
    target: Callable[[], None],
    name: str,
    *,
    refusal_level: int = logging.DEBUG,
) -> None:
    """Run *target* on the running loop's default executor, and log its failure.

    ``asyncio.run`` cancels this task when the server's main loop ends, then
    waits for every thread of the default executor. A client that only closes
    stdin sends no ``shutdown``, so the cancellation sets the two stop events
    here. The stop still waits for the step *target* is in, since it reads the
    events only between steps, such as one file's analysis or the compile's look
    at its cache for one file. What *target* raises after the cancellation is not
    logged here.

    A worker handed over in the loop's last moments is not told to stop. If the
    executor still takes work, the stop waits for *target*, which ends early only
    if a ``shutdown`` or another worker's cancellation set the events. If not, or
    if this task never gets its turn, *target* does not run.

    Args:
        server: The language server whose stop events the cancellation sets.
        target: The work, called with no arguments.
        name: The name its failure is logged under.
        refusal_level: The level at which the executor's refusal is logged. A
            start-up job dropped as the loop ends is no failure; work a client
            asked for is.

    Raises:
        asyncio.CancelledError: When the task is cancelled, once the events are set.
    """
    try:
        job = asyncio.get_running_loop().run_in_executor(None, target)
    except RuntimeError as refused:  # mostly a loop whose executor shut down
        logger.log(refusal_level, "Background worker %s not started: %s", name, refused)
        return
    try:
        await job
    except asyncio.CancelledError:
        server.shutdown_event.set()
        server.bulk_analysis_cancel.set()
        raise
    except Exception:
        logger.exception("Background worker %s failed", name)


if TYPE_CHECKING:
    from pygls.lsp.server import LanguageServer as _LS

    from ivy_lsp.lsp._protocols import IvyServerHost

    class _BulkBase(IvyServerHost, _LS):  # type: ignore[misc]
        ...

else:
    _BulkBase = object


class BulkOrchestrationMixin(_BulkBase):
    """Background analysis and compilation orchestration for IvyLanguageServer."""

    _incremental_stats: Optional[dict] = None
    # Latest {attempted, succeeded, failed} of each bulk stage in this
    # process start; None until that stage has run.
    _t1t2_counts: Optional[Dict[str, int]] = None
    _t3_counts: Optional[Dict[str, int]] = None

    @property
    def incremental_stats(self) -> Optional[dict]:
        """What the bulk pass reused of a stored index that was not fresh, else None."""
        return self._incremental_stats

    def _cleanup_staging(self) -> None:
        """Clean up the staging directory on shutdown."""
        if self._indexer:
            try:
                self._indexer.resolver.cleanup_staging()
                slog.info(
                    "Staging directory cleaned up",
                    extra={"event": LogEvent(LogCategory.DIAGNOSTIC, "staging")},
                )
            except Exception:
                logger.exception("Failed to clean up staging directory")

    def _send_model_ready_notification(self) -> None:
        """Send ``ivy/modelReady`` notification so the client can refresh immediately.

        Every send carries one stage-aware payload: the graph's action and
        requirement counts plus the latest ``t1t2`` and ``t3`` stage counts,
        each ``None`` while that stage has not finished in this process start.
        """
        if self._shutdown_event.is_set():
            return
        try:
            graph = self._indexer.requirement_graph if self._indexer else None
            # Both counts from one copy of the graph, so they name one moment.
            snap = graph.snapshot() if graph else None
            action_count = len(snap.actions) if snap else 0
            req_count = len(snap.requirements) if snap else 0
            t1t2, t3 = self._t1t2_counts, self._t3_counts
            self.protocol.notify(
                "ivy/modelReady",
                {
                    "actionCount": action_count,
                    "requirementCount": req_count,
                    "t1t2": t1t2,
                    "t3": t3,
                },
            )
            enriched = (
                f"{t3['succeeded']} of {t3['attempted']}"
                if t3 is not None
                else "not attempted"
            )
            slog.info(
                "Sent ivy/modelReady: %d actions, %d requirements, enriched=%s",
                action_count,
                req_count,
                enriched,
                extra={
                    "event": LogEvent(
                        LogCategory.MILESTONE,
                        "model_ready",
                        {
                            "actions": action_count,
                            "requirements": req_count,
                            "t1t2": t1t2,
                            "t3": t3,
                        },
                    )
                },
            )
        except Exception:
            logger.warning("Failed to send ivy/modelReady notification", exc_info=True)

    def _send_server_ready_notification(self, init_start: float) -> None:
        """Send ``ivy/serverReady`` notification after initialization completes."""
        if self._shutdown_event.is_set():
            return
        try:
            mode = "full" if self._full_mode else "light"
            init_duration = round(time.time() - init_start, 3)
            self.protocol.notify(
                "ivy/serverReady",
                {"mode": mode, "indexingDuration": init_duration},
            )
            slog.info(
                "Sent ivy/serverReady: mode=%s, duration=%.3fs",
                mode,
                init_duration,
                extra={
                    "event": LogEvent(
                        LogCategory.MILESTONE,
                        "server_ready",
                        {"mode": mode, "duration_s": init_duration},
                    )
                },
            )
        except Exception:
            logger.warning("Failed to send ivy/serverReady notification", exc_info=True)

    def make_progress_callback(
        self,
        title: str,
        begin_msg: str,
        end_msg: str,
        throttle_seconds: float = 0.0,
    ):
        """Create a ``$/progress`` work-done notification callback.

        The callback is invoked from background threads.  pygls message
        sending is thread-safe (queued internally), so
        ``work_done_progress.begin/report/end`` can be called directly.

        Args:
            title: Progress bar title (e.g. "Ivy Deep Index").
            begin_msg: Begin message with ``{total}`` placeholder.
            end_msg: End message with ``{total}`` placeholder.
            throttle_seconds: Minimum interval between intermediate
                reports (0 = no throttle).

        Returns:
            A callable ``(completed, total, current_file) -> None``.
        """
        token = str(uuid.uuid4())
        state = {"begun": False, "disabled": False, "last_report": 0.0}
        state_lock = threading.Lock()
        server = self

        # Skip progress entirely if the client doesn't support it
        if not self._client_supports_work_done_progress:
            state["disabled"] = True
            logger.debug(
                "Skipping work-done progress: client does not advertise support"
            )
        else:
            # Eagerly create the progress token (outside any callback)
            try:
                server.work_done_progress.create(token)
            except Exception:
                state["disabled"] = True
                logger.warning(
                    "Client does not support work-done progress", exc_info=True
                )

        def _callback(completed: int, total: int, current_file):
            if self._shutdown_event.is_set():
                return
            with state_lock:
                if state["disabled"]:
                    return
                if not state["begun"]:
                    try:
                        server.work_done_progress.begin(
                            token,
                            lsp.WorkDoneProgressBegin(
                                title=title,
                                message=begin_msg.format(total=total),
                                cancellable=False,
                                percentage=0,
                            ),
                        )
                        state["begun"] = True
                    except Exception:
                        logger.warning(
                            "Progress begin failed; disabling progress reports "
                            "for %s",
                            title,
                            exc_info=True,
                        )
                        state["disabled"] = True
                        return

                if completed >= total:
                    try:
                        server.work_done_progress.end(
                            token,
                            lsp.WorkDoneProgressEnd(
                                message=end_msg.format(total=total),
                            ),
                        )
                    except Exception:
                        logger.warning("Failed to end progress", exc_info=True)
                    return

                if throttle_seconds > 0:
                    now = time.time()
                    if (now - state["last_report"]) < throttle_seconds:
                        return
                    state["last_report"] = now

            pct = int(100 * completed / total) if total > 0 else 0
            basename = os.path.basename(current_file) if current_file else ""
            try:
                server.work_done_progress.report(
                    token,
                    lsp.WorkDoneProgressReport(
                        message=f"({completed}/{total}) {basename}",
                        percentage=pct,
                    ),
                )
            except Exception:
                logger.warning("Failed to report progress", exc_info=True)

        return _callback

    def _start_bulk_analysis(self) -> None:
        """Start the bulk compile, then the background T1+T2 analysis.

        Called as the ``done_callback`` from :class:`WorkspaceIndexer` after
        Phase 2 (deep indexing) completes, on the deep index's own thread.
        Each pass runs on a worker of its own: a thread of the event loop's
        default executor while the loop runs, else a daemon thread.

        The bulk compile's worker starts first, on every path through here,
        and its compile runs beside the analysis: it reads only the active
        test entry points, and its compiles never take the parser lock.
        Only ``bulk_compile``, a shutdown, and a layered workspace with no
        workspace selected keep it from compiling; that last server records
        the compile skipped.

        The analysis covers the indexer's ``covered_files()``: every
        workspace file when no workspace is active, otherwise the active
        workspace's own files and what its test scopes include.
        ``bulk_analysis`` turns it off, and a cached semantic model whose
        protocol indexes are fresh, or whose changed files are all
        hash-clean, lets it skip, until a re-index restarts the pipeline's
        record: the pass after it gives every covered file Tier 1, and
        every one in a test scope Tier 2.
        """
        self._start_worker(
            self._start_bulk_compilation_via_pipeline, "ivy-bulk-compile"
        )
        if not get_config().bulk_analysis:
            slog.info(
                "Bulk analysis disabled via IVY_LSP_BULK_ANALYSIS=0",
                extra={"event": LogEvent(LogCategory.DIAGNOSTIC, "bulk_t1t2")},
            )
            return
        if self._analysis_pipeline is None or self._indexer is None:
            return
        pipeline = self._analysis_pipeline

        include_t2 = get_config().bulk_analysis_t2
        all_files = self._indexer.covered_files()
        if not all_files:
            return

        progress_cb = self.make_progress_callback(
            "Ivy Background Analysis",
            "Analysing {total} files...",
            "Analysed {total} files",
        )

        def _run():
            try:
                # If semantic model was loaded from offline cache AND all
                # protocol indexes are fresh, skip T1/T2 entirely -- unless a
                # re-index has restarted the record since.
                if (
                    getattr(self, "_semantic_model_from_cache", False)
                    and not pipeline.record_restarted()
                ):
                    ws_ctx = getattr(self, "_workspace_context", None)
                    all_fresh = True
                    if ws_ctx is not None:
                        for proto_idx in ws_ctx.protocol_indexes.values():
                            if proto_idx.staleness.status != "fresh":
                                all_fresh = False
                                break
                    if all_fresh:
                        slog.info(
                            "Cached semantic model is fresh; skipping "
                            "T1/T2 for %d files",
                            len(all_files),
                            extra={
                                "event": LogEvent(
                                    LogCategory.MILESTONE,
                                    "cached_t1t2_skip",
                                )
                            },
                        )
                        self._send_model_ready_notification()
                        if progress_cb:
                            progress_cb(len(all_files), len(all_files), None)
                        return
                    else:
                        # Incremental path: hash-validate + cascade expand
                        ws_ctx_inc = getattr(self, "_workspace_context", None)
                        all_dirty: Set[str] = set()
                        total_mtime = 0

                        if ws_ctx_inc is None:
                            slog.info(
                                "No workspace context for incremental analysis; "
                                "falling back to full T1/T2",
                                extra={
                                    "event": LogEvent(
                                        LogCategory.DIAGNOSTIC,
                                        "incremental_no_ctx",
                                    )
                                },
                            )
                            self._analysis_pipeline.reset_tracking()
                        else:
                            for proto_idx in ws_ctx_inc.protocol_indexes.values():
                                if proto_idx.staleness.status == "fresh":
                                    continue
                                protocol_dir = os.path.dirname(proto_idx.index_dir)
                                dirty = _validate_changes(
                                    proto_idx.staleness, protocol_dir
                                )
                                mtime_count = len(proto_idx.staleness.file_changes)
                                total_mtime += mtime_count
                                hash_clean = mtime_count - len(dirty)

                                slog.info(
                                    "Protocol %s: %d mtime-changed, %d "
                                    "hash-dirty, %d hash-clean",
                                    proto_idx.protocol,
                                    mtime_count,
                                    len(dirty),
                                    hash_clean,
                                    extra={
                                        "event": LogEvent(
                                            LogCategory.MILESTONE,
                                            "staleness_detail",
                                            {
                                                "protocol": proto_idx.protocol,
                                                "mtime_changed": mtime_count,
                                                "hash_dirty": len(dirty),
                                                "hash_clean": hash_clean,
                                            },
                                        )
                                    },
                                )
                                all_dirty |= dirty

                        if ws_ctx_inc is not None and not all_dirty:
                            self._incremental_stats = {
                                "incremental_t1t2": True,
                                "outcome": "all_hash_clean",
                                "files_reanalyzed": 0,
                                "files_from_cache": len(all_files),
                            }
                            slog.info(
                                "All %d mtime-changed files are "
                                "hash-clean; skipping T1/T2",
                                total_mtime,
                                extra={
                                    "event": LogEvent(
                                        LogCategory.MILESTONE,
                                        "incremental_all_clean",
                                    )
                                },
                            )
                            self._send_model_ready_notification()
                            if progress_cb:
                                progress_cb(len(all_files), len(all_files), None)
                            return

                        # Cascade expansion
                        indexer = getattr(self, "_indexer", None)
                        inc_graph = (
                            getattr(indexer, "_include_graph", None)
                            if indexer is not None
                            else None
                        )
                        if inc_graph is not None:
                            expanded = expand_with_budget(
                                all_dirty, inc_graph, len(all_files)
                            )
                        else:
                            expanded = None

                        if expanded is None:
                            self._incremental_stats = {
                                "incremental_t1t2": False,
                                "outcome": "fallback",
                                "files_reanalyzed": len(all_files),
                                "files_from_cache": 0,
                            }
                            slog.info(
                                "Cascade budget exceeded or no include graph; "
                                "falling back to full T1/T2",
                                extra={
                                    "event": LogEvent(
                                        LogCategory.MILESTONE,
                                        "incremental_fallback",
                                    )
                                },
                            )
                            # Tier 1 is all a file outside every test scope
                            # gets, and it leaves the rows stored of its old text.
                            for filepath in all_dirty:
                                self._semantic_model.remove_file(filepath)
                            self._analysis_pipeline.reset_tracking()
                        else:
                            slog.info(
                                "Incremental: re-analyzing %d/%d files (%d from cache)",
                                len(expanded),
                                len(all_files),
                                len(all_files) - len(expanded),
                                extra={
                                    "event": LogEvent(
                                        LogCategory.MILESTONE,
                                        "incremental_t1t2",
                                        {
                                            "reanalyzed": len(expanded),
                                            "total": len(all_files),
                                            "from_cache": len(all_files)
                                            - len(expanded),
                                        },
                                    )
                                },
                            )
                            self._incremental_stats = {
                                "incremental_t1t2": True,
                                "outcome": "incremental",
                                "files_reanalyzed": len(expanded),
                                "files_from_cache": len(all_files) - len(expanded),
                                "cascade_expanded": len(expanded) - len(all_dirty),
                            }
                            for filepath in expanded:
                                self._semantic_model.remove_file(filepath)
                            self._analysis_pipeline.invalidate_files(expanded)

                # The pipeline logs the one bulk T1/T2 summary record.
                result = self._analysis_pipeline.run_bulk_t1_t2(
                    filepaths=all_files,
                    progress_callback=progress_cb,
                    cancel_event=self._bulk_analysis_cancel,
                    include_t2=include_t2,
                )
                self._t1t2_counts = result.stage_counts()
                self._send_model_ready_notification()
                # The live model is not written to .ivy-index/: it is one
                # workspace-wide, layer-filtered model, and each protocol's
                # index holds only the model its own build produced.
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "shutdown" in msg or "interpreter" in msg:
                    logger.debug("Bulk analysis interrupted by interpreter shutdown")
                else:
                    logger.exception("Bulk analysis failed")
            except Exception:
                if self._shutdown_event.is_set():
                    return
                logger.exception("Bulk analysis failed")

        self._start_worker(_run, "ivy-bulk-analysis")

    def start_tier1_sweep(self) -> None:
        """Give every covered file Tier 1 on a worker of its own, beside the deep index.

        A start calls it once its analysis pipeline exists, and a Re-index once
        it has cleared the pipeline's record. Coverage and the semantic layer
        of diagnostics read Tier 1 only, so the sweep closes their analysis
        window long before the deep index ends and starts the bulk pass. The
        sweep is the pipeline's own pass with Tier 2 left out (``sweep=True``):
        a bulk pass that starts during it takes it over, and it gives way to a
        pass already running. It opens no progress bar, sends no
        ``ivy/modelReady`` and leaves the bulk pass's stage counts alone.

        Nothing runs when the analysis pass is turned off
        (``IVY_LSP_BULK_ANALYSIS=0``), or before the indexer and the pipeline
        exist. It never raises: a failure is logged, as the bulk pass's is.
        """
        if not get_config().bulk_analysis:
            return
        indexer, pipeline = self._indexer, self._analysis_pipeline
        if indexer is None or pipeline is None:
            return
        cancel = self._bulk_analysis_cancel

        def _sweep() -> None:
            try:
                pipeline.run_bulk_t1_t2(
                    indexer.covered_files(),
                    cancel_event=cancel,
                    include_t2=False,
                    sweep=True,
                )
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "shutdown" in msg or "interpreter" in msg:
                    logger.debug("Tier 1 sweep interrupted by interpreter shutdown")
                else:
                    logger.exception("Tier 1 sweep failed")
            except Exception:
                if self._shutdown_event.is_set():
                    return
                logger.exception("Tier 1 sweep failed")

        self._start_worker(_sweep, "ivy-tier1-sweep")

    def _start_worker(self, target: Callable[[], None], thread_name: str) -> None:
        """Run *target* off the calling thread.

        While the server's event loop runs, *target* runs on that loop's default
        executor, the threads the requests share. When the loop ends, *target* is
        told to stop and the server waits for the step it is in; a worker started
        as the loop ends may be dropped (:func:`run_on_shared_threads` says
        when). With no loop known (before ``initialize``) or a loop that does not
        run, *target* runs on a daemon thread named *thread_name*, which no stop
        waits for.

        Args:
            target: The work, called with no arguments.
            thread_name: The daemon thread's name; on the executor, the name a
                failure is logged under.
        """
        loop = getattr(self, "event_loop", None)
        if loop is not None and loop.is_running():
            work = run_on_shared_threads(self, target, thread_name)
            try:
                # In an empty context, as a new thread has: the executor copies
                # its submitter's, and the worker's call id and waits are not
                # those of the request that started it.
                contextvars.Context().run(asyncio.run_coroutine_threadsafe, work, loop)
                return
            except RuntimeError:  # the loop closed after it was asked
                work.close()

        thread = threading.Thread(target=target, daemon=True, name=thread_name)
        thread.start()

    def _send_compilation_progress(
        self,
        completed: int,
        total: int,
        filepath: Optional[str],
        success: Optional[bool],
        *,
        succeeded: int,
        failed: int,
        cache_hits: int,
        final_counts: Optional[Dict[str, int]],
        estimate: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Send ``ivy/compilationProgress``; at the run's final, ``ivy/modelReady``.

        Args:
            completed: Files of this bulk T3 run completed so far.
            total: Files the run was given.
            filepath: The file this call reports, or None for a final reached
                after the submission loop.
            success: That file's outcome, or None when there is no file.
            succeeded: Cumulative successful compiles in this run.
            failed: Cumulative failed compiles in this run.
            cache_hits: Cumulative completions in this run that the compile
                cache served; every payload carries it as ``cacheHits``.
            final_counts: The T3 stage counts ``{attempted, succeeded,
                failed}`` when this call is the run's final, else None.
            estimate: The run's start-line estimate ``{files, seconds,
                workers, perFileSeconds, basis}``, carried in the payload
                when given.
        """
        if self._shutdown_event.is_set():
            return
        payload: Dict[str, Any] = {
            "completed": completed,
            "total": total,
            "currentFile": os.path.basename(filepath) if filepath else None,
            "success": success,
            "succeeded": succeeded,
            "failed": failed,
            "cacheHits": cache_hits,
        }
        if estimate is not None:
            payload["estimate"] = estimate
        try:
            self.protocol.notify("ivy/compilationProgress", payload)
        except Exception:
            logger.warning(
                "Failed to send compilationProgress notification",
                exc_info=True,
            )
        if final_counts is not None:
            self._t3_counts = final_counts
            self._send_model_ready_notification()

    def _start_bulk_compilation_via_pipeline(self) -> None:
        """Delegate bulk T3 compilation to the analysis pipeline.

        Started on a worker of its own by :meth:`_start_bulk_analysis`, the
        deep index's done-callback, beside the bulk T1+T2 analysis.  It
        compiles only the indexer's active test entry points, read from the
        requirement graph's test scopes, and blocks until submission ends.
        A verification harness has a scope but is not compiled.  Nothing starts
        once shutdown is set: the done-callback also fires after a deep index
        that a shutdown stopped.

        A server in a layered workspace whose session selected no workspace
        compiles nothing, since its active entry points are every layer's: it
        records the run skipped (the pipeline's ``run_bulk_tier3`` row and a
        milestone line naming how to get a compile) and returns.  The off
        switch is read first and records no skip.
        """
        if self._shutdown_event.is_set():
            return
        if self._analysis_pipeline is None or self._indexer is None:
            return
        if self._compiler_manager is None:
            return
        if not get_config().bulk_compile:
            slog.info(
                "Bulk compilation disabled via IVY_LSP_BULK_COMPILE=0",
                extra={"event": LogEvent(LogCategory.DIAGNOSTIC, "compile_bulk")},
            )
            return
        if _reads_every_layer(self._indexer, getattr(self, "_workspace_context", None)):
            reason = "no workspace selected"
            self._analysis_pipeline.skip_bulk_tier3(reason)
            slog.info(
                "Bulk compilation skipped: no workspace is selected in this layered "
                "workspace, so the start-up compile would build every layer's tests. "
                "To compile at start, start the session with a starting workspace "
                "(the plugin's starting_workspace option, or IVY_STARTING_WORKSPACE "
                "for one launch); an editor that offers it can send ivy/recompileAll.",
                extra={
                    "event": LogEvent(
                        LogCategory.MILESTONE,
                        "compile_bulk",
                        {"status": "skipped", "reason": reason},
                    )
                },
            )
            return

        try:
            try:
                graph = self._indexer.requirement_graph
            except AttributeError:
                return

            from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel

            if not isinstance(graph, ScopedRequirementModel):
                return

            # A bulk compile takes the test entry points of the active layers
            # only: a verification harness has a scope but is not compiled.
            test_files = self._indexer.active_entry_points()
            if not test_files:
                logger.info("No test files found for bulk compilation")
                return

            progress_cb = self.make_progress_callback(
                "Ivy Compilation",
                "Compiling {total} test files...",
                "Compiled {total} test files",
                throttle_seconds=1.0,
            )

            self._analysis_pipeline.run_bulk_tier3(
                test_files,
                progress_callback=progress_cb,
                cancel_event=self._bulk_analysis_cancel,
            )
        except Exception:
            # The worker this runs on has no caller to report to, so an error
            # here reaches the log only through this handler.
            # run_bulk_tier3 has already logged a submission error at WARNING
            # before re-raising it.
            if self._shutdown_event.is_set():
                return
            logger.exception("Bulk compilation failed")
