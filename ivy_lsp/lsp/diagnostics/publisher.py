"""Diagnostics feature for Ivy LSP.

Cache layer, ``_convert_error_to_diagnostic``, and ``register()`` live
here.  Pure compute functions are in ``diagnostic_compute.py`` and
re-exported below so existing imports continue to work.  ``register()``
returns the entry the server calls when set-up ends, which publishes again
the documents whose diagnostics were made while set-up ran.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import enum
import functools
import hashlib
import logging
import os
from dataclasses import dataclass
from threading import Lock
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from lsprotocol import types as lsp

from ivy_lsp.core.diagnostics.rich_diagnostic import IvyDiagnostic
from ivy_lsp.core.ivy_run import document_diagnostics
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability.core import (
    LogCategory,
    LogEvent,
    StructuredLogAdapter,
    log_phase,
)
from ivy_lsp.infra.utils import uri_to_path
from ivy_lsp.lsp.diagnostics.compute import (
    check_structural_issues,
    compute_diagnostics,
    diagnostics_from_run,
)

logger = logging.getLogger(__name__)

#: Delays before each background retry of a save's re-index that lost the parser lock. Each
#: attempt waits ``lock_timeout`` for the lock again. Measured 2026-10-05: a burst of opens queued
#: Tier 2 analyses of about 12 s each, and the save's re-index gave up after 30 s.
_REINDEX_RETRY_DELAYS_S: Tuple[float, ...] = (5.0, 15.0, 30.0)


class _OwnFile(enum.Enum):
    """What became of the re-index of an event's own file."""

    LANDED = "landed"
    #: Landed, from the content the index had last read from the file.
    LANDED_UNCHANGED = "landed unchanged"
    #: The re-index raised; publishing goes on from the index as it was.
    FAILED = "failed"
    #: A newer event of the same file exists; this event stops.
    SUPERSEDED = "superseded"


def _cancel_task(tasks: dict[str, asyncio.Task], key: str) -> None:
    """Cancel and remove an existing task if it's still running."""
    old = tasks.pop(key, None)
    if old and not old.done():
        old.cancel()


def _register_task(tasks: dict[str, asyncio.Task], key: str, coro) -> asyncio.Task:
    """Cancel any existing task for key, create new one with auto-cleanup."""
    _cancel_task(tasks, key)
    task = asyncio.get_running_loop().create_task(coro)
    task.add_done_callback(
        lambda t, k=key: tasks.pop(k, None) if tasks.get(k) is t else None
    )
    tasks[key] = task
    return task


def _disk_text(filepath: str) -> Optional[str]:
    """Return *filepath*'s text as the index reads it from disk.

    Args:
        filepath: The file to read.

    Returns:
        The text, or None when the file cannot be read.
    """
    try:
        with open(filepath) as f:
            return f.read()
    except OSError:
        return None


@dataclass
class _CachedDiagnosticEntry:
    """Per-URI cached diagnostic result for pull diagnostics."""

    result_id: str
    source_hash: str
    diagnostics: List[lsp.Diagnostic]
    deep_diagnostics: Optional[List[lsp.Diagnostic]] = None


class DiagnosticCache:
    """Thread-safe per-URI diagnostic cache for LSP 3.17 pull diagnostics.

    Stores fast diagnostics and deep diagnostics (ivy_check) separately.
    ``result_id`` is derived from the source hash + a suffix indicating
    whether deep diagnostics are present, so pull clients will re-request
    when deep results arrive.
    """

    def __init__(self) -> None:
        """Initialize an empty diagnostic cache."""
        self._lock = Lock()
        self._entries: Dict[str, _CachedDiagnosticEntry] = {}

    @staticmethod
    def _hash(source: str) -> str:
        return hashlib.sha256(source.encode()).hexdigest()[:16]

    @staticmethod
    def _result_id(source_hash: str, has_deep: bool) -> str:
        return source_hash + ("-deep" if has_deep else "-fast")

    def update_fast(self, uri: str, source: str, diags: List[lsp.Diagnostic]) -> str:
        """Update fast diagnostics for *uri*.  Returns the new ``result_id``."""
        h = self._hash(source)
        with self._lock:
            existing = self._entries.get(uri)
            # Preserve deep diagnostics if source hasn't changed
            deep = (
                existing.deep_diagnostics
                if existing and existing.source_hash == h
                else None
            )
            rid = self._result_id(h, deep is not None)
            self._entries[uri] = _CachedDiagnosticEntry(rid, h, diags, deep)
            return rid

    def update_deep(self, uri: str, deep: List[lsp.Diagnostic]) -> Optional[str]:
        """Update deep diagnostics overlay.  Returns new ``result_id`` or ``None``."""
        with self._lock:
            e = self._entries.get(uri)
            if e is None:
                return None
            e.deep_diagnostics = deep
            e.result_id = self._result_id(e.source_hash, True)
            return e.result_id

    def get(self, uri: str) -> Optional[_CachedDiagnosticEntry]:
        """Return the cached entry for *uri*, or ``None``."""
        with self._lock:
            return self._entries.get(uri)

    def get_merged(self, uri: str) -> Optional[Tuple[str, List[lsp.Diagnostic]]]:
        """Return ``(result_id, fast + deep diagnostics)`` or ``None``."""
        with self._lock:
            e = self._entries.get(uri)
            if e is None:
                return None
            merged = list(e.diagnostics)
            if e.deep_diagnostics:
                merged.extend(e.deep_diagnostics)
            return (e.result_id, merged)

    def invalidate(self, uri: str) -> None:
        """Remove cached entry for *uri*."""
        with self._lock:
            self._entries.pop(uri, None)

    def bump_result_id(self, uri: str) -> Optional[str]:
        """Bump the result_id for *uri* without changing diagnostics.

        Used to signal pull-mode clients that they should re-request,
        e.g., after background semantic analysis completes.
        """
        import time as _t

        with self._lock:
            e = self._entries.get(uri)
            if e is None:
                return None
            e.result_id = f"{e.source_hash}-{int(_t.time() * 1000)}"
            return e.result_id

    def all_uris(self) -> List[str]:
        """Return all cached URIs."""
        with self._lock:
            return list(self._entries.keys())


def _convert_error_to_diagnostic(
    error: Any, source: str, filepath: Optional[str] = None
) -> lsp.Diagnostic:
    """Convert a single Ivy parse error to an LSP Diagnostic.

    Handles four error representations:
    - Error objects with ``.msg`` and ``.lineno`` attributes (IvyError)
    - Ivy's ``ParseError`` (or a bare tuple) with ``.args`` shaped
      ``(line, token, message)``, where *line* is a plain int. It is
      placed at that line when it was raised in *filepath* (or names no
      file); an error raised in an included file stays at line 0 and its
      message names that file. ``(None, None, message)`` (end of input)
      is placed at the last line of *source*.
    - Raw parser tuples ``(symbol_name, loc1, loc2, ...)``, with the line
      taken from the first location
    - Generic fallback: ``str(error)``

    Args:
        error: One entry of the parse result's ``errors``.
        source: The document's text.
        filepath: The document's path, to tell its own errors from an
            included file's.

    Returns:
        The diagnostic, with source ``ivy`` and severity Error.
    """
    from ivy_lsp.infra.utils.ivy_output import format_ivy_error

    line = 0
    message = str(error)

    if hasattr(error, "lineno"):
        lineno = error.lineno
        if hasattr(lineno, "line") and isinstance(lineno.line, int) and lineno.line > 0:
            line = lineno.line - 1

    # Ivy's ParseError(lineno, token, message): .lineno is a plain int (or
    # None at end of input) and str() prints the args tuple.
    args = error if isinstance(error, tuple) else getattr(error, "args", None)
    is_parse_error = (
        not hasattr(error, "msg")
        and isinstance(args, tuple)
        and len(args) == 3
        and (args[0] is None or isinstance(args[0], int))
        and isinstance(args[2], str)
    )

    if hasattr(error, "msg"):
        message = error.msg
    elif is_parse_error:
        err_file = getattr(error, "filename", None)
        in_document = not err_file or (
            filepath is not None
            and os.path.realpath(str(err_file)) == os.path.realpath(filepath)
        )
        message = format_ivy_error(error, with_location=not in_document)
        if in_document and isinstance(args[0], int) and args[0] > 0:
            line = args[0] - 1
        elif in_document and args[0] is None and source:
            line = max(0, len(source.splitlines()) - 1)
    elif isinstance(error, tuple) and len(error) >= 1 and isinstance(error[0], str):
        # Raw parser tuples: (symbol_name, loc1, loc2, ...)
        message = format_ivy_error(error)
        # Use the first location with a valid line number
        for loc in error[1:]:
            if isinstance(loc, tuple) and len(loc) >= 2:
                if isinstance(loc[1], int) and loc[1] > 0:
                    line = loc[1] - 1
                    break

    return IvyDiagnostic(
        code="ivy.syntax.unexpectedToken",
        message=message,
        line=line,
        severity=lsp.DiagnosticSeverity.Error,
        source="ivy",
    ).to_lsp()


def register(server) -> Callable[[], Optional["concurrent.futures.Future[None]"]]:
    """Register diagnostic handlers for didOpen, didChange, didSave, and didClose.

    Returns:
        The entry the server calls from its set-up thread once set-up has
        ended: it publishes again, in full, the documents whose diagnostics
        were made while set-up ran.
    """
    _debounce_tasks: Dict[str, asyncio.Task] = {}
    _deep_tasks: Dict[str, asyncio.Task] = {}
    _reindex_locks: Dict[str, asyncio.Lock] = {}
    _reindex_retries: Dict[str, asyncio.Task] = {}
    _includer_passes: Set[asyncio.Task] = set()
    # For each file, the index clock reading noted before its last analysis by
    # an open or a save whose buffer was the content the index holds.
    _analysed_at: Dict[str, int] = {}
    # The documents an open, change or save marked while set-up ran, in the
    # order they were marked, and the event loop those events came in on.
    _set_up_marks: Dict[str, None] = {}
    _set_up_loop: Optional[asyncio.AbstractEventLoop] = None
    # Each closed document's re-read of its disk text.
    _disk_rereads: Dict[str, asyncio.Task] = {}
    # Each document's change analyses while they run in workers. Cancelling a
    # change job cannot stop its worker, and a newer change's analysis can start
    # before an older one ends, so a close waits for every one of them.
    _change_analyses: Dict[str, Set[asyncio.Future[Any]]] = {}

    def _run_in_worker(
        loop: asyncio.AbstractEventLoop, fn: Callable[..., Any], *args: Any
    ) -> "asyncio.Future[Any]":
        """Run *fn* in the default executor under a copy of the caller's context.

        The copy carries the event's call id into the worker thread, so the
        records a job writes there can be joined to the notification that
        caused them.
        """
        context = contextvars.copy_context()
        return loop.run_in_executor(None, functools.partial(context.run, fn, *args))

    def _record_superseded(filepath: str, generation: Optional[int], step: str) -> None:
        """Record that an event or one of its passes stopped at *step*."""
        log_phase(
            logger,
            category=LogCategory.DIAGNOSTIC,
            phase="superseded",
            message="Document event superseded",
            data={"filepath": filepath, "generation": generation, "step": step},
        )

    def _get_semantic_model():
        return getattr(server, "semantic_model", None)

    def _run_pipeline(
        source: str, filepath: str, trigger: str, parse_result: Any = None
    ) -> Any:
        """Run the analysis pipeline. Returns the ParseResult (or None).

        A *parse_result* of *source* the caller holds is handed to Tier 2,
        which then does not parse.
        """
        pipeline = getattr(server, "analysis_pipeline", None)
        if pipeline:
            try:
                return pipeline.analyze(
                    source, filepath, trigger, parse_result=parse_result
                )
            except Exception:
                logger.warning(
                    "Pipeline analysis failed for %s", filepath, exc_info=True
                )
        return None

    async def _reindex_own_file(
        loop: asyncio.AbstractEventLoop, filepath: str, generation: int
    ) -> _OwnFile:
        """Re-register a .ivy file in the workspace index before diagnostics run.

        Ensures newly-created files the index has not yet walked are present
        in the symbol table, include graph, and requirement graph before
        ``compute_diagnostics`` queries them. Only the event's own file is
        re-indexed here; the files that include it follow after the publish
        (``_includer_pass``). The per-filepath lock serializes the re-index
        sequences of one file, and an event that reaches the lock after a
        newer one has arrived is dropped without having started.

        Note: the re-index reads source from disk. For LSP clients
        that publish didOpen / didSave while the buffer is dirty relative to
        disk, the indexer snapshots an older source than ``compute_diagnostics``
        sees; this is a pre-existing asymmetry tracked separately.
        """
        async with _reindex_lock(filepath):
            if not server.indexer.is_current_generation(filepath, generation):
                return _OwnFile.SUPERSEDED
            try:
                result = await _run_in_worker(
                    loop, server.indexer.reindex_own_file, filepath, generation
                )
            except TimeoutError as exc:
                # The parser lock stayed busy for ``lock_timeout``; publishing goes on, and
                # the re-index is retried in the background instead of being dropped.
                logger.warning(
                    "re-index of %s lost the parser lock (%s); "
                    "retrying in the background",
                    filepath,
                    exc,
                )
                _register_task(
                    _reindex_retries, filepath, _retry_reindex(filepath, generation)
                )
                return _OwnFile.FAILED
            except Exception:
                logger.warning("re-index failed for %s", filepath, exc_info=True)
                return _OwnFile.FAILED
        if result.superseded:
            return _OwnFile.SUPERSEDED
        return _OwnFile.LANDED_UNCHANGED if result.unchanged else _OwnFile.LANDED

    def _reindex_lock(filepath: str) -> asyncio.Lock:
        """The per-file lock that serializes this file's re-index sequences."""
        lock = _reindex_locks.get(filepath)
        if lock is None:
            lock = asyncio.Lock()
            _reindex_locks[filepath] = lock
        return lock

    def _publish_cached(uri: str, version: Any, fallback: List[lsp.Diagnostic]) -> None:
        """Publish what the diagnostic cache holds for *uri*: fast and deep together.

        After a save two things land in either order, the save's deep
        diagnostics and the republish that follows its includer pass. Each
        updates its own half of the cache entry and publishes through here, so
        whichever lands last leaves the document with the refreshed fast list
        and the deep diagnostics, never with a list one of them captured
        earlier.

        Args:
            uri: The document's URI.
            version: The document version the diagnostics belong to.
            fallback: What to publish when the cache holds no entry for *uri*.
        """
        merged = server.diagnostic_cache.get_merged(uri)
        server.text_document_publish_diagnostics(
            lsp.PublishDiagnosticsParams(
                uri=uri,
                version=version,
                diagnostics=fallback if merged is None else merged[1],
            )
        )

    async def _republish(paths: Iterable[str]) -> None:
        """Publish diagnostics again for the open documents among *paths*.

        A document is republished only when its buffer is the content its file
        was re-indexed from: the cached parse then serves and no parser lock is
        taken. A buffer that differs is left to its next change or save. One
        document that fails is logged and the others go on.
        """
        wanted = {os.path.abspath(path) for path in paths}
        loop = asyncio.get_running_loop()
        for uri, doc in list(server.workspace.text_documents.items()):
            filepath = uri_to_path(uri)
            if not filepath or os.path.abspath(filepath) not in wanted:
                continue
            try:
                source = doc.source or ""
                version = doc.version
                parse_result = server.indexer.indexed_parse(filepath, source)
                if parse_result is None:
                    continue
                diags = await _run_in_worker(
                    loop,
                    compute_diagnostics,
                    None,
                    source,
                    filepath,
                    server.indexer,
                    _get_semantic_model(),
                    parse_result,
                )
                if doc.version != version:
                    continue
                server.diagnostic_cache.update_fast(uri, source, diags)
                _publish_cached(uri, version, diags)
            except Exception:
                logger.warning(
                    "Republishing diagnostics failed for %s", uri, exc_info=True
                )

    async def _retry_reindex(filepath: str, generation: int) -> None:
        """Retry a re-index that lost the parser lock, after each of the retry delays.

        Each attempt runs the whole dirty set: the file and everything that
        includes it. Stops at the first attempt that lands or fails for another
        reason, and logs a WARNING when every attempt lost the lock again. An
        attempt that lands publishes diagnostics again for the open documents it
        wrote. A newer event of the same file cancels this task
        (``_publish_for_event``), and its newer generation keeps a retry already
        running in its worker thread from writing.
        """
        loop = asyncio.get_running_loop()
        retries = len(_REINDEX_RETRY_DELAYS_S)
        for attempt, delay in enumerate(_REINDEX_RETRY_DELAYS_S, start=1):
            await asyncio.sleep(delay)
            async with _reindex_lock(filepath):
                try:
                    result = await _run_in_worker(
                        loop,
                        server.indexer.reindex_file_with_dependents,
                        filepath,
                        generation,
                    )
                except TimeoutError:
                    continue
                except Exception:
                    logger.warning(
                        "re-index retry %d/%d failed for %s",
                        attempt,
                        retries,
                        filepath,
                        exc_info=True,
                    )
                    return
            if result.superseded:
                _record_superseded(filepath, generation, "retry")
                return
            logger.info(
                "re-index of %s landed on retry %d/%d",
                filepath,
                attempt,
                retries,
            )
            if result.written:
                await _republish({filepath, *result.written})
            return
        logger.warning(
            "re-index of %s abandoned after %d retries: the parser lock stayed busy",
            filepath,
            retries,
        )

    async def _includer_pass(filepath: str, generation: int) -> None:
        """Re-index the files that include *filepath*, then publish again.

        Runs in the background once the event has published. A newer event of
        the same file stops the pass between two files. A lost parser lock
        hands the whole dirty set to the retry.
        """
        loop = asyncio.get_running_loop()
        try:
            async with _reindex_lock(filepath):
                if not server.indexer.is_current_generation(filepath, generation):
                    _record_superseded(filepath, generation, "includer pass")
                    return
                log_phase(
                    logger,
                    category=LogCategory.DIAGNOSTIC,
                    phase="includers",
                    message="Includer pass started",
                    data={"filepath": filepath, "generation": generation},
                )
                try:
                    result = await _run_in_worker(
                        loop, server.indexer.reindex_includers, filepath, generation
                    )
                except TimeoutError as exc:
                    logger.warning(
                        "includer pass of %s lost the parser lock (%s); "
                        "retrying in the background",
                        filepath,
                        exc,
                    )
                    if server.indexer.is_current_generation(filepath, generation):
                        _register_task(
                            _reindex_retries,
                            filepath,
                            _retry_reindex(filepath, generation),
                        )
                    return
            if result.superseded:
                _record_superseded(filepath, generation, "includer pass")
                return
            log_phase(
                logger,
                category=LogCategory.DIAGNOSTIC,
                phase="includers",
                message="Includer pass completed",
                data={
                    "filepath": filepath,
                    "generation": generation,
                    "written": len(result.written),
                },
            )
            if result.written:
                await _republish({filepath, *result.written})
        except Exception:
            logger.warning("Includer pass failed for %s", filepath, exc_info=True)

    async def _skip_includer_pass(filepath: str, generation: int) -> None:
        """Publish the open documents that include *filepath* again, re-indexing none.

        Takes the place of the includer pass when the event's file holds the
        content the index had last read from it. The includers' cached parses
        serve, so nothing is parsed and the parser lock is not taken.
        """
        try:
            log_phase(
                logger,
                category=LogCategory.DIAGNOSTIC,
                phase="includers",
                message="Includer pass skipped",
                data={
                    "filepath": filepath,
                    "generation": generation,
                    "reason": "the content is what the index last read",
                },
            )
            includers = server.indexer.include_graph.get_transitive_included_by(
                os.path.abspath(filepath)
            )
            if includers:
                await _republish(includers)
        except Exception:
            logger.warning(
                "Republishing the includers of %s failed", filepath, exc_info=True
            )

    def _start_includer_pass(filepath: str, generation: int, unchanged: bool) -> None:
        """Start the background pass over the files that include *filepath*.

        When the event's file holds the content the index had last read from
        it, the includers saw nothing new: only the open ones are published
        again.
        """
        work = _skip_includer_pass if unchanged else _includer_pass
        task = asyncio.get_running_loop().create_task(work(filepath, generation))
        _includer_passes.add(task)
        task.add_done_callback(_includer_passes.discard)

    def _note_analysis(
        filepath: str, source: str, reading: int, pipeline_result: Any
    ) -> None:
        """Put an event's analysis on record, or take the file's record away.

        The record is what lets a later open of the file skip its analysis. It
        stands only when the analysis completed and the text it analysed is the
        content the index holds: rows made from any other text say nothing
        about that content.
        """
        analysed = (
            getattr(server, "analysis_pipeline", None) is None
            or pipeline_result is not None
        )
        if analysed and server.indexer.matches_indexed_content(filepath, source):
            _analysed_at[filepath] = reading
        else:
            _analysed_at.pop(filepath, None)

    def _analysis_on_record(filepath: str) -> Optional[int]:
        """Return the reading *filepath*'s last analysis followed, if it still stands.

        None when no analysis is on record, and also when the pipeline no
        longer counts the file as analysed, because its next analysis is owed.
        """
        pipeline = getattr(server, "analysis_pipeline", None)
        if pipeline is not None and not pipeline.is_file_analyzed(filepath):
            return None
        return _analysed_at.get(filepath)

    async def _publish_unchanged_open(uri: str, filepath: str, source: str) -> bool:
        """Publish for an open the index recognises as unchanged, if it is one.

        Such an open re-indexes nothing and analyses nothing: its diagnostics
        come from the parse the index already holds, so the parser lock is not
        taken. It starts no generation either, so it never stops a pass in
        flight for the same file.

        Returns:
            True when the open was handled here; False when it must take the
            full path.
        """
        check = server.indexer.check_unchanged_open(
            filepath, source, _analysis_on_record(filepath)
        )
        if check.parse is None:
            log_phase(
                logger,
                category=LogCategory.DIAGNOSTIC,
                phase="open_full",
                message="Open takes the full path",
                data={"filepath": filepath, "failed": check.failed},
                level=logging.DEBUG,
            )
            return False
        log_phase(
            logger,
            category=LogCategory.DIAGNOSTIC,
            phase="open_unchanged",
            message="Unchanged open: no re-index, no analysis",
            data={
                "filepath": filepath,
                "checked": ["indexed", "disk", "buffer", "re-indexed since analysis"],
            },
        )
        version = server.workspace.get_text_document(uri).version
        diags = await _run_in_worker(
            asyncio.get_running_loop(),
            compute_diagnostics,
            None,
            source,
            filepath,
            server.indexer,
            _get_semantic_model(),
            check.parse,
        )
        if server.workspace.get_text_document(uri).version != version:
            return True
        server.diagnostic_cache.update_fast(uri, source, diags)
        server.text_document_publish_diagnostics(
            lsp.PublishDiagnosticsParams(uri=uri, version=version, diagnostics=diags)
        )
        return True

    async def _publish_for_event(
        uri: str, filepath: str, source: str, trigger: str
    ) -> Optional[List[lsp.Diagnostic]]:
        """Run one open or save through to its publish.

        The event re-indexes its own file, analyses it, computes diagnostics
        and publishes; the files that include it are re-indexed afterwards, in
        the background, unless the file holds the content the index had last
        read from it: then the open ones are only published again. A newer
        open or save of the same file stops the event
        before its next step. So does a newer version of the document, but only
        for the steps that read the buffer (the analysis, the diagnostics and
        the publish): the re-index and the includer pass read the disk, which
        typing does not change. A document published while set-up ran comes
        through here again, as an open, when set-up ends.

        Args:
            uri: The document's URI.
            filepath: Its path on disk.
            source: The buffer text the event arrived with.
            trigger: The analysis trigger, ``"change"`` for an open and
                ``"save"`` for a save.

        Returns:
            The diagnostics published, or None when the event stopped first.
        """
        loop = asyncio.get_running_loop()
        version = server.workspace.get_text_document(uri).version
        indexer = server.indexer if filepath.endswith(".ivy") else None
        # The event's generation when its own file's re-index landed, else None.
        landed: Optional[int] = None
        generation: Optional[int] = None
        # Whether the re-index read the content the index had last read.
        unchanged = False

        if indexer is not None:
            # This event supersedes a retry still pending from an earlier one.
            _cancel_task(_reindex_retries, filepath)
            started: int = indexer.next_reindex_generation(filepath)
            generation = started
            own_file = await _reindex_own_file(loop, filepath, started)
            if own_file is _OwnFile.SUPERSEDED:
                _record_superseded(filepath, started, "re-index")
                return None
            if own_file in (_OwnFile.LANDED, _OwnFile.LANDED_UNCHANGED):
                landed = started
                unchanged = own_file is _OwnFile.LANDED_UNCHANGED

        def _overtaken() -> bool:
            if indexer is not None and not indexer.is_current_generation(
                filepath, generation
            ):
                return True
            return server.workspace.get_text_document(uri).version != version

        try:
            if _overtaken():
                _record_superseded(filepath, generation, "analysis")
                return None
            reading = indexer.reindex_clock() if indexer is not None else None
            # The parse this event's re-index cached serves the analysis when
            # the buffer is the content it was made from; else Tier 2 parses.
            handed = (
                indexer.indexed_parse(filepath, source)
                if indexer is not None and landed is not None
                else None
            )
            pipeline_result = await _run_in_worker(
                loop, _run_pipeline, source, filepath, trigger, handed
            )
            if indexer is not None and reading is not None:
                _note_analysis(filepath, source, reading, pipeline_result)
            if _overtaken():
                _record_superseded(filepath, generation, "diagnostics")
                return None
            diags = await _run_in_worker(
                loop,
                compute_diagnostics,
                server.parser,
                source,
                filepath,
                server.indexer,
                _get_semantic_model(),
                pipeline_result,
            )
            if _overtaken():
                _record_superseded(filepath, generation, "publish")
                return None
            server.diagnostic_cache.update_fast(uri, source, diags)
            server.text_document_publish_diagnostics(
                lsp.PublishDiagnosticsParams(
                    uri=uri, version=version, diagnostics=diags
                )
            )
            return diags
        finally:
            # The includers follow whatever became of the analysis, unless a
            # newer event of the file has taken over.
            if (
                indexer is not None
                and landed is not None
                and indexer.is_current_generation(filepath, landed)
            ):
                _start_includer_pass(filepath, landed, unchanged)

    def _note_set_up(uri: str) -> None:
        """Mark *uri* when its event starts while set-up runs; clear the mark otherwise.

        Diagnostics made while set-up runs come from a server that has no
        index or no analysis pipeline yet. A marked document is published
        again through its open's full path when set-up ends.
        """
        nonlocal _set_up_loop
        if server.initializing:
            _set_up_marks[uri] = None
            _set_up_loop = asyncio.get_running_loop()
        else:
            _set_up_marks.pop(uri, None)

    async def _replay_set_up_opens() -> None:
        """Publish each marked document again, through its open's full path.

        Runs on the event loop once set-up has ended; a close has already
        taken its document's mark away. None of these documents
        holds a cached parse, so each is re-indexed, analysed and published as
        an open is, and its includer pass follows the open's rule. A newer
        event of the document overtakes the replay at its next step. When set-up
        ended without the analysis pipeline, nothing is replayed.

        First, each document whose text differs from disk is recorded in the
        unsaved overlay, as its open would have recorded it had set-up already
        had a workspace context; this holds when nothing is replayed too.
        """
        marked = list(_set_up_marks)
        _set_up_marks.clear()
        if not marked:
            return
        ws_ctx = getattr(server, "_workspace_context", None)
        if ws_ctx is not None and hasattr(ws_ctx, "unsaved_overlay"):
            for uri in marked:
                try:
                    ws_ctx.unsaved_overlay.note_open(
                        uri_to_path(uri), server.workspace.get_text_document(uri)
                    )
                except Exception:
                    logger.debug("Overlay notification failed on replay", exc_info=True)
        if getattr(server, "analysis_pipeline", None) is None:
            log_phase(
                logger,
                category=LogCategory.DIAGNOSTIC,
                phase="setup_replay",
                message="No replay: set-up ended without the analysis pipeline",
                data={"marked": len(marked)},
                level=logging.WARNING,
            )
            return
        for uri in marked:
            filepath = uri_to_path(uri)
            try:
                source = server.workspace.get_text_document(uri).source or ""
                log_phase(
                    logger,
                    category=LogCategory.DIAGNOSTIC,
                    phase="setup_replay",
                    message="Open published again after set-up",
                    data={"filepath": filepath},
                )
                await _publish_for_event(uri, filepath, source, "change")
            except Exception:
                logger.warning(
                    "Publishing %s again after set-up failed", uri, exc_info=True
                )

    def _log_replay_failure(future: "concurrent.futures.Future[None]") -> None:
        """Log the exception a scheduled replay ended with, if any."""
        if future.cancelled():
            return
        exc = future.exception()
        if exc is not None:
            logger.warning(
                "The replay of the documents opened during set-up failed",
                exc_info=exc,
            )

    def replay_opens_from_set_up() -> Optional["concurrent.futures.Future[None]"]:
        """Schedule the replay of the documents marked while set-up ran.

        Called from the set-up thread once set-up has ended. The replay runs on
        the event loop the marking events came in on; when no event marked a
        document, no replay is owed and nothing is scheduled.

        Returns:
            The scheduled replay's future, or None when nothing was scheduled.
        """
        loop = _set_up_loop
        if loop is None:
            return None
        try:
            future = asyncio.run_coroutine_threadsafe(_replay_set_up_opens(), loop)
        except RuntimeError:
            logger.warning(
                "The replay of the documents opened during set-up was not scheduled",
                exc_info=True,
            )
            return None
        future.add_done_callback(_log_replay_failure)
        return future

    def _forget_change_analysis(uri: str, analysis: asyncio.Future[Any]) -> None:
        """Drop *analysis* from *uri*'s running change analyses: it has ended."""
        running = _change_analyses.get(uri)
        if running is None:
            return
        running.discard(analysis)
        if not running:
            del _change_analyses[uri]

    async def _reread_disk(
        filepath: str, change_analyses: Set[asyncio.Future[Any]]
    ) -> None:
        """Give the semantic model the disk text of a document closed unsaved.

        The document's changes wrote rows made from text the client has now
        discarded. The disk text is analysed as an open analyses it, from the
        parse the index holds when that is the disk text, and the analysis is
        put on record for the next open. A file gone from disk loses its rows
        instead, and the pipeline no longer counts it as analysed. The
        document's change analyses still running are waited for first, so no
        discarded text lands last.

        Args:
            filepath: The closed document's path on disk.
            change_analyses: The analyses of the document's changes that were
                running in workers when the document closed.
        """
        if change_analyses:
            await asyncio.wait(change_analyses)
        loop = asyncio.get_running_loop()
        indexer = server.indexer if filepath.endswith(".ivy") else None
        reading = indexer.reindex_clock() if indexer is not None else None
        disk = await _run_in_worker(loop, _disk_text, filepath)
        if disk is None:
            model = _get_semantic_model()
            if model is not None:
                model.remove_file(filepath)
            server.analysis_pipeline.invalidate_files({filepath})
            logger.debug("Closed %s is gone from disk: its rows are removed", filepath)
            return
        handed = indexer.indexed_parse(filepath, disk) if indexer is not None else None
        pipeline_result = await _run_in_worker(
            loop, _run_pipeline, disk, filepath, "change", handed
        )
        if indexer is not None and reading is not None:
            _note_analysis(filepath, disk, reading, pipeline_result)
        logger.debug("Closed %s: the semantic model holds its disk text", filepath)

    @server.feature(lsp.TEXT_DOCUMENT_DID_OPEN)
    async def did_open(params: lsp.DidOpenTextDocumentParams) -> None:
        uri = params.text_document.uri
        _note_set_up(uri)
        server._last_active_uri = uri
        doc = server.workspace.get_text_document(uri)
        filepath = uri_to_path(uri)
        source = doc.source or ""

        # Record the document as holding unsaved text if it differs from disk
        ws_ctx = getattr(server, "_workspace_context", None)
        if ws_ctx is not None and hasattr(ws_ctx, "unsaved_overlay"):
            try:
                ws_ctx.unsaved_overlay.note_open(filepath, doc)
            except Exception:
                logger.debug("Overlay notification failed on open", exc_info=True)
        if (
            filepath.endswith(".ivy")
            and server.indexer is not None
            and await _publish_unchanged_open(uri, filepath, source)
        ):
            return
        await _publish_for_event(uri, filepath, source, "change")

    @server.feature(lsp.TEXT_DOCUMENT_DID_CHANGE)
    async def did_change(params: lsp.DidChangeTextDocumentParams) -> None:
        # did_change intentionally skips _reindex_before_publish: the buffer
        # diverges from disk during editing, and reindex reads from disk.
        # Indexer freshness is restored on didSave.
        uri = params.text_document.uri
        _note_set_up(uri)
        server._last_active_uri = uri

        # Immediate structural diagnostics (no debounce) for fast feedback
        try:
            doc = server.workspace.get_text_document(uri)
            filepath = uri_to_path(uri)
            source = doc.source or ""

            # Record that the document holds unsaved text; it is read on demand
            ws_ctx = getattr(server, "_workspace_context", None)
            if ws_ctx is not None and hasattr(ws_ctx, "unsaved_overlay"):
                try:
                    ws_ctx.unsaved_overlay.note_change(filepath, doc)
                except Exception:
                    logger.debug("Overlay notification failed", exc_info=True)
            fast_diags = check_structural_issues(source, filepath, server.indexer)
            server.diagnostic_cache.update_fast(uri, source, fast_diags)
            server.text_document_publish_diagnostics(
                lsp.PublishDiagnosticsParams(
                    uri=uri, version=doc.version, diagnostics=fast_diags
                )
            )
        except Exception:
            logger.warning("Immediate T1 push failed for %s", uri, exc_info=True)

        async def _debounced():
            try:
                await asyncio.sleep(get_config().debounce_delay)
                doc = server.workspace.get_text_document(uri)
                filepath = uri_to_path(uri)
                source = doc.source or ""
                loop = asyncio.get_running_loop()
                analysis = loop.run_in_executor(
                    None, _run_pipeline, source, filepath, "change"
                )
                _change_analyses.setdefault(uri, set()).add(analysis)
                analysis.add_done_callback(
                    functools.partial(_forget_change_analysis, uri)
                )
                # Shielded: a cancel of this job leaves the analysis running
                # to its end, which is what a close of the document waits for.
                pipeline_result = await asyncio.shield(analysis)
                diags = await loop.run_in_executor(
                    None,
                    compute_diagnostics,
                    server.parser,
                    source,
                    filepath,
                    server.indexer,
                    _get_semantic_model(),
                    pipeline_result,
                )
                server.diagnostic_cache.update_fast(uri, source, diags)
                server.text_document_publish_diagnostics(
                    lsp.PublishDiagnosticsParams(
                        uri=uri, version=doc.version, diagnostics=diags
                    )
                )
            except asyncio.CancelledError:
                logger.debug("Debounced diagnostics task cancelled for %s", uri)
            except Exception:
                logger.warning(
                    "Debounced diagnostics failed for %s", uri, exc_info=True
                )

        _register_task(_debounce_tasks, uri, _debounced())

    @server.feature(lsp.TEXT_DOCUMENT_DID_SAVE)
    async def did_save(params: lsp.DidSaveTextDocumentParams) -> None:
        uri = params.text_document.uri
        _note_set_up(uri)
        filepath = uri_to_path(uri)
        # The saved text is the file's again: the document holds no unsaved text
        ws_ctx = getattr(server, "_workspace_context", None)
        if ws_ctx is not None and hasattr(ws_ctx, "unsaved_overlay"):
            ws_ctx.unsaved_overlay.drop(filepath)
        doc = server.workspace.get_text_document(uri)
        source = doc.source or ""
        # The save analyses the same text, so the edit's pending change job
        # goes: in its sleep it never parses, in its worker it never publishes.
        pending = _debounce_tasks.get(uri)
        if pending is not None and not pending.done():
            _record_superseded(filepath, None, "change job")
        _cancel_task(_debounce_tasks, uri)
        diags = await _publish_for_event(uri, filepath, source, "save")
        if diags is None:
            # The save stopped before its publish. A newer save runs its own
            # deep check, and a newer version of the document makes this one's moot.
            return

        doc_version = doc.version

        async def _deep():
            try:
                from ivy_lsp.lsp.commands_helpers import resolve_check_target

                deep_filepath = resolve_check_target(server, filepath, source)
                if deep_filepath is None:
                    # No check target: nothing to check.
                    # Still trigger a diagnostic refresh so pull clients re-request
                    # (previous fast diagnostics may have cached a stale result_id).
                    try:
                        server.workspace_diagnostic_refresh(None)
                    except Exception:
                        logger.warning(
                            "workspace/diagnostic/refresh failed for %s",
                            uri,
                            exc_info=True,
                        )
                    return
                result = await server.ivy.check(deep_filepath, timeout=30.0)
                if result["timed_out"]:
                    StructuredLogAdapter(logger, {}).warning(
                        "Deep diagnostics timed out for %s",
                        deep_filepath,
                        extra={
                            "event": LogEvent(
                                LogCategory.DIAGNOSTIC,
                                "diagnostics",
                                {"filepath": deep_filepath},
                            )
                        },
                    )
                # A check that cannot run or timed out leaves no deep diagnostics.
                # A run of a test reports on every file it includes: the document
                # shows those whose file is its own, and those that name no file.
                if result["cannot_run"] or result["timed_out"]:
                    deep = []
                else:
                    deep = [
                        d.to_lsp()
                        for d in diagnostics_from_run(
                            document_diagnostics(result, filepath)
                        )
                    ]
                server.diagnostic_cache.update_deep(uri, deep)
                _publish_cached(uri, doc_version, diags + deep)
                # Notify pull-mode clients to re-request diagnostics
                try:
                    server.workspace_diagnostic_refresh(None)
                except Exception:
                    logger.debug("workspace/diagnostic/refresh not supported by client")
            except asyncio.CancelledError:
                logger.debug("Deep diagnostics task cancelled for %s", uri)
            except Exception:
                logger.warning(
                    "Deep diagnostics task failed for %s", uri, exc_info=True
                )

        _register_task(_deep_tasks, uri, _deep())

    @server.feature(lsp.TEXT_DOCUMENT_DID_CLOSE)
    def did_close(params: lsp.DidCloseTextDocumentParams) -> None:
        """Forget a closed document, and re-read its disk if it held unsaved text."""
        uri = params.text_document.uri
        filepath = uri_to_path(uri)
        _set_up_marks.pop(uri, None)
        # A closed document holds no unsaved text
        ws_ctx = getattr(server, "_workspace_context", None)
        held_unsaved_text = False
        if ws_ctx is not None and hasattr(ws_ctx, "unsaved_overlay"):
            held_unsaved_text = filepath in ws_ctx.unsaved_overlay.unsaved_paths()
            ws_ctx.unsaved_overlay.drop(filepath)
        change_analyses = set(_change_analyses.get(uri, ()))
        _cancel_task(_debounce_tasks, uri)
        _cancel_task(_deep_tasks, uri)
        # Clear diagnostics for the closed document
        server.diagnostic_cache.invalidate(uri)
        server.text_document_publish_diagnostics(
            lsp.PublishDiagnosticsParams(uri=uri, diagnostics=[])
        )
        if held_unsaved_text and getattr(server, "analysis_pipeline", None):
            _register_task(_disk_rereads, uri, _reread_disk(filepath, change_analyses))

    # -- LSP 3.17 Pull Diagnostics -----------------------------------------

    @server.feature(
        lsp.TEXT_DOCUMENT_DIAGNOSTIC,
        lsp.DiagnosticOptions(
            identifier="ivy",
            inter_file_dependencies=True,
            workspace_diagnostics=True,
        ),
    )
    async def text_document_diagnostic(
        params: lsp.DocumentDiagnosticParams,
    ) -> (
        lsp.RelatedFullDocumentDiagnosticReport
        | lsp.RelatedUnchangedDocumentDiagnosticReport
    ):
        uri = params.text_document.uri
        cache = server.diagnostic_cache

        # Fast path: unchanged
        if params.previous_result_id is not None:
            entry = cache.get(uri)
            if entry is not None and entry.result_id == params.previous_result_id:
                return lsp.RelatedUnchangedDocumentDiagnosticReport(
                    result_id=entry.result_id,
                )

        # Get source (open doc or disk)
        try:
            doc = server.workspace.get_text_document(uri)
            source = doc.source or ""
        except KeyError:
            filepath = uri_to_path(uri)
            try:
                with open(filepath, "r") as f:
                    source = f.read()
            except OSError:
                return lsp.RelatedFullDocumentDiagnosticReport(
                    items=[],
                    result_id="empty",
                )

        filepath = uri_to_path(uri)
        loop = asyncio.get_running_loop()
        pipeline_result = await loop.run_in_executor(
            None,
            _run_pipeline,
            source,
            filepath,
            "pull",
        )
        diags = await loop.run_in_executor(
            None,
            compute_diagnostics,
            server.parser,
            source,
            filepath,
            server.indexer,
            _get_semantic_model(),
            pipeline_result,
        )

        result_id = cache.update_fast(uri, source, diags)
        # Merge cached deep diagnostics if available
        entry = cache.get(uri)
        if entry and entry.deep_diagnostics:
            diags = diags + entry.deep_diagnostics
            result_id = entry.result_id

        return lsp.RelatedFullDocumentDiagnosticReport(
            items=diags,
            result_id=result_id,
        )

    @server.feature(lsp.WORKSPACE_DIAGNOSTIC)
    async def workspace_diagnostic(
        params: lsp.WorkspaceDiagnosticParams,
    ) -> lsp.WorkspaceDiagnosticReport:
        cache = server.diagnostic_cache
        items: list = []

        # Build lookup of previous result IDs
        prev_ids: Dict[str, str] = {}
        for prev in params.previous_result_ids:
            prev_ids[prev.uri] = prev.value

        # Collect URIs: open docs + indexed workspace files
        uris: set = set()
        for doc_uri in server.workspace.text_documents:
            uris.add(doc_uri)
        if server.indexer is not None:
            graph = getattr(server.indexer, "requirement_graph", None)
            for fp in server.indexer.get_all_ivy_file_paths():
                # Skip files not in any test scope (orphans)
                if graph is not None and not graph.get_tests_for_file(fp):
                    continue
                uris.add(f"file://{fp}")

        for uri in sorted(uris):
            prev_rid = prev_ids.get(uri)

            # Unchanged check
            if prev_rid is not None:
                entry = cache.get(uri)
                if entry is not None and entry.result_id == prev_rid:
                    items.append(
                        lsp.WorkspaceUnchangedDocumentDiagnosticReport(
                            uri=uri,
                            version=None,
                            result_id=entry.result_id,
                        )
                    )
                    continue

            # Return cached if available
            cached = cache.get_merged(uri)
            if cached is not None:
                rid, merged = cached
                items.append(
                    lsp.WorkspaceFullDocumentDiagnosticReport(
                        uri=uri,
                        items=merged,
                        version=None,
                        result_id=rid,
                    )
                )
                continue

            # Compute fresh (fallback for uncached files)
            filepath = uri_to_path(uri)
            try:
                doc = server.workspace.get_text_document(uri)
                source = doc.source or ""
            except KeyError:
                try:
                    with open(filepath, "r") as f:
                        source = f.read()
                except OSError:
                    continue

            loop = asyncio.get_running_loop()
            diags = await loop.run_in_executor(
                None,
                compute_diagnostics,
                server.parser,
                source,
                filepath,
                server.indexer,
                _get_semantic_model(),
                None,
            )
            rid = cache.update_fast(uri, source, diags)
            items.append(
                lsp.WorkspaceFullDocumentDiagnosticReport(
                    uri=uri,
                    items=diags,
                    version=None,
                    result_id=rid,
                )
            )

        return lsp.WorkspaceDiagnosticReport(items=items)

    return replay_opens_from_set_up
