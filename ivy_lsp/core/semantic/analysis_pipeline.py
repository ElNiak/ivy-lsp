"""Three-tier analysis pipeline orchestrator.

Tier 1 (syntactic, target <50ms): structural checks + RFC annotation parsing
Tier 2 (AST-enriched, target <200ms): parser + type info + requirement extraction
Tier 3 (compiler): full compiler analysis. Its submission runs on the calling
thread -- on a save, the save's analysis thread; only the compile (a
subprocess) and its delivery (the submission's waiter thread) run in the
background.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import as_completed
from dataclasses import dataclass, field
from statistics import fmean
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Set,
    Tuple,
)

from ivy_lsp.infra.observability import get_logger

if TYPE_CHECKING:
    from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel

from ivy_lsp.core.adapters.protocols import (
    IAstEnrichmentAdapter,
    ICompilerAdapter,
    IParserAdapter,
)
from ivy_lsp.core.compilation.ir import COMPILE_CAUSES, COMPILE_MARKERS
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import SymbolNode, TypeNode
from ivy_lsp.core.semantic.rfc_annotations import parse_file_rfc_annotations
from ivy_lsp.core.semantic.summaries import (
    DEGRADATION_CAUSES,
    format_by_cause,
    summary_level,
)
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import LogCategory, log_phase, timed_phase
from ivy_lsp.infra.observability.core import (
    ContextCopyingExecutor,
    OpenPhase,
    waits_scope,
)

logger = get_logger(__name__)


_T3_MAX_RESULTS = 100

# Seconds per compile while no bulk T3 run has measured one: map #9 research
# 02's ~3 s per real compile (served / time / slots), measured on compiles that
# all failed on the flat staging root (30 r3).  It yields to the measured mean
# after the first run with a real compile (69 Q1).
_BULK_T3_SEED_S = 3.0

# Why a bulk T3 run stops submitting when a submission stalls (30 r2).
_BULK_T3_STALL_REASON = "queue stalled"

# Longest wait between two reads of the cancel event while the window is full.
_BULK_T3_WINDOW_POLL_S = 0.5


def _text_digest(text: str) -> str:
    """Return the digest a file's row-text record holds for an analysed *text*.

    The index's own content hash, so the two agree on what the same text is.
    """
    from ivy_lsp.core.indexer.scope_manager import content_hash

    return content_hash(text)


class _CancelSignal(Protocol):
    """What a bulk Tier 1/Tier 2 pass reads to know it must stop."""

    def is_set(self) -> bool:
        """Return True once the pass must stop."""
        ...


class _EitherSet:
    """Set once any of its events is: a pass's own cancel or the server's."""

    def __init__(self, *events: Optional[threading.Event]) -> None:
        """Keep the events given, leaving out None."""
        self._events = [event for event in events if event is not None]

    def is_set(self) -> bool:
        """Return True once any of the events is set."""
        return any(event.is_set() for event in self._events)


@dataclass
class Tier3FileResult:
    """Per-file result of a Tier 3 compilation."""

    filepath: str
    success: bool
    completed_at: float
    duration: float
    error_message: Optional[str] = None
    # Record-only: a value from COMPILE_MARKERS when the compile manager
    # withdrew the result itself, else None.
    marker: Optional[str] = None
    # The compile manager's order of the submission this result was
    # delivered for, comparable only between rows of one file; None when no
    # manager delivered it.
    submission_order: Optional[int] = None


@dataclass
class BulkAnalysisResult:
    """Result of a bulk T1+T2 analysis run.

    Counting is per file: a file is *failed* when it did not complete every
    requested stage, and carries exactly one cause from
    :data:`DEGRADATION_CAUSES` plus the joined per-stage details.

    ``total`` counts the files the run works on, every one of which gets T1;
    ``t2_total`` counts those of them that also get T2.
    """

    total: int = 0
    attempted: int = 0
    t1_completed: int = 0
    t2_completed: int = 0
    t2_total: int = 0
    failures: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    cancelled: bool = False

    def record_failure(self, filepath: str, cause: str, detail: str) -> None:
        """Record a failure for *filepath*, keeping one entry per file.

        A file that fails again keeps its first cause and gains the new stage
        detail (``"T2-parse: ...; T2: ..."``).
        """
        if cause not in DEGRADATION_CAUSES:
            raise ValueError(f"cause {cause!r} not in {DEGRADATION_CAUSES}")
        previous = self.failures.get(filepath)
        if previous is None:
            self.failures[filepath] = (cause, detail)
        else:
            self.failures[filepath] = (previous[0], f"{previous[1]}; {detail}")

    @property
    def failed(self) -> int:
        """Number of files that did not complete every requested stage."""
        return len(self.failures)

    @property
    def by_cause(self) -> Dict[str, int]:
        """Failure counts per cause, in vocabulary order, zeros omitted."""
        counts = Counter(cause for cause, _ in self.failures.values())
        return {c: counts[c] for c in DEGRADATION_CAUSES if counts[c]}

    @property
    def errors(self) -> List[Tuple[str, str]]:
        """One ``(filepath, detail)`` entry per failed file."""
        return [(fp, detail) for fp, (_, detail) in self.failures.items()]

    def stage_counts(self) -> Dict[str, int]:
        """Return ``{attempted, succeeded, failed}`` for the ``t1t2`` stage."""
        return {
            "attempted": self.attempted,
            "succeeded": self.attempted - self.failed,
            "failed": self.failed,
        }


def render_bulk_summary(data: Dict[str, Any]) -> str:
    """Render the human line of the bulk T1/T2 record from its ``data``.

    Args:
        data: The record's data: ``total``, ``t1_completed``, ``t2_requested``,
            ``t2_completed``, ``t2_total`` (the files that get T2), ``failed``
            and ``cancelled``.

    Returns:
        The ``Bulk analysis finished: ...`` line: T1 over ``total``, T2 over
        ``t2_total``.
    """
    total = data["total"]
    t2 = (
        f"T2 {data['t2_completed']}/{data['t2_total']}"
        if data["t2_requested"]
        else "T2 not attempted"
    )
    return (
        f"Bulk analysis finished: T1 {data['t1_completed']}/{total}, {t2}, "
        f"{data['failed']} errors, cancelled={data['cancelled']}"
    )


def render_sweep_summary(data: Dict[str, Any]) -> str:
    """Render the human line of a Tier 1 sweep's record from its ``data``.

    A start or a Re-index sweeps its covered files through Tier 1 beside the
    deep index; its line names the sweep, so it is never read as the bulk pass.

    Args:
        data: The record's data: ``total``, ``t1_completed``, ``failed`` and
            ``cancelled``.

    Returns:
        The ``Tier 1 sweep finished: ...`` line: T1 over ``total``.
    """
    return (
        f"Tier 1 sweep finished: T1 {data['t1_completed']}/{data['total']}, "
        f"{data['failed']} errors, cancelled={data['cancelled']}"
    )


def render_bulk_t3_summary(data: Dict[str, Any]) -> str:
    """Render the human line of the bulk T3 record from its ``data``.

    Args:
        data: The record's data: ``total``, ``attempted``, ``succeeded``,
            ``failed``, ``cache_hits`` (the completions the compile cache
            served, a count beside the others and never a cause),
            ``by_cause`` (keys from :data:`COMPILE_CAUSES`), ``duration_s``,
            ``stale_final`` and, optionally, ``aborted`` (the reason
            submission stopped, or None).

    Returns:
        The ``Bulk T3 compilation finished: ...`` line, e.g. ``238 ok, 0
        failed of 238 attempted (cache_hits 238) in 4.1 s``.  ``attempted``
        reads ``N of M`` only when fewer than ``total`` files were attempted,
        ``(cache_hits N)`` follows it on every line, and ``, aborted:
        <reason>`` ends it when the run was aborted.
    """
    marker = " (stale final)" if data["stale_final"] else ""
    digest = format_by_cause(data["by_cause"], COMPILE_CAUSES)
    failed = f"{data['failed']} failed" + (f" ({digest})" if digest else "")
    attempted = (
        f"{data['attempted']} of {data['total']}"
        if data["attempted"] < data["total"]
        else f"{data['attempted']}"
    )
    line = (
        f"Bulk T3 compilation finished{marker}: {data['succeeded']} ok, {failed} "
        f"of {attempted} attempted (cache_hits {data['cache_hits']}) "
        f"in {data['duration_s']} s"
    )
    aborted = data.get("aborted")
    if aborted:
        line += f", aborted: {aborted}"
    return line


def format_estimate(files: int, workers: int, per_file_s: float) -> str:
    """Render the bulk T3 estimate, e.g. ``est. 357 s at 2 workers × 3.0 s``.

    Args:
        files: The files expected to compile (those without a live cache
            entry).
        workers: Compiles that run at once.
        per_file_s: Seconds per compile: the last measured mean, or the seed.

    Returns:
        ``est. <files × per_file_s ÷ workers, rounded> s at <workers>
        worker(s) × <per_file_s, one decimal> s``.
    """
    unit = "worker" if workers == 1 else "workers"
    return (
        f"est. {round(files * per_file_s / workers)} s at {workers} {unit} "
        f"× {per_file_s:.1f} s"
    )


def _compile_failure_cause(filepath: str, ir: Any) -> str:
    """Return the compile cause of a failed bulk T3 result.

    ``CompilerManager`` sets one on every failure path.  A failed result that
    arrives without one is still a failed compile, so it counts as
    ``compile_error`` -- at WARNING, since a producer skipped the rule.
    """
    cause = getattr(ir, "cause", None)
    if isinstance(cause, str) and cause in COMPILE_CAUSES:
        return cause
    logger.warning(
        "Bulk T3 result for %s failed without a compile cause (%r); "
        "counted as compile_error",
        filepath,
        cause,
    )
    return "compile_error"


@dataclass
class _TierState:
    """Consolidated state for a single analysis tier."""

    running: bool = False
    total: int = 0
    completed: int = 0
    cancelled: bool = False
    current_file: Optional[str] = None
    last_file: Optional[str] = None
    last_completed_at: Optional[float] = None
    pending: int = 0


@dataclass
class _BulkCompileRun:
    """Counters of one bulk T3 run, guarded by the pipeline's ``_state_lock``.

    ``submitted`` is the run's *attempted*: files handed to the compiler.
    Each completion is a success or exactly one cause from
    :data:`COMPILE_CAUSES`, so ``failed == sum(by_cause.values())``.
    ``cache_hits`` counts the completions the compile cache served; each of
    them is also counted as a success or under its cause.
    """

    total: int
    started: float
    submitted: int = 0
    completed: int = 0
    succeeded: int = 0
    cache_hits: int = 0
    by_cause: Counter[str] = field(default_factory=Counter)
    cancelled: bool = False
    # A queue_timeout result arrived; submission stops at the next file.
    stalled: bool = False
    # Why submission stopped early on its own (not a cancel), else None.
    aborted: Optional[str] = None
    submission_done: bool = False
    final_fired: bool = False
    last_notify: float = 0.0
    # The start line's estimate payload, set before the first submission.
    estimate: Optional[Dict[str, Any]] = None
    # compile_duration of each real compile delivered to this run.
    durations: List[float] = field(default_factory=list)

    @property
    def failed(self) -> int:
        """Completions that did not succeed."""
        return self.completed - self.succeeded

    def count(self, cause: Optional[str]) -> None:
        """Count one completion: a success when *cause* is None."""
        self.completed += 1
        if cause is None:
            self.succeeded += 1
        else:
            self.by_cause[cause] += 1

    def claim_final(self) -> bool:
        """Return True exactly once: submission ended and every file completed.

        The test and the claim are one call, made under ``_state_lock``, so a
        callback and the after-loop check can never both finish the run.
        """
        if self.final_fired or not self.submission_done:
            return False
        if self.completed != self.submitted:
            return False
        self.final_fired = True
        return True

    def summary(self, stale_final: bool) -> Dict[str, Any]:
        """Return the summary record's data, with the duration measured now."""
        return {
            "attempted": self.submitted,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "cache_hits": self.cache_hits,
            "by_cause": {
                c: self.by_cause[c] for c in COMPILE_CAUSES if self.by_cause[c]
            },
            "duration_s": round(time.monotonic() - self.started, 1),
            "cancelled": self.cancelled,
            "total": self.total,
            "stale_final": stale_final,
            "aborted": self.aborted,
        }


def _lexer_tier_nodes(source: str, filepath: str) -> List[Any]:
    """The model's nodes for the rows the lexer tier reads of a text Ivy cannot parse.

    The rows are read and converted as an index build reads and converts them
    (``TieredExtractor`` without its parser tier, then
    :func:`~ivy_lsp.core.parsing.symbol_to_model.populate_model_from_symbols`),
    so a live model and a stored one hold the same declarations of the file.

    Args:
        source: The file's text.
        filepath: Its absolute path.

    Returns:
        The nodes, labelled ``tier2``; none when no tier reads any.
    """
    from ivy_lsp.core.parsing.symbol_to_model import populate_model_from_symbols
    from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

    extraction = TieredExtractor(skip_tier1=True).extract(source, filepath)
    scratch = SemanticModel()
    populate_model_from_symbols(
        scratch, extraction.symbols, filepath, extraction.tier_used
    )
    return scratch.get_nodes_in_file(filepath)


class AnalysisPipeline:
    """Orchestrates the three analysis tiers feeding into a SemanticModel."""

    def __init__(
        self,
        model: SemanticModel,
        parser_adapter: IParserAdapter,
        enrichment_adapter: IAstEnrichmentAdapter,
        compiler_adapter: ICompilerAdapter,
        compiler_manager: Any = None,
        # (filepath, saved text) -> the file Tier 3 compiles, or None for none.
        test_file_resolver: Optional[Callable[[str, str], Optional[str]]] = None,
        # () -> the requirement graph the indexer holds now, or None.
        graph_provider: Optional[Callable[[], Optional[ScopedRequirementModel]]] = None,
        notification_callback: Optional[Callable[..., None]] = None,
    ) -> None:
        """Initialize pipeline with adapters and empty tier state.

        The pipeline holds no requirement graph: *graph_provider* is asked
        for the current one at each use, so a graph that replaced an earlier
        one is the graph a compile enriches and a bulk pass filters by.
        """
        self._model = model
        self._parser = parser_adapter
        self._enrichment = enrichment_adapter
        self._compiler = compiler_adapter
        self._compiler_manager = compiler_manager
        self._test_file_resolver = test_file_resolver
        self._graph_provider = graph_provider
        self._notification_callback = notification_callback
        self._tier1_files: set[str] = set()
        self._tier2_files: set[str] = set()
        # Lock protecting _tier1_files, _tier2_files, the _TierState
        # instances (_tier3, _bulk, _bulk_compile) and the bulk compile's
        # skip reason, which are written from background threads and read
        # from the LSP main thread.
        self._state_lock = threading.Lock()
        self._tier3_results: OrderedDict[str, Tier3FileResult] = OrderedDict()
        self._tier3 = _TierState()
        self._bulk = _TierState()
        # Bulk compilation state (workspace-wide T3)
        self._bulk_compile = _TierState()
        # Why the start-up bulk T3 run was skipped, or None.
        self._bulk_compile_skip_reason: Optional[str] = None
        # Mean compile_duration of the real compiles of the last bulk T3 run
        # that had any; None until then.  In memory only, never persisted.
        self._compile_mean_s: Optional[float] = None
        # The running bulk Tier 1/Tier 2 pass, if any: its own cancel signal
        # and the event it sets once it has left its loop.
        self._bulk_pass_lock = threading.Lock()
        self._bulk_pass: Optional[Tuple[threading.Event, threading.Event]] = None
        # Set once a re-index has restarted the record: from then on no file
        # is on record as a stored index's, whatever the server started from.
        self._record_restarted = False
        # The latest bulk pass's failures of the files it could not give Tier 1,
        # by real path: (cause, detail). A pass replaces it whole as it ends; a
        # file leaves it once any analysis gives it Tier 1, and reset_tracking
        # clears it.
        self._failures: Dict[str, Tuple[str, str]] = {}

    def _current_graph(self) -> Optional[ScopedRequirementModel]:
        """Return the requirement graph the indexer holds now, or None."""
        return self._graph_provider() if self._graph_provider is not None else None

    def mark_files_analyzed(self, filepaths: Set[str]) -> None:
        """Mark files as already analyzed (e.g. from offline cache)."""
        # Resolving touches the disk, so it runs outside the lock.
        real = {os.path.realpath(path) for path in filepaths} if self._failures else ()
        with self._state_lock:
            self._tier1_files.update(filepaths)
            self._tier2_files.update(filepaths)
            for path in real:
                self._failures.pop(path, None)

    def invalidate_files(self, filepaths: Set[str]) -> None:
        """Remove files from tracking sets so they are re-analyzed."""
        with self._state_lock:
            self._tier1_files -= filepaths
            self._tier2_files -= filepaths

    def reset_tracking(self) -> None:
        """Clear all tracking sets and the latest pass's failures.

        The bulk pass calls it when it falls back to a full re-analysis.
        """
        with self._state_lock:
            self._tier1_files.clear()
            self._tier2_files.clear()
            self._failures.clear()

    def restart_tracking(self) -> None:
        """Stop the running bulk Tier 1/Tier 2 pass, then clear the record.

        The running pass is cancelled and waited for until it has left its
        loop, so no file it analyses is marked after the record is cleared,
        and the next pass analyses every file it is given through T1, and
        every one in a test scope through T2: a semantic model the server
        started from a stored index no longer lets it skip any
        (:meth:`record_restarted`).
        """
        self._stop_running_bulk_pass()
        with self._state_lock:
            self._record_restarted = True
        self.reset_tracking()

    def record_restarted(self) -> bool:
        """Return whether a re-index has restarted the record since the start."""
        with self._state_lock:
            return self._record_restarted

    def _stop_running_bulk_pass(self) -> None:
        """Cancel the running bulk pass, if any, and wait for it to leave its loop."""
        with self._bulk_pass_lock:
            running = self._bulk_pass
        if running is not None:
            cancel, left = running
            cancel.set()
            left.wait()

    def is_file_analyzed(self, filepath: str) -> bool:
        """Return whether *filepath* is still marked as analysed through Tier 2.

        False once the file has been invalidated or the tracking reset: its
        next analysis is then owed, and nothing should stand in for it.
        """
        with self._state_lock:
            return filepath in self._tier2_files

    def unanalysed_files(self, filepaths: Iterable[str], tier: int) -> List[str]:
        """Return the given files not on record as analysed through *tier*.

        The record holds each path in the form its analysis received it, so
        both sides are compared by real path: a file recorded through a
        symlink counts as analysed under its real path, and the reverse.

        Args:
            filepaths: The files to look up, in any path form.
            tier: 1 for the Tier 1 record, 2 for the Tier 2 record.

        Returns:
            The given paths, as given and in their order, whose real path the
            tier's record does not hold.

        Raises:
            ValueError: If *tier* is neither 1 nor 2.
        """
        if tier not in (1, 2) or isinstance(tier, bool):
            raise ValueError(f"tier must be 1 or 2, not {tier!r}")
        with self._state_lock:
            recorded = set(self._tier1_files if tier == 1 else self._tier2_files)
        # Resolving touches the disk, so it runs outside the lock.
        analysed = {os.path.realpath(path) for path in recorded}
        return [path for path in filepaths if os.path.realpath(path) not in analysed]

    def failed_files(self, filepaths: Iterable[str]) -> Dict[str, str]:
        """Return the given files whose Tier 1 the latest bulk pass failed.

        A file is named until an analysis gives it Tier 1 or a re-index clears
        the record: the next start would fail it the same way unless it changes.
        Both sides are compared by real path, as :meth:`unanalysed_files` does.

        Args:
            filepaths: The files to look up, in any path form.

        Returns:
            Each such file, as given, mapped to its cause (one of
            :data:`DEGRADATION_CAUSES`), in the given order.
        """
        with self._state_lock:
            failures = dict(self._failures)
        if not failures:
            return {}
        failed = {}
        for path in filepaths:
            failure = failures.get(os.path.realpath(path))
            if failure is not None:
                failed[path] = failure[0]
        return failed

    def counted_text_off_disk(self) -> List[str]:
        """Return the files whose rows were made from text the disk no longer holds.

        Each file's record says what its rows were last made from: the text an
        analysis read, or the file a stored index was built from. The disk is
        read now, as the bulk pass reads it, and compared with that record. A
        file that cannot be read as text is included; one with no record never is.

        Returns:
            The files' paths, sorted.
        """
        from ivy_lsp.infra.utils.hashing import content_unchanged

        differing = []
        for filepath, (kind, digest) in sorted(self._model.row_texts().items()):
            if kind == "bytes":
                same = content_unchanged(filepath, digest)
            else:
                try:
                    with open(filepath) as f:
                        same = _text_digest(f.read()) == digest
                except (OSError, UnicodeDecodeError):
                    same = False
            if not same:
                differing.append(filepath)
        return differing

    def _files_in_any_scope(self, filepaths: List[str]) -> List[str]:
        """Filter to files in at least one test scope's include_closure.

        The scopes are those of the graph the indexer holds when this is
        called. When there is no graph, returns all files unchanged.
        """
        graph = self._current_graph()
        if graph is None:
            return filepaths
        return [f for f in filepaths if graph.get_tests_for_file(f)]

    # -- Tier 1 ----------------------------------------------------------------

    def run_tier1(self, source: str, filepath: str) -> List[Any]:
        """Immediate syntactic analysis (<50ms, no ivy dep).

        - Parse RFC annotations from comments
        - Feed into model.update_file at tier1

        Returns the parsed RFC annotation nodes so callers can pass them
        to run_tier2 via the *rfc_annotations* kwarg, avoiding a redundant
        re-parse of the same source text.
        """
        with timed_phase(
            logger,
            category=LogCategory.PERFORMANCE,
            phase="tier1",
            name="analysis_tier1",
            channel="analysis",
            payload={"filepath": filepath},
        ):
            # RFC annotation parsing from comments
            annotations = parse_file_rfc_annotations(source, filepath)

            self._model.update_file(
                filepath,
                list(annotations),
                [],
                "tier1",
                text_digest=_text_digest(source),
            )
        real = os.path.realpath(filepath)
        with self._state_lock:
            self._tier1_files.add(filepath)
            self._failures.pop(real, None)
        log_phase(
            logger,
            category=LogCategory.MILESTONE,
            phase="tier1",
            message="Tier 1 complete",
            data={"filepath": filepath, "annotations": len(annotations)},
            level=logging.INFO,
        )
        logger.debug("Tier 1 complete for %s: %d nodes", filepath, len(annotations))
        return annotations

    # -- Tier 2 ----------------------------------------------------------------

    def run_tier2(
        self,
        source: str,
        filepath: str,
        *,
        parse_result: Any = None,
        rfc_annotations: Optional[List[Any]] = None,
        handed_parse: Optional[Dict[str, float]] = None,
    ) -> Any:
        """AST-enriched analysis (<200ms, ivy parser).

        - Parse with parser_adapter, unless *parse_result* is handed in: a
          handed parse is used as it is, a failed one included, so a text
          that does not parse is not parsed a second time
        - A text the parser fails on keeps the rows the lexer tier reads of it
          (:func:`_lexer_tier_nodes`), as the stored index does, since Tier 2's
          nodes replace the file's Tier 1 ones
        - Extract type info with enrichment_adapter
        - Include RFC annotations (reused from T1 via *rfc_annotations*, or
          re-parsed if not provided)
        - Feed into model.update_file at tier2

        The timed record says whether the parse was handed or Tier 2's own,
        and carries *handed_parse* (a handed parse's ``parse_ms`` and
        ``parse_lock_ms``, measured by the caller that parsed).

        Returns the ParseResult so callers can reuse it (avoiding double parse).
        """
        with timed_phase(
            logger,
            category=LogCategory.PERFORMANCE,
            phase="tier2",
            name="analysis_tier2",
            channel="analysis",
            payload={
                "filepath": filepath,
                "parse": "own" if parse_result is None else "handed",
                **(handed_parse or {}),
            },
        ):
            nodes: List[Any] = []

            if parse_result is not None:
                result = parse_result
            else:
                result = self._parser.parse(source, filepath)

            if not result.success or result.ast is None:
                logger.debug(
                    "Tier 2 parse failure for %s: the lexer tier's rows", filepath
                )
                nodes.extend(_lexer_tier_nodes(source, filepath))
            if result.success and result.ast is not None:
                from ivy_lsp.core.parsing.symbol_to_model import _node_id

                # Extract type info
                type_annotations = self._enrichment.extract_type_info(
                    result.ast, filepath, source
                )
                for ta in type_annotations:
                    # An annotation's line is 0-based, a node's 1-based. An
                    # annotation's 0 is taken as unknown, and a node's 0 says so
                    # too: the first line is ``#lang``'s, and a declaration there,
                    # in a text without ``#lang``, counts as unknown with them.
                    line = ta.line + 1 if ta.line else 0
                    if ta.is_enum or ta.sort_name not in ("action", "module"):
                        node: Any = TypeNode(
                            id=_node_id(filepath, line, ta.qualified_name, "type"),
                            name=ta.name,
                            qualified_name=ta.qualified_name,
                            file=filepath,
                            line=line,
                            sort_name=ta.sort_name,
                            is_enum=ta.is_enum,
                            variants=ta.variants,
                            tier="tier2",
                        )
                    else:
                        # An action and a module have no sort name, as the
                        # converter writes them; the annotation's only marks
                        # the kind.
                        node = SymbolNode(
                            id=_node_id(filepath, line, ta.qualified_name, "symbol"),
                            name=ta.name,
                            qualified_name=ta.qualified_name,
                            kind=ta.sort_name,
                            file=filepath,
                            line=line,
                            sort_name=None,
                            arity=ta.arity,
                            params=ta.params,
                            return_sort=ta.return_sort,
                            tier="tier2",
                        )
                    nodes.append(node)

            # Reuse RFC annotations from T1 when provided; otherwise re-parse.
            if rfc_annotations is not None:
                annotations = rfc_annotations
            else:
                annotations = parse_file_rfc_annotations(source, filepath)
            for ann in annotations:
                nodes.append(ann)

            self._model.update_file(
                filepath, nodes, [], "tier2", text_digest=_text_digest(source)
            )
        with self._state_lock:
            self._tier2_files.add(filepath)
        log_phase(
            logger,
            category=LogCategory.MILESTONE,
            phase="tier2",
            message="Tier 2 complete",
            data={"filepath": filepath, "nodes": len(nodes)},
            level=logging.INFO,
        )
        logger.debug("Tier 2 complete for %s: %d nodes", filepath, len(nodes))
        return result

    # -- Tier 3 ----------------------------------------------------------------

    def run_tier3_background(self, source: str, filepath: str) -> None:
        """Submit the Tier 3 compile of one file.

        The on-save compile of one file: ``_tier3.running`` and
        ``_tier3.current_file`` name it while it runs.  It is a single
        submission outside the bulk run's window.

        The submission -- its order, the disk read, the include-closure walk,
        the cache lookup, and a served cache hit's callback -- runs on the
        calling thread, which on a save is the save's analysis thread. Only
        the compile (a subprocess) and its delivery (the submission's waiter
        thread) run in the background; a compiler without
        ``compile_background`` compiles on the calling thread too. An error
        raised on the calling thread is logged at WARNING with its traceback
        and does not propagate, so :meth:`analyze` still returns the save's
        Tier 2 result. A callback that raises on the waiter thread is the
        compiler manager's to log.

        Args:
            source: The Ivy source text to analyze.
            filepath: Absolute path to the source file.
        """
        from ivy_lsp.core.adapters.protocols import CompileResult

        t3_start = time.time()

        def _on_result(result: CompileResult) -> None:
            t3_end = time.time()
            duration = t3_end - t3_start
            completed_at = t3_end

            try:
                # A withdrawn result keeps its marker record below, whatever
                # its closure did; any other result whose closure or file on
                # disk changed is stale, and nothing is recorded or taken
                # from it.
                if result.marker is None and result.closure_changed:
                    logger.debug(
                        "Tier 3 result for %s not recorded: its include closure "
                        "or its file on disk changed while it compiled",
                        filepath,
                    )
                    return
                if not result.success:
                    error_msgs = [e.message for e in result.errors]
                    logger.debug(
                        "Tier 3 compilation failed for %s: %s",
                        filepath,
                        error_msgs,
                    )
                    self._record_tier3_result(
                        filepath,
                        success=False,
                        submission_order=result.submission_order,
                        completed_at=completed_at,
                        duration=duration,
                        error_message=(
                            "; ".join(error_msgs) if error_msgs else "Unknown error"
                        ),
                        marker=result.marker,
                    )
                    return
                # Give the requirement graph the actions only a compile finds,
                # from the record this compile delivered: an entry looked up by
                # path may hold another compile's record.
                graph = self._current_graph()
                if result.ir is not None and graph is not None:
                    try:
                        from ivy_lsp.core.compilation.graph_enrichment import (
                            enrich_requirement_graph,
                        )

                        enrich_requirement_graph(graph, result.ir)
                    except Exception:
                        logger.warning(
                            "Tier 3 enrichment failed for %s", filepath, exc_info=True
                        )

                # A compile writes nothing into the semantic model. Its record
                # describes the whole compiled module, not this file, so rows
                # made from it could not follow the file's content. Do NOT
                # call model.update_file(filepath, ..., "tier3") here, not even
                # with an empty batch: update_file() ranks tier3 highest, so
                # the call would delete every tier1/tier2 node for the file --
                # including RFC annotations -- and neither analysis tier could
                # replace a row written at that rank. The compile's record
                # stays in the compiler manager, and Tier 3 completion is
                # recorded below via _record_tier3_result().
                self._record_tier3_result(
                    filepath,
                    success=True,
                    submission_order=result.submission_order,
                    completed_at=completed_at,
                    duration=duration,
                )
                logger.debug("Tier 3 complete for %s (%.2fs)", filepath, duration)
            finally:
                with self._state_lock:
                    self._tier3.running = False
                    self._tier3.current_file = None

        with self._state_lock:
            self._tier3.running = True
            self._tier3.current_file = filepath

        try:
            if hasattr(self._compiler, "compile_background"):
                self._compiler.compile_background(source, filepath, _on_result)
            else:
                # Synchronous fallback
                _on_result(self._compiler.compile(source, filepath))
        except Exception:
            # Clearing the flags is idempotent, so it is harmless when
            # _on_result's finally already cleared them.
            with self._state_lock:
                self._tier3.running = False
                self._tier3.current_file = None
            logger.warning("Tier 3 submission failed for %s", filepath, exc_info=True)

    # -- Bulk T1+T2 analysis ---------------------------------------------------

    def run_bulk_t1_t2(
        self,
        filepaths: List[str],
        progress_callback: Optional[Callable[[int, int, Optional[str]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        include_t2: bool = True,
        sweep: bool = False,
    ) -> BulkAnalysisResult:
        """Run T1 (and optionally T2) analysis on a batch of files.

        Designed for background pre-population of the semantic model after
        deep indexing completes.  Each file is processed independently;
        errors are recorded but never crash the batch.

        Every given file not yet analysed through T1 gets T1; with
        *include_t2*, a given file in some test scope's include closure not
        yet analysed through T2 gets T1 then T2.  The pass works on those
        files, in the given order, and its progress counts them.

        When ``IVY_LSP_BULK_WORKERS`` > 1 (default 4), T1 analysis runs
        in a thread pool for ~2-4x speedup.  T2 remains sequential
        because the Ivy parser may have global state.

        One pass runs at a time: a pass asked for while another runs cancels
        it, and waits for it to leave its loop before choosing its files. A
        sweep is the exception: it gives way to the running pass instead.

        Args:
            filepaths: Absolute paths to ``.ivy`` files.
            progress_callback: Called after each file with (completed, total,
                current_file).
            cancel_event: If set, the batch aborts early. A newer pass stops
                it too.
            include_t2: When *False*, only T1 runs (~5x faster), on every
                given file.
            sweep: When *True*, the pass is a start's or a Re-index's Tier 1
                sweep, run beside the deep index with *include_t2* False. Asked
                for while another pass runs, it gives way: it analyses
                nothing, leaves the record and its failures alone, and logs no
                row. Its row and summary are named ``tier1_sweep``, so a start
                still logs one ``run_bulk_t1_t2`` row.

        Returns:
            A :class:`BulkAnalysisResult` summarising outcomes. Its failures
            of the files it could not give Tier 1 stay on record after the
            pass (:meth:`failed_files`), replacing the previous pass's. A
            sweep that gave way returns an empty result.
        """
        own_cancel = threading.Event()
        left = threading.Event()
        if not self._take_over_bulk_pass(own_cancel, left, give_way=sweep):
            logger.info(
                "Tier 1 sweep not started: an analysis pass is running, and it "
                "covers the files"
            )
            return BulkAnalysisResult()
        try:
            return self._run_bulk_pass(
                filepaths,
                progress_callback,
                _EitherSet(own_cancel, cancel_event),
                include_t2,
                sweep,
            )
        finally:
            left.set()
            with self._bulk_pass_lock:
                if self._bulk_pass is not None and self._bulk_pass[0] is own_cancel:
                    self._bulk_pass = None

    def _take_over_bulk_pass(
        self, cancel: threading.Event, left: threading.Event, give_way: bool = False
    ) -> bool:
        """Make this pass the running one; stop and wait for the one it replaces.

        Args:
            cancel: The event that stops this pass.
            left: Set once this pass has left its loop.
            give_way: When *True*, a pass already running is left to run, and
                this one does not become the running one.

        Returns:
            Whether this pass is now the running one.
        """
        with self._bulk_pass_lock:
            previous = self._bulk_pass
            if previous is not None and give_way:
                return False
            self._bulk_pass = (cancel, left)
        if previous is not None:
            previous[0].set()
            previous[1].wait()
        return True

    def _run_bulk_pass(
        self,
        filepaths: List[str],
        progress_callback: Optional[Callable[[int, int, Optional[str]], None]],
        cancel_event: _CancelSignal,
        include_t2: bool,
        sweep: bool,
    ) -> BulkAnalysisResult:
        """One bulk T1/T2 pass or Tier 1 sweep; :meth:`run_bulk_t1_t2` describes it."""
        started = time.monotonic()
        with timed_phase(
            logger,
            category=LogCategory.PERFORMANCE,
            phase="sweep" if sweep else "bulk",
            name="tier1_sweep" if sweep else "run_bulk_t1_t2",
            channel="analysis",
            payload={"files": len(filepaths), "include_t2": include_t2},
        ):
            with self._state_lock:
                t1_done = set(self._tier1_files)
                t2_done = set(self._tier2_files)
            t1_files = {f for f in filepaths if f not in t1_done}
            t2_files: Set[str] = set()
            if include_t2:
                t2_files = {
                    f
                    for f in self._files_in_any_scope(list(filepaths))
                    if f not in t2_done
                }
            remaining = [f for f in filepaths if f in t1_files or f in t2_files]
            if len(t2_files) < len(filepaths) or len(t1_files) < len(filepaths):
                # Every file the pass works on runs Tier 1, a Tier 2 file
                # already on record through Tier 1 included.
                logger.info(
                    "Scope filtering: %d/%d files in test scopes get Tier 2; "
                    "%d files get Tier 1",
                    len(t2_files),
                    len(filepaths),
                    len(remaining),
                )
            with self._state_lock:
                self._bulk.running = True
                self._bulk.total = len(remaining)
                self._bulk.completed = 0

            result = BulkAnalysisResult(total=len(remaining), t2_total=len(t2_files))

            num_workers = get_config().bulk_workers
            try:
                if num_workers > 1 and len(remaining) > 3:
                    self._run_bulk_parallel_t1(
                        remaining,
                        result,
                        progress_callback,
                        cancel_event,
                        t2_files,
                    )
                else:
                    self._run_bulk_sequential(
                        remaining,
                        result,
                        progress_callback,
                        cancel_event,
                        t2_files,
                    )
            finally:
                with self._state_lock:
                    self._bulk.running = False
        self._keep_failures(result)

        data: Dict[str, Any] = {
            **result.stage_counts(),
            "by_cause": result.by_cause,
            "duration_s": round(time.monotonic() - started, 1),
            "cancelled": result.cancelled,
            "total": result.total,
            "t1_completed": result.t1_completed,
            "t2_completed": result.t2_completed,
            "t2_total": result.t2_total,
            "t2_requested": include_t2,
        }
        log_phase(
            logger,
            category=LogCategory.MILESTONE,
            phase="sweep" if sweep else "bulk",
            message=render_sweep_summary(data) if sweep else render_bulk_summary(data),
            data=data,
            level=summary_level(result.failed),
        )
        return result

    def _keep_failures(self, result: BulkAnalysisResult) -> None:
        """Make *result*'s failures the record :meth:`failed_files` reads.

        Only the files still without Tier 1 are kept: a file whose Tier 1
        passed and whose Tier 2 failed is analysed, and no start fails it again.
        The pass's own Tier 1 marks carry the paths it was given, so they are
        compared as given. It runs before the pass is known to have left its
        loop, so a :meth:`restart_tracking` clear always comes after it.
        """
        # Resolving touches the disk, so it runs outside the lock.
        failures = {
            os.path.realpath(path): (path, failure)
            for path, failure in result.failures.items()
        }
        with self._state_lock:
            self._failures = {
                real: failure
                for real, (path, failure) in failures.items()
                if path not in self._tier1_files
            }

    def _bulk_progress_tick(
        self,
        idx: int,
        total: int,
        filepath: str,
        progress_callback: Optional[Callable[[int, int, Optional[str]], None]],
    ) -> None:
        """Update bulk progress counter and invoke callback."""
        with self._state_lock:
            self._bulk.completed = idx + 1
        if progress_callback is not None:
            try:
                progress_callback(idx + 1, total, filepath)
            except Exception:
                logger.warning("Progress callback failed", exc_info=True)

    def _run_bulk_sequential(
        self,
        remaining: List[str],
        result: BulkAnalysisResult,
        progress_callback: Optional[Callable[[int, int, Optional[str]], None]],
        cancel_event: Optional[_CancelSignal],
        t2_files: Set[str],
    ) -> None:
        """Sequential bulk T1+T2 with parse-result reuse.

        Every file gets T1; a file in *t2_files* then gets T2.
        """
        for i, filepath in enumerate(remaining):
            if cancel_event is not None and cancel_event.is_set():
                result.cancelled = True
                break

            result.attempted += 1
            try:
                with open(filepath) as f:
                    source = f.read()
            except (OSError, UnicodeDecodeError) as exc:
                logger.debug("Bulk T1/T2 failed for %s: unreadable (%s)", filepath, exc)
                result.record_failure(filepath, "unreadable", str(exc))
                self._bulk_progress_tick(i, len(remaining), filepath, progress_callback)
                continue

            t1_annotations = None
            try:
                t1_annotations = self.run_tier1(source, filepath)
                result.t1_completed += 1
            except Exception as exc:
                logger.debug(
                    "Bulk T1/T2 failed for %s: parse_error (T1: %s)", filepath, exc
                )
                result.record_failure(filepath, "parse_error", f"T1: {exc}")
                self._bulk_progress_tick(i, len(remaining), filepath, progress_callback)
                continue

            if filepath in t2_files:
                self._run_bulk_t2(source, filepath, t1_annotations, result)

            self._bulk_progress_tick(i, len(remaining), filepath, progress_callback)

    def _run_bulk_t2(
        self,
        source: str,
        filepath: str,
        t1_annotations: Optional[List[Any]],
        result: BulkAnalysisResult,
    ) -> None:
        """Run T2 for one file and record its outcome on *result*.

        A parse that raises or returns ``success=False`` is a ``parse_error``
        and the file is not counted in ``t2_completed``; ``run_tier2`` still
        runs so its fallback (the RFC annotations and the lexer tier's rows)
        populates the model.
        """
        parse_result = None
        parse_ok = True
        handed_parse = None
        # Each file's parse time with its parser-lock wait kept apart, on the
        # file's Tier 2 row (ivy-lsp-performance 14, plan-time ruling P2).
        parse_started = time.perf_counter()
        try:
            with waits_scope() as parse_waits:
                parse_result = self._parser.parse(source, filepath)
            handed_parse = {
                "parse_ms": round((time.perf_counter() - parse_started) * 1000, 2),
                "parse_lock_ms": round(parse_waits.parser_lock_ms, 2),
            }
        except Exception as exc:
            parse_ok = False
            logger.debug(
                "Bulk T1/T2 failed for %s: parse_error (T2-parse: %s)", filepath, exc
            )
            result.record_failure(filepath, "parse_error", f"T2-parse: {exc}")
        else:
            if not parse_result.success:
                parse_ok = False
                first = parse_result.errors[0] if parse_result.errors else None
                detail = "T2-parse: parse returned success=False" + (
                    f" ({first})" if first is not None else ""
                )
                logger.debug(
                    "Bulk T1/T2 failed for %s: parse_error (%s)", filepath, detail
                )
                result.record_failure(filepath, "parse_error", detail)
        try:
            self.run_tier2(
                source,
                filepath,
                parse_result=parse_result,
                rfc_annotations=t1_annotations,
                handed_parse=handed_parse,
            )
        except Exception as exc:
            parse_ok = False
            logger.debug(
                "Bulk T1/T2 failed for %s: parse_error (T2: %s)", filepath, exc
            )
            result.record_failure(filepath, "parse_error", f"T2: {exc}")
        if parse_ok:
            result.t2_completed += 1

    def _run_bulk_parallel_t1(
        self,
        remaining: List[str],
        result: BulkAnalysisResult,
        progress_callback: Optional[Callable[[int, int, Optional[str]], None]],
        cancel_event: Optional[_CancelSignal],
        t2_files: Set[str],
    ) -> None:
        """Parallel T1 + sequential T2.

        T1 (regex-based) is fully thread-safe and runs in a thread pool, on
        every file. T2 (Ivy parser) runs sequentially afterwards, on the
        files in *t2_files*, because the parser may have global state.
        """
        num_workers = get_config().bulk_workers

        # Phase A: thread-parallel T1
        sources: Dict[str, str] = {}
        t1_annotations_map: Dict[str, List[Any]] = {}

        def _t1_task(
            filepath: str,
        ) -> Tuple[str, Optional[str], Optional[List[Any]], Optional[Tuple[str, str]]]:
            """Return (filepath, source, annotations, (cause, detail)).

            Each element after the path is ``None`` when absent.
            """
            try:
                with open(filepath) as f:
                    src = f.read()
            except (OSError, UnicodeDecodeError) as exc:
                logger.debug("Bulk T1/T2 failed for %s: unreadable (%s)", filepath, exc)
                return filepath, None, None, ("unreadable", str(exc))
            try:
                anns = self.run_tier1(src, filepath)
            except Exception as exc:
                logger.debug(
                    "Bulk T1/T2 failed for %s: parse_error (T1: %s)", filepath, exc
                )
                return filepath, src, None, ("parse_error", f"T1: {exc}")
            return filepath, src, anns, None

        if cancel_event is not None and cancel_event.is_set():
            result.cancelled = True
            return

        completed = 0
        # Each Tier 1 job runs in the pass's context, so its rows carry the
        # pass's call id (ivy-lsp-performance 04, R13's rule).
        with ContextCopyingExecutor(max_workers=num_workers) as pool:
            futures: Dict[Any, str] = {}
            for fp in remaining:
                if cancel_event is not None and cancel_event.is_set():
                    break
                futures[pool.submit(_t1_task, fp)] = fp
            for future in as_completed(futures):
                if cancel_event is not None and cancel_event.is_set():
                    result.cancelled = True
                    # Leaving the pool waits for its tasks: only those already
                    # running finish, so a stopped pass leaves its loop soon.
                    for pending in futures:
                        pending.cancel()
                    break
                filepath, src, anns, error = future.result()
                if src is not None:
                    sources[filepath] = src
                if anns is not None:
                    t1_annotations_map[filepath] = anns
                if error is not None:
                    result.record_failure(filepath, *error)
                else:
                    result.t1_completed += 1
                completed += 1
                result.attempted = completed
                self._bulk_progress_tick(
                    completed - 1,
                    len(remaining),
                    filepath,
                    progress_callback,
                )

        if result.cancelled:
            return

        # Phase B: sequential T2 (parser may have global state)
        if t2_files:
            for filepath in remaining:
                if filepath not in t2_files:
                    continue
                if cancel_event is not None and cancel_event.is_set():
                    result.cancelled = True
                    break
                source = sources.get(filepath)
                # A file whose read or T1 failed does not go on to T2 (same as
                # the sequential path).
                if source is None or filepath in result.failures:
                    continue
                self._run_bulk_t2(
                    source, filepath, t1_annotations_map.get(filepath), result
                )

    # -- Bulk Tier 3 (workspace-wide compilation) ------------------------------

    def skip_bulk_tier3(self, reason: str) -> None:
        """Record that the start-up bulk T3 run was skipped, and why.

        Writes the run's ``run_bulk_tier3`` phase row: its start, then an end
        with status ``skipped``, ``files`` 0 and *reason*.  The monitoring
        endpoints read *reason* as ``bulkCompileSkipped``.  Nothing is
        compiled and no notification is sent.

        Args:
            reason: Why the run was skipped, as the row and the monitor state it.
        """
        with self._state_lock:
            # Cleared when a bulk T3 run starts, the editor's recompile's too.
            self._bulk_compile_skip_reason = reason
        OpenPhase("run_bulk_tier3", channel="analysis", payload={"files": 0}).end(
            "skipped", files=0, reason=reason
        )

    def run_bulk_tier3(
        self,
        test_files: List[str],
        progress_callback: Optional[Callable[[int, int, Optional[str]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Run Tier 3 compilation for all test entry points.

        Iterates *test_files*, compiles each via ``CompilerManager.compile_async``,
        and gives the RequirementGraph the compiled actions on completion.  The
        SemanticModel is not written: a compile's record describes the whole
        compiled module, not the file.
        Tracks ``_bulk_compile`` state for monitoring endpoints.

        At most ``compile_bulk_window`` submissions are outstanding: the next
        file is submitted as one completes, so this call blocks until
        submission ends (both callers run it on a worker thread).  A
        ``queue_timeout`` result stops submission: when a file is left
        unsubmitted the run is aborted, and the outstanding submissions
        drain.  A start line logs the run's estimate, and every notification
        carries it.  A cancel that comes before that line leaves out both.

        The run finishes exactly once: when submission has ended and every
        submitted file has completed.  That is checked in each callback and
        once after the submission loop, since a compile-cache hit calls back
        inside ``compile_async``.  The finish logs the one summary record,
        sends the final notification, then clears ``running``.

        A callback on the submitting thread is a compile-cache hit, a failed
        result the cache kept included: the run counts it in ``cache_hits``,
        which the summary line and every notification carry.  While the run
        is in progress, ``tier3Pending`` reads its outstanding submissions.

        Args:
            test_files: Absolute paths to test ``.ivy`` files.
            progress_callback: Called with ``(completed, total, filepath)`` on
                throttled progress and at the finish; *filepath* is None when
                the finish comes after the submission loop.
            cancel_event: If set, no further compilations are submitted.  It
                is read before each file's cache look-up for the estimate,
                before every submission, and at least every 0.5 s while the
                window is full.
        """
        if self._compiler_manager is None:
            logger.info("Bulk T3 skipped: no CompilerManager available")
            return

        with self._state_lock:
            if self._bulk_compile.running:
                logger.info("Bulk T3 already running, skipping")
                return
            self._bulk_compile.running = True
            self._bulk_compile_skip_reason = None
            self._bulk_compile.total = len(test_files)
            self._bulk_compile.completed = 0
            self._bulk_compile.pending = 0
            self._bulk_compile.cancelled = False

        if not test_files:
            with self._state_lock:
                self._bulk_compile.running = False
            return

        run = _BulkCompileRun(total=len(test_files), started=time.monotonic())
        # The run is one phase, ended in ``_finish`` where it finishes, after
        # its last compile (ivy-lsp-performance 04, R4).
        bulk_phase = OpenPhase(
            "run_bulk_tier3", channel="analysis", payload={"files": len(test_files)}
        )
        # Typed Optional only until ServerConfig derives it (2 x compile_workers).
        window = get_config().compile_bulk_window or 1
        # Every completion notifies it, under the lock the counters share.
        room = threading.Condition(self._state_lock)
        # A callback running on this thread is a cache hit, made inside
        # compile_async; every other result arrives on a waiter thread.
        submitter = threading.current_thread()

        def _cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        def _notify(
            filepath: Optional[str],
            success: Optional[bool],
            counts: Tuple[int, int, int, int],
            final_counts: Optional[Dict[str, int]],
        ) -> None:
            completed, succeeded, failed, cache_hits = counts
            if progress_callback is not None:
                try:
                    progress_callback(completed, run.total, filepath)
                except Exception:
                    logger.warning("Bulk T3 progress callback failed", exc_info=True)

            if self._notification_callback is not None:
                try:
                    self._notification_callback(
                        completed,
                        run.total,
                        filepath,
                        success,
                        succeeded=succeeded,
                        failed=failed,
                        cache_hits=cache_hits,
                        final_counts=final_counts,
                        estimate=run.estimate,
                    )
                except Exception:
                    logger.warning(
                        "Bulk T3 notification callback failed",
                        exc_info=True,
                    )

        def _finish(
            filepath: Optional[str], success: Optional[bool], stale_final: bool
        ) -> None:
            try:
                with self._state_lock:
                    counts = (
                        run.completed,
                        run.succeeded,
                        run.failed,
                        run.cache_hits,
                    )
                    data = run.summary(stale_final)
                    # The next run's per-file cost; a run without a real
                    # compile leaves the last mean in place (69 Q1).
                    if run.durations:
                        self._compile_mean_s = fmean(run.durations)
                log_phase(
                    logger,
                    category=LogCategory.MILESTONE,
                    phase="compile_bulk",
                    message=render_bulk_t3_summary(data),
                    data=data,
                    level=summary_level(data["failed"]),
                )
                bulk_phase.end(
                    (
                        "aborted"
                        if data["aborted"]
                        else "cancelled" if data["cancelled"] else "ok"
                    ),
                    **{
                        k: data[k]
                        for k in ("attempted", "succeeded", "failed", "cache_hits")
                    },
                )
                final_counts = {
                    k: data[k] for k in ("attempted", "succeeded", "failed")
                }
                _notify(filepath, success, counts, final_counts)
            finally:
                # Last, so a new run cannot start before this one has finished.
                with self._state_lock:
                    self._bulk_compile.running = False

        def _make_callback(filepath: str):
            def _on_compile(ir):
                marker = getattr(ir, "marker", None)
                cause: Optional[str]
                if marker in COMPILE_MARKERS:
                    # Withdrawn by the manager: the run's own stale, whatever
                    # its closure did.
                    logger.debug(
                        "Bulk T3 result for %s was %s; counted stale",
                        filepath,
                        marker,
                    )
                    cause = "stale"
                elif getattr(ir, "closure_changed", False):
                    # Stale; when it is a success or a compile error it is
                    # still a real compile below, for the duration mean.
                    logger.debug(
                        "Bulk T3 result for %s counted stale: its include "
                        "closure or its file on disk changed while it compiled",
                        filepath,
                    )
                    cause = "stale"
                elif ir.success:
                    cause = None
                else:
                    cause = _compile_failure_cause(filepath, ir)
                stale = cause == "stale"
                cache_hit = threading.current_thread() is submitter
                # A real compile: the child ran to a result, the manager did
                # not withdraw it, and the cache did not serve it (69 Q1).
                real = (
                    marker is None
                    and not cache_hit
                    and (ir.success or getattr(ir, "cause", None) == "compile_error")
                )

                with self._state_lock:
                    run.count(cause)
                    if cache_hit:
                        run.cache_hits += 1
                    if real:
                        run.durations.append(ir.compile_duration)
                    # The result's own cause, even when counted stale: a
                    # stall is a fact about the queue, not the file (30 r2).
                    if getattr(ir, "cause", None) == "queue_timeout":
                        run.stalled = True
                    self._bulk_compile.completed = run.completed
                    # A cache hit completes before its submission is counted,
                    # so the difference can dip below zero for that moment.
                    self._bulk_compile.pending = max(0, run.submitted - run.completed)
                    is_final = run.claim_final()
                    # Throttle check under lock to prevent bursts; a stale
                    # result notifies only when it is the final.
                    now = time.time()
                    should_notify = not stale and (now - run.last_notify) >= 1.0
                    if should_notify:
                        run.last_notify = now
                    counts = (
                        run.completed,
                        run.succeeded,
                        run.failed,
                        run.cache_hits,
                    )
                    room.notify_all()

                graph = self._current_graph() if cause is None else None
                if graph is not None:
                    try:
                        from ivy_lsp.core.compilation.graph_enrichment import (
                            enrich_requirement_graph,
                        )

                        enrich_requirement_graph(graph, ir)
                    except Exception:
                        logger.warning(
                            "Bulk T3 enrichment failed for %s",
                            filepath,
                            exc_info=True,
                        )

                if is_final:
                    _finish(filepath, cause is None, stale_final=stale)
                elif should_notify:
                    _notify(filepath, cause is None, counts, None)

            return _on_compile

        try:
            # Inside the try, so an error here still finishes the run.
            run.estimate = self._log_bulk_t3_start(test_files, _cancelled)
            for test_file in test_files:
                with self._state_lock:
                    # submitted - completed is exact here: submitted moves
                    # only after compile_async returns, and that was last.
                    while (
                        run.submitted - run.completed >= window
                        and not run.stalled
                        and not _cancelled()
                    ):
                        room.wait(_BULK_T3_WINDOW_POLL_S)
                    if run.stalled:
                        # A file remains, so the stall stops a submission and
                        # the run is aborted; a stall seen only after the last
                        # submission aborts nothing.
                        run.aborted = _BULK_T3_STALL_REASON
                    aborted = run.aborted is not None
                if _cancelled():
                    with self._state_lock:
                        run.cancelled = True
                        self._bulk_compile.cancelled = True
                    break
                if aborted:
                    # The outstanding submissions drain; the last one
                    # finishes the run.
                    break

                try:
                    with open(test_file) as f:
                        source = f.read()
                except (OSError, UnicodeDecodeError):
                    # Never submitted, so not attempted.
                    logger.warning("Cannot read %s for bulk T3; skipping", test_file)
                    if progress_callback is not None:
                        try:
                            progress_callback(run.completed, run.total, test_file)
                        except Exception:
                            logger.warning(
                                "Bulk T3 progress callback failed in skip path",
                                exc_info=True,
                            )
                    continue

                self._compiler_manager.compile_async(
                    source, test_file, _make_callback(test_file)
                )
                # Counted once compile_async returns: one that raises has
                # submitted nothing.  Callbacks that already ran cannot
                # finish the run early, since submission is not done.
                with self._state_lock:
                    run.submitted += 1
                    self._bulk_compile.pending = max(0, run.submitted - run.completed)
        except Exception:
            logger.warning(
                "Bulk T3 submission stopped by an error after %d of %d files; "
                "the run finishes with the files already submitted",
                run.submitted,
                run.total,
                exc_info=True,
            )
            raise
        finally:
            # Every exit from the loop ends submission, so every run finishes
            # once: here when nothing is in flight (all results arrived inside
            # compile_async, nothing was submitted, a cancel, an error), else
            # in the last callback.
            with self._state_lock:
                run.submission_done = True
                is_final = run.claim_final()
            if is_final:
                _finish(None, None, stale_final=False)

    def _log_bulk_t3_start(
        self, test_files: List[str], cancelled: Callable[[], bool]
    ) -> Optional[Dict[str, Any]]:
        """Log the bulk T3 start line and return the run's estimate payload.

        Files with a live cache entry are left out of the estimate (69 Q5).
        The per-file cost is the last measured mean, else the seed (69 Q1).

        Args:
            test_files: The run's files (non-empty).
            cancelled: Says whether the run was cancelled; it cuts short the
                count of the cached files.

        Returns:
            None, and no line is logged, when the run was cancelled by the end
            of that count.  Else the ``ivy/compilationProgress`` estimate:
            ``files`` (to compile), ``seconds``, ``workers``,
            ``perFileSeconds`` and ``basis`` (``"measured"`` or ``"seed"``).
        """
        manager = self._compiler_manager
        files = len(test_files)
        cached = manager.cached_count(test_files, cancelled)
        if cancelled():
            return None  # the count may be partial, and nothing will compile
        to_compile = files - cached
        workers = manager.get_stats()["maxConcurrent"]
        with self._state_lock:
            mean_s = self._compile_mean_s
        per_file_s = mean_s if mean_s is not None else _BULK_T3_SEED_S
        basis = "measured" if mean_s is not None else "seed"
        estimate_s = round(to_compile * per_file_s / workers)
        cached_part = f" ({cached} cached)" if cached > 0 else ""
        log_phase(
            logger,
            category=LogCategory.MILESTONE,
            phase="compile_bulk",
            message=(
                f"Bulk T3 compilation started: {files} "
                f"{'file' if files == 1 else 'files'}{cached_part}, "
                f"{format_estimate(to_compile, workers, per_file_s)}"
            ),
            data={
                "files": files,
                "cached": cached,
                "estimate_s": estimate_s,
                "workers": workers,
                "per_file_s": per_file_s,
                "basis": basis,
            },
            level=logging.INFO,
        )
        return {
            "files": to_compile,
            "seconds": estimate_s,
            "workers": workers,
            "perFileSeconds": per_file_s,
            "basis": basis,
        }

    # -- T3 result management --------------------------------------------------

    def _record_tier3_result(
        self,
        filepath: str,
        *,
        success: bool,
        submission_order: Optional[int],
        completed_at: float,
        duration: float,
        error_message: Optional[str] = None,
        marker: Optional[str] = None,
    ) -> None:
        """Store a Tier 3 file result, evicting oldest if over capacity.

        A file keeps its newest submission's result: a result whose
        *submission_order* is earlier than that of the row already recorded
        for *filepath* is not stored.  "Newest" is the submission asked for
        last, by the compile manager's order, whatever the wall clock does.
        A result or row without an order never refuses: the result is
        stored.  Called from background threads -- acquires ``_state_lock``.

        Args:
            filepath: The file the compile was for.
            success: Whether the compile succeeded.
            submission_order: The compile manager's order of the submission
                the result was delivered for; None when no manager delivered
                it.
            completed_at: When its result arrived (wall clock).
            duration: Seconds from submission to result.
            error_message: The failure's errors, joined; None on success.
            marker: One of ``COMPILE_MARKERS`` when the manager withdrew the
                compile, else None.
        """
        with self._state_lock:
            recorded = self._tier3_results.get(filepath)
            # Deliveries after a supersession are not ordered: a cache hit
            # records at once, while the superseded waiter walks again first.
            newer_recorded = (
                recorded is not None
                and recorded.submission_order is not None
                and submission_order is not None
                and recorded.submission_order > submission_order
            )
            if not newer_recorded:
                self._tier3_results[filepath] = Tier3FileResult(
                    filepath=filepath,
                    success=success,
                    completed_at=completed_at,
                    duration=duration,
                    error_message=error_message,
                    marker=marker,
                    submission_order=submission_order,
                )
                self._tier3.last_file = filepath
                self._tier3.last_completed_at = completed_at
                while len(self._tier3_results) > _T3_MAX_RESULTS:
                    self._tier3_results.popitem(last=False)
        if newer_recorded:
            logger.debug(
                "Tier 3 result for %s not recorded: a newer submission's result "
                "is already recorded",
                filepath,
            )

    def get_tier3_file_results(self) -> List[Dict[str, Any]]:
        """Return the per-file T3 results, the most recently added file first.

        A later result for a file already listed replaces its row in place, so
        the order is by when each file's row was added, not by completion
        time.  Acquires ``_state_lock`` to snapshot results safely.

        Returns:
            One dict per file: ``file``, ``success``, ``duration``, ``error``
            and ``marker``.
        """
        with self._state_lock:
            snapshot = list(reversed(self._tier3_results.values()))
        return [
            {
                "file": r.filepath,
                "success": r.success,
                "duration": round(r.duration, 2),
                "error": r.error_message,
                "marker": r.marker,
            }
            for r in snapshot
        ]

    # -- State query -----------------------------------------------------------

    def get_pipeline_state(self) -> dict:
        """Return current pipeline state for monitoring.

        Acquires ``_state_lock`` to get a consistent snapshot of T3,
        bulk analysis, and bulk compilation state.  ``tier3Pending`` is the
        bulk compile's outstanding submissions: submitted and not yet
        completed, and 0 when no bulk run is in progress.
        ``bulkCompileSkipped`` is why the start-up bulk compile was skipped,
        or None.
        """
        with self._state_lock:
            succeeded = sum(1 for r in self._tier3_results.values() if r.success)
            failed = sum(1 for r in self._tier3_results.values() if not r.success)
            t3_count = len(self._tier3_results)
            t3_running = self._tier3.running
            t3_current = self._tier3.current_file
            t3_last = self._tier3.last_file
            t3_last_at = self._tier3.last_completed_at
            t3_pending = self._bulk_compile.pending
            bulk_running = self._bulk.running
            bulk_total = self._bulk.total
            bulk_completed = self._bulk.completed
            t1_count = len(self._tier1_files)
            t2_count = len(self._tier2_files)
            bulk_compile_running = self._bulk_compile.running
            bulk_compile_total = self._bulk_compile.total
            bulk_compile_completed = self._bulk_compile.completed
            bulk_compile_cancelled = self._bulk_compile.cancelled
            bulk_compile_skipped = self._bulk_compile_skip_reason

        # Compiler manager stats (cache/process counts)
        mgr_stats = {"cachedFiles": 0, "activeProcesses": 0, "maxConcurrent": 0}
        if self._compiler_manager is not None:
            try:
                mgr_stats = self._compiler_manager.get_stats()
            except Exception:
                logger.warning("CompilerManager.get_stats() failed", exc_info=True)

        return {
            "tier1FileCount": t1_count,
            "tier2FileCount": t2_count,
            "tier3FileCount": t3_count,
            "tier3Running": t3_running,
            "tier3Succeeded": succeeded,
            "tier3Failed": failed,
            "tier3CurrentFile": t3_current,
            "tier3LastFile": t3_last,
            "tier3LastCompletedAt": t3_last_at,
            "tier3Pending": t3_pending,
            "semanticNodeCount": self._model.node_count(),
            "semanticEdgeCount": self._model.edge_count(),
            "semanticModelReady": self._model.node_count() > 0,
            "bulkAnalysisRunning": bulk_running,
            "bulkAnalysisTotal": bulk_total,
            "bulkAnalysisCompleted": bulk_completed,
            "bulkCompileRunning": bulk_compile_running,
            "bulkCompileTotal": bulk_compile_total,
            "bulkCompileCompleted": bulk_compile_completed,
            "bulkCompileCancelled": bulk_compile_cancelled,
            "bulkCompileSkipped": bulk_compile_skipped,
            **mgr_stats,
        }

    # -- Orchestration ---------------------------------------------------------

    def analyze(
        self,
        source: str,
        filepath: str,
        trigger: str = "change",
        *,
        parse_result: Any = None,
    ) -> Any:
        """Run appropriate tiers based on trigger.

        trigger: "change" -> T1+T2, "save" -> T1+T2+T3, "command" -> T3 only;
        any other trigger is refused before anything runs.

        Args:
            source: The text to analyse.
            filepath: The file it belongs to.
            trigger: Which tiers run, as above.
            parse_result: A parse of *source* the caller already holds; Tier 2
                uses it instead of parsing.

        Returns the ParseResult from Tier 2 (or None if Tier 2 was not run)
        so that callers can reuse it and avoid a redundant parse.

        Raises:
            ValueError: *trigger* is not "change", "save" or "command".
        """
        if trigger not in ("change", "save", "command"):
            raise ValueError(f"unknown analysis trigger {trigger!r}")
        tier2_result = None
        if trigger in ("change", "save"):
            t1_annotations = self.run_tier1(source, filepath)
            tier2_result = self.run_tier2(
                source,
                filepath,
                parse_result=parse_result,
                rfc_annotations=t1_annotations,
            )
        if trigger in ("save", "command"):
            t3_source, t3_filepath = source, filepath
            if self._test_file_resolver is not None:
                # The resolver alone decides what compiles as a tester.
                test_file = self._test_file_resolver(filepath, source)
                if test_file is None:
                    logger.debug(
                        "T3 skipped for %s: no enclosing test entry point", filepath
                    )
                    return tier2_result
                if test_file != filepath:
                    try:
                        with open(test_file) as f:
                            t3_source = f.read()
                    except (OSError, UnicodeDecodeError) as exc:
                        logger.warning(
                            "T3 skipped for %s: cannot read its test entry point "
                            "%s: %s",
                            filepath,
                            test_file,
                            exc,
                        )
                        return tier2_result
                    t3_filepath = test_file
                    logger.debug(
                        "T3 redirected from %s to enclosing test %s",
                        filepath,
                        test_file,
                    )
            elif not re.search(r"^[^\S\n]*export\s", source, re.MULTILINE):
                # Without a resolver, a file with no export line cannot compile
                # standalone.
                logger.debug("T3 skipped for module %s: no export line", filepath)
                return tier2_result
            self.run_tier3_background(t3_source, t3_filepath)
        return tier2_result
