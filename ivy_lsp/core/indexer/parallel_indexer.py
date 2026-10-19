"""Multi-process parallel deep indexing for Ivy workspaces."""

from __future__ import annotations

import logging
import multiprocessing
import os
import sys
import threading
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ivy_lsp.core.environment import canonical_root_for_workers

logger = logging.getLogger(__name__)


@dataclass
class WorkerResult:
    """Result from a single worker parse."""

    filepath: str
    success: bool
    symbols: List[dict]
    errors: List[str] = field(default_factory=list)
    includes: List[str] = field(default_factory=list)
    # Requirements/exports extracted with the AST while it is still in the
    # worker process. Plain dicts/tuples only -- this crosses a ``spawn``
    # process boundary (see ivy_lsp/infra/utils/process.py), so no AST or
    # other live object may be attached here.
    requirements: List[dict] = field(default_factory=list)
    writes: List[Tuple[str, str, int]] = field(default_factory=list)
    exports: Optional[dict] = None


from ivy_lsp.infra.utils.process import worker_init as _worker_init


def worker_parse_file(
    filepath: str,
    resolver_config: Optional[dict] = None,
) -> WorkerResult:
    """Parse a single .ivy file in a worker process.

    Falls back to fallback_scan if full parsing is unavailable.
    Returns serialized symbols (dicts, not IvySymbol objects) for
    cross-process transfer.

    Args:
        filepath: Absolute path to the .ivy file.
        resolver_config: Serialized IncludeResolver config (from
            ``IncludeResolver.to_config_dict()``).  When provided, the
            worker creates a local resolver so that ``include`` directives
            can search staging, workspace root, and stdlib — not just the
            same directory.
    """
    try:
        with open(filepath) as f:
            source = f.read()
    except OSError as e:
        return WorkerResult(
            filepath=filepath, success=False, symbols=[], errors=[str(e)]
        )

    # Try full parser first
    syms = None
    ast_obj = None
    try:
        from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        resolve_callback = None
        stdlib_resolve_callback = None
        if resolver_config:
            from ivy_lsp.core.indexer.include_resolver import IncludeResolver

            resolver = IncludeResolver.from_config(resolver_config)
            resolve_callback = resolver.resolve
            stdlib_resolve_callback = resolver.resolve_stdlib

        parser = IvyParserWrapper(
            resolve_callback=resolve_callback,
            stdlib_resolve_callback=stdlib_resolve_callback,
        )
        result = parser.parse(source, filepath)
        if result.success and result.ast is not None:
            syms = ast_to_symbols(result.ast, filepath, source)
            ast_obj = result.ast
        else:
            # Parse ran but failed — record errors for diagnostics
            error_strs = []
            if hasattr(result, "errors") and result.errors:
                from ivy_lsp.infra.utils.ivy_output import format_ivy_error

                error_strs = [format_ivy_error(e) for e in result.errors]
            logger.debug(
                "Worker: parse returned success=False for %s: %s",
                filepath,
                "; ".join(error_strs) if error_strs else "(no error details)",
            )
    except ImportError as e:
        logger.warning(
            "Worker: ivy import failed for %s: %s (sys.path has %d entries)",
            filepath,
            e,
            len(sys.path),
        )
    except Exception as e:
        logger.warning("Worker: parse failed for %s: %s", filepath, e)

    if syms is not None:
        # Parse succeeded. Extract requirements and exports with the AST
        # each in a try/except of their own, deliberately separate from
        # the parse try/except above (an extractor bug must not be caught
        # by that block and fall through to the fallback lexer scan
        # below, which would demote these already-good AST symbols to
        # fallback quality) and from each other (mirroring
        # scope_manager.py's _extract_file_requirements /
        # _extract_file_exports_imports): a failure in one extractor must
        # not null out the other's result, which never even ran and
        # would likely have succeeded independently.
        requirements: List[dict] = []
        writes: List[Tuple[str, str, int]] = []
        exports: Optional[dict] = None
        extraction_errors: List[str] = []
        try:
            from ivy_lsp.core.analysis.requirement_extractor import extract_requirements

            reqs, writes = extract_requirements(source, filepath, ast=ast_obj)
            requirements = [r.to_dict() for r in reqs]
        except Exception as e:
            logger.warning(
                "Worker: requirement extraction failed for %s: %s",
                filepath,
                e,
            )
            requirements = []
            writes = []
            extraction_errors.append(f"Requirement extraction failed: {e}")

        try:
            from ivy_lsp.core.analysis.requirement_extractor import (
                extract_exports_imports_full,
            )

            info = extract_exports_imports_full(ast_obj, filepath, source)
            exports = info.to_dict()
        except Exception as e:
            logger.warning(
                "Worker: export extraction failed for %s: %s",
                filepath,
                e,
            )
            exports = None
            extraction_errors.append(f"Export extraction failed: {e}")

        return WorkerResult(
            filepath=filepath,
            success=True,
            symbols=[s.to_dict() for s in syms],
            errors=extraction_errors,
            requirements=requirements,
            writes=writes,
            exports=exports,
        )

    # Fallback: lexer-based scan
    from ivy_lsp.core.parsing.fallback_scanner import fallback_scan

    symbols, _error_info = fallback_scan(source, filepath)
    return WorkerResult(
        filepath=filepath,
        success=False,
        symbols=[s.to_dict() for s in symbols if s.detail != "include"],
        errors=[],
    )


class ParallelDeepIndexer:
    """Multi-process deep indexer using ProcessPoolExecutor."""

    # Below this count, serial is faster than spawn overhead
    SERIAL_THRESHOLD = 3

    def __init__(
        self,
        num_workers: int = 0,
        resolver_config: Optional[dict] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        """Initialize with worker count and optional stop event."""
        if num_workers <= 0:
            num_workers = max(1, (os.cpu_count() or 1) // 2)
        self._num_workers = num_workers
        self._resolver_config = resolver_config
        self._stop_event = stop_event

    def parse_files(
        self,
        filepaths: List[str],
    ) -> Dict[str, WorkerResult]:
        """Parse files in parallel and return results keyed by path."""
        if self._stop_event is not None and self._stop_event.is_set():
            return {}

        cfg = self._resolver_config
        if len(filepaths) <= self.SERIAL_THRESHOLD:
            return {f: worker_parse_file(f, cfg) for f in filepaths}

        results: Dict[str, WorkerResult] = {}
        parent_path = list(sys.path)
        # Each worker records its Ivy install against this process's
        # canonical root, so a child importing another copy is reported.
        canonical_root = canonical_root_for_workers((cfg or {}).get("workspace_root"))
        try:
            # Spawn, never fork: a worker forked from this threaded server can
            # inherit a held lock and hang, and the server then never exits.
            with ProcessPoolExecutor(
                max_workers=self._num_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init,
                initargs=(parent_path, canonical_root),
            ) as pool:
                futures = {}
                for f in filepaths:
                    if self._stop_event is not None and self._stop_event.is_set():
                        break
                    try:
                        futures[pool.submit(worker_parse_file, f, cfg)] = f
                    except RuntimeError:
                        # Interpreter shutting down — stop submitting
                        break
                # A broken pool fails every file still pending in it; say so
                # once per pool, not once per file.
                pool_break_logged = False
                for future in futures:
                    filepath = futures[future]
                    if self._stop_event is not None and self._stop_event.is_set():
                        future.cancel()
                        continue
                    try:
                        results[filepath] = future.result(timeout=60)
                    except Exception as e:
                        if not isinstance(e, BrokenExecutor):
                            logger.warning(
                                "Parallel indexer worker failed for %s: %s: %s",
                                filepath,
                                type(e).__name__,
                                e,
                            )
                        elif not pool_break_logged:
                            pool_break_logged = True
                            logger.warning(
                                "Parallel indexer pool broke at %s (%s: %s); "
                                "every file still pending in it fails",
                                filepath,
                                type(e).__name__,
                                e,
                            )
                        results[filepath] = WorkerResult(
                            filepath=filepath,
                            success=False,
                            symbols=[],
                            errors=[str(e)],
                        )
        except (FileNotFoundError, OSError) as exc:
            if self._stop_event is not None and self._stop_event.is_set():
                logger.debug(
                    "Parallel indexer pool interrupted during shutdown: %s",
                    exc,
                )
            else:
                raise
        return results
