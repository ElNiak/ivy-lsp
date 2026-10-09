"""Helper functions for Ivy LSP command handlers."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from dataclasses import dataclass
from typing import Any, Awaitable, Dict, List, Optional, Sequence, Union

from lsprotocol import types as lsp

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.environment import ivy_entry_importable
from ivy_lsp.infra.observability import LogCategory, LogEvent, StructuredLogAdapter
from ivy_lsp.infra.utils import uri_to_path

logger = logging.getLogger(__name__)
slog = StructuredLogAdapter(logger, {})


def _runner_staging(server: Any) -> Dict[str, Any]:
    """Return the ``staging_dir`` and ``resolver`` a runner stages a file with.

    The runners of :mod:`ivy_lsp.core.verification` pick the directory Ivy runs
    in from these two: the file's own layer staging directory in a layered
    workspace, the flat root only in an unlayered one. The MCP tools pass the
    same pair, read from the same include resolver.

    Args:
        server: The language server.

    Returns:
        ``{"staging_dir": ..., "resolver": ...}``, each None when the server
        has no indexer or no resolver yet.
    """
    indexer = getattr(server, "indexer", None)
    resolver = getattr(indexer, "resolver", None)
    return {
        "staging_dir": getattr(resolver, "_staging_dir", None),
        "resolver": resolver,
    }


def _ivy_missing_result(module: str, command: str) -> Optional[Dict[str, Any]]:
    """Return the editor's refusal when ``ivy.<module>`` cannot be imported.

    The runners start Ivy under this server's own interpreter, so Ivy must be
    importable there; a console script on PATH does not count.

    Args:
        module: The Ivy entry module, e.g. ``"ivy_check"``.
        command: The editor command's name, as the refusal names it.

    Returns:
        None when the module is importable; otherwise a failed result in the
        shape the editor reads.
    """
    if ivy_entry_importable(module):
        return None
    return {
        "success": False,
        "message": (
            f"ivy.{module} is not importable by this server's interpreter "
            f"({sys.executable}). {command} runs Ivy in that interpreter, so "
            "Ivy must be installed into it."
        ),
        "output": [],
        "duration": 0.0,
    }


def _detect_isolate_at_position(
    server: Any,
    uri: str,
    position: Optional[lsp.Position],
) -> Optional[str]:
    """Detect which isolate the cursor is inside using document symbols."""
    if position is None:
        return None

    filepath = uri_to_path(uri)
    doc = server.workspace.get_text_document(uri)
    source = doc.source or ""

    from ivy_lsp.lsp.document_symbols import compute_document_symbols

    symbols = compute_document_symbols(server.parser, server.indexer, source, filepath)

    def _find_containing(
        syms: Sequence[lsp.DocumentSymbol], line: int
    ) -> Optional[str]:
        for sym in syms:
            if sym.kind == lsp.SymbolKind.Namespace:  # isolate
                if sym.range.start.line <= line <= sym.range.end.line:
                    return sym.name
            if sym.children:
                found = _find_containing(sym.children, line)
                if found:
                    return found
        return None

    return _find_containing(symbols, position.line)


def _detect_isolate_from_params(server: Any, uri: str, params: Any) -> tuple:
    """Extract explicit isolate from params, or detect from cursor position.

    Returns (isolate, position) where either may be None.
    Used by ivy/verify and ivy/showModel which share this detection pattern.
    """
    position = None
    raw_pos = getattr(params, "position", None)
    if raw_pos is not None:
        position = lsp.Position(line=raw_pos.line, character=raw_pos.character)

    isolate = getattr(params, "isolate", None)
    if isolate is None and position is not None:
        isolate = _detect_isolate_at_position(server, uri, position)

    return isolate, position


def _collect_all_isolates(
    server: Any,
    filepath: str,
    source: str,
) -> List[str]:
    """Collect all isolate names from the current file and transitive includes.

    Checks the current file's document symbols first, then walks the include
    graph to find isolates defined in transitively included modules.
    """
    from ivy_lsp.lsp.document_symbols import compute_document_symbols

    def _extract_isolate_names(
        syms: Sequence[lsp.DocumentSymbol],
    ) -> List[str]:
        names: List[str] = []
        for sym in syms:
            if sym.kind == lsp.SymbolKind.Namespace:
                names.append(sym.name)
            if sym.children:
                names.extend(_extract_isolate_names(sym.children))
        return names

    # Check current file
    symbols = compute_document_symbols(server.parser, server.indexer, source, filepath)
    isolates = _extract_isolate_names(symbols)

    # If none found locally, walk transitive includes
    if not isolates:
        try:
            include_graph = server.indexer.include_graph
        except AttributeError:
            return isolates

        for included_file in include_graph.get_transitive_includes(filepath):
            cached = server.indexer.get_cached_file(included_file)
            if cached is None:
                continue
            for sym in cached.symbols:
                if getattr(sym, "kind", None) == lsp.SymbolKind.Namespace:
                    isolates.append(sym.name)

    # Deduplicate while preserving order
    seen: set = set()
    unique: List[str] = []
    for name in isolates:
        if name not in seen:
            seen.add(name)
            unique.append(name)
    return unique


def _find_enclosing_test(
    server: Any,
    filepath: str,
) -> Optional[str]:
    """Find a test file whose include closure contains *filepath*.

    Returns the active test if it includes the file, otherwise
    picks the first available test scope.  Returns ``None`` if no
    test scope covers the file or if *filepath* is itself a test.
    """
    try:
        graph = server.indexer.requirement_graph
    except AttributeError:
        return None

    if not isinstance(graph, ScopedRequirementModel):
        return None

    # If the file IS a test file, no redirection needed
    if graph.has_test_scope(filepath):
        return None

    # Prefer the active test scope if it covers this file
    active = graph.get_active_scope()
    if active and active.is_file_in_scope(filepath):
        return active.test_file

    # Find any test that includes this file
    tests = graph.get_tests_for_file(filepath)
    if tests:
        return sorted(tests)[0]  # deterministic pick

    return None


async def _run_runner(
    server: Any,
    token: Optional[Union[str, int]],
    tool: str,
    run: Awaitable[Dict[str, Any]],
) -> Dict[str, Any]:
    """Await one Ivy runner under work-done progress; return the editor's shape.

    The VS Code extension reads ``success``, ``message``, ``output`` (one
    string per line) and ``duration``. A runner returns ``success``,
    ``error_summary``, ``raw_output`` and ``duration_seconds``; this converts
    one into the other. ``message`` is ``"OK"`` on success and the runner's
    error summary otherwise.

    Args:
        server: The language server.
        token: The client's work-done progress token, or None.
        tool: The Ivy tool's name, shown in the progress message.
        run: The runner call, not yet awaited.

    Returns:
        ``success``, ``message``, ``output`` and ``duration``.
    """
    if token is not None:
        # Skip progress if the client doesn't support work-done progress
        client_supports = server._client_supports_work_done_progress
        if not client_supports:
            token = None
        else:
            try:
                await server.work_done_progress.create_async(token)
                server.work_done_progress.begin(
                    token,
                    lsp.WorkDoneProgressBegin(
                        title="Ivy",
                        message=f"Running {tool}...",
                        cancellable=True,
                    ),
                )
            except Exception:
                logger.debug("Could not create progress token", exc_info=True)
                token = None  # fall back to no progress

    try:
        result = await run
    finally:
        if token is not None:
            try:
                server.work_done_progress.end(
                    token, lsp.WorkDoneProgressEnd(message="Done")
                )
            except Exception:
                logger.warning(
                    "Failed to end progress token %s",
                    token,
                    exc_info=True,
                )

    return {
        "success": result["success"],
        "message": "OK" if result["success"] else result["error_summary"],
        "output": result["raw_output"].splitlines(),
        "duration": result["duration_seconds"],
    }


def _redirect_to_enclosing_test(
    server: Any,
    uri: str,
    filepath: str,
    isolate: Optional[str],
    op_name: str,
) -> tuple:
    """Redirect a module file to its enclosing test if applicable.

    When the user invokes verify/showModel on a non-test module,
    we redirect to the enclosing test file and optionally infer the
    isolate from the module basename.

    Returns:
        ``(filepath, isolate, redirected)`` — *filepath* is the test
        file if redirection happened, original otherwise.
    """
    enclosing_test = _find_enclosing_test(server, filepath)
    if enclosing_test is None:
        return filepath, isolate, False

    slog.info(
        "Redirecting %s from module %s to test %s",
        op_name,
        filepath,
        enclosing_test,
        extra={
            "event": LogEvent(
                LogCategory.ACTIVITY,
                op_name,
                {"module": filepath, "test": enclosing_test},
            )
        },
    )

    if isolate is None:
        module_basename = os.path.basename(uri_to_path(uri)).replace(".ivy", "")
        # Read actual source for isolate detection
        enc_source = ""
        try:
            with open(enclosing_test, "r", encoding="utf-8", errors="replace") as f:
                enc_source = f.read()
        except OSError:
            logger.debug("Could not read %s for isolate detection", enclosing_test)
        all_isolates = _collect_all_isolates(server, enclosing_test, enc_source)
        if module_basename in all_isolates:
            isolate = module_basename

    return enclosing_test, isolate, True


def _extract_param(params: Any, dict_key: str) -> Optional[str]:
    """Extract first argument from LSP command params.

    Handles three param shapes:
    - list: unwraps one nesting level, returns first element.
      Both ``["quic_types"]`` and ``[["quic_types", "file://..."]]``
      yield ``"quic_types"``.
    - dict: returns ``params[dict_key]``.
    - object with ``.arguments``: treats ``.arguments`` as a list and
      applies the same unwrapping as the list path.

    Returns None if params is None, empty, or the extracted value is
    not a string.
    """
    raw: Any = None
    if isinstance(params, list) and params:
        first = params[0]
        # Unwrap one nesting level (e.g. workspace/executeCommand wrapping)
        if isinstance(first, list) and first:
            raw = first[0]
        else:
            raw = first
    elif isinstance(params, dict):
        raw = params.get(dict_key)
    elif params is not None:
        args = getattr(params, "arguments", None)
        if args:
            first = args[0]
            if isinstance(first, list) and first:
                raw = first[0]
            else:
                raw = first
    if raw is None:
        return None
    if not isinstance(raw, str):
        logger.warning(
            "Expected string parameter for %r, got %s: %r",
            dict_key,
            type(raw).__name__,
            raw,
        )
        return None
    return raw


@dataclass
class _ServerProxy:
    """Lightweight proxy exposing only the indexer for visualization handlers."""

    indexer: Any
    initializing: bool = False


def _track_start(srv: Any, op_type: str, filepath: str) -> Optional[str]:
    """Record the start of an Ivy CLI operation via the state tracker."""
    tracker = getattr(srv, "state_tracker", None)
    if tracker is None:
        return None
    return tracker.operation_tracker.record_start(op_type, filepath)


def _track_end(srv: Any, op_id: Optional[str], result: Dict[str, Any]) -> None:
    """Record the successful end of an Ivy CLI operation."""
    if op_id is None:
        return
    tracker = getattr(srv, "state_tracker", None)
    if tracker is None:
        return
    tracker.operation_tracker.record_end(
        op_id,
        success=result.get("success", False),
        message=result.get("message", ""),
        duration=result.get("duration", 0.0),
    )


def _track_error(srv: Any, op_id: Optional[str], exc: Exception) -> None:
    """Record a failed Ivy CLI operation."""
    if op_id is None:
        return
    tracker = getattr(srv, "state_tracker", None)
    if tracker is None:
        return
    tracker.operation_tracker.record_end(
        op_id, success=False, message=str(exc), duration=0.0
    )


async def _refresh_open_diagnostics_async(srv: Any) -> None:
    """Re-publish diagnostics for all open documents in parallel.

    Uses ``asyncio.gather`` to compute diagnostics for each open
    document concurrently via the thread-pool executor.
    """
    from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics

    try:
        items = list(srv.workspace.text_documents.items())
    except (AttributeError, TypeError):
        return

    loop = asyncio.get_running_loop()

    async def _process_one(uri: str, doc: Any) -> None:
        if not uri.startswith("file://"):
            return
        filepath = uri_to_path(uri)
        try:
            diags = await loop.run_in_executor(
                None,
                compute_diagnostics,
                srv.parser,
                doc.source or "",
                filepath,
                srv.indexer,
            )
            srv.text_document_publish_diagnostics(
                lsp.PublishDiagnosticsParams(
                    uri=uri, version=doc.version, diagnostics=diags
                )
            )
        except Exception:
            logger.warning("Failed to refresh diagnostics for %s", uri, exc_info=True)

    await asyncio.gather(*(_process_one(uri, doc) for uri, doc in items))
