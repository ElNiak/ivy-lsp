"""Helper functions for Ivy LSP command handlers."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Union

from lsprotocol import types as lsp

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.ivy_run import RunResult
from ivy_lsp.core.patterns import EXPORT_RE
from ivy_lsp.infra.observability import (
    LogCategory,
    LogEvent,
    StructuredLogAdapter,
    get_logger,
)
from ivy_lsp.infra.utils import uri_to_path
from ivy_lsp.lsp.ui.status import IndexingState

logger = get_logger(__name__)
slog = StructuredLogAdapter(logger, {})


def _refusal_unless_ready(server: Any, run: str) -> Optional[Dict[str, Any]]:
    """Return the editor's refusal when *run* cannot start Ivy here.

    Args:
        server: The language server; ``server.ivy`` is its Ivy runner.
        run: ``"check"``, ``"compile"`` or ``"show"``.

    Returns:
        None when the run is ready; otherwise a failed result in the shape the
        editor reads, whose message is the runner's readiness sentence.
    """
    readiness = server.ivy.readiness()
    if readiness["ready"][run]:
        return None
    return {
        "success": False,
        "message": readiness["refusal"],
        "output": [],
        "duration": 0.0,
    }


async def _follow_workspace_folders(server: Any, own: Optional[str] = None) -> bool:
    """Bring the server to the disk if a workspace folder changed since the last look.

    Run before a verify, a compile, a model display, a recompile of all tests or a
    refresh of the open documents, as every MCP tool call does before its body, and
    at a document event. The folders that Ivy runs in are linked anew, so that Ivy
    finds a file added since. No later look finds a change again. So what it owes is
    scheduled here (``follow_disk_refresh``), and nothing waits for it. The look is a
    stat per folder, off the event loop; a failed one is logged, and the caller goes
    on with the folders it has.

    Args:
        server: The language server.
        own: The file that the caller indexes itself, by its absolute path.

    Returns:
        Whether the look found *own* added.
    """
    resolver = getattr(getattr(server, "indexer", None), "resolver", None)
    refresh_if_moved = getattr(resolver, "refresh_if_moved", None)
    if resolver is None or refresh_if_moved is None:
        return False
    from ivy_lsp.lsp.ui.monitoring import follow_disk_refresh

    loop = asyncio.get_running_loop()

    def look() -> bool:
        # In one step: a caller that is cancelled meanwhile loses no file.
        refresh = refresh_if_moved()
        if refresh is None:
            return False
        follow_disk_refresh(server, refresh, own, loop)
        return own in refresh.added

    try:
        return await asyncio.to_thread(look)
    except Exception:
        logger.warning("The look at the workspace's folders failed", exc_info=True)
        return False


def _last_walk(server: Any) -> Any:
    """Return the record of the server's last walk of the workspace's files.

    An Ivy run started now finds the files as that walk found them. A look at the
    folders that finds one changed puts a new record in its place, so the same object
    before and after a run says that no look found a change meanwhile.

    Args:
        server: The language server.

    Returns:
        The resolver's ``last_walk``; None before there is a resolver.
    """
    resolver = getattr(getattr(server, "indexer", None), "resolver", None)
    return getattr(resolver, "last_walk", None)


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


def _scoped_graph(indexer: Any) -> Optional[ScopedRequirementModel]:
    """Return the indexer's requirement graph when it carries test scopes."""
    graph = getattr(indexer, "requirement_graph", None)
    return graph if isinstance(graph, ScopedRequirementModel) else None


def _unready_index_state(server: Any) -> Optional[str]:
    """Say how the workspace index is not ready to name test entry points.

    A full index pass, at start-up or on Reindex, empties the requirement
    graph and computes test scopes only at its end; until then, or after a
    pass that failed before its end, a real entry point can have a row but no
    scope.

    Args:
        server: The language server.

    Returns:
        ``"is still being built"`` while the server is initializing or an
        index pass is running, ``"is not available"`` when there is no
        indexer or the last index pass failed, and None when the index is
        built.
    """
    tracker = getattr(server, "state_tracker", None)
    state = tracker.indexing_state if tracker is not None else None
    if getattr(server, "initializing", False) or state is IndexingState.INDEXING:
        return "is still being built"
    if getattr(server, "indexer", None) is None or state is IndexingState.ERROR:
        return "is not available"
    return None


def resolve_tester_target(server: Any, filepath: str, source: str) -> Optional[str]:
    """Return the file to compile as a tester for *filepath*, or None.

    The graph answers first (:meth:`ScopedRequirementModel.tester_target`):
    the file itself when it is a test entry point, else the enclosing test
    entry point. Only when the index holds no export/import row for the file
    yet is its own text read: the file is its own target when its path is
    placed as a test and *source* has an export line.

    Args:
        server: The language server; ``server.indexer`` may be None.
        filepath: The file saved or named by a command.
        source: The file's text the caller holds; it is not read again.

    Returns:
        The path to compile as a tester, or None when nothing is compiled.
    """
    indexer = getattr(server, "indexer", None)
    graph = _scoped_graph(indexer)
    if graph is not None:
        target = graph.tester_target(filepath)
        if target is not None:
            return target
    if indexer is None or indexer.holds_export_row(filepath):
        return None
    if indexer.is_file_placed_as_test(filepath) and EXPORT_RE.search(source):
        return filepath
    return None


def resolve_check_target(server: Any, filepath: str, source: str) -> Optional[str]:
    """Return the file to verify (``ivy_check``) for *filepath*, or None.

    The graph answers first (:meth:`ScopedRequirementModel.check_target`):
    the file itself when it has a test scope, else the enclosing test entry
    point, else the enclosing verification harness. Only when the index holds
    no export/import row for the file yet (or there is no index) is its own
    text read: the file is its own target when *source* has an export line.

    Args:
        server: The language server; ``server.indexer`` may be None.
        filepath: The file saved or named by a command.
        source: The file's text the caller holds; it is not read again.

    Returns:
        The path to check, or None when nothing is checked.
    """
    indexer = getattr(server, "indexer", None)
    graph = _scoped_graph(indexer)
    if graph is not None:
        target = graph.check_target(filepath)
        if target is not None:
            return target
    if indexer is not None and indexer.holds_export_row(filepath):
        return None
    return filepath if EXPORT_RE.search(source) else None


@asynccontextmanager
async def _work_done_progress(
    server: Any, token: Optional[Union[str, int]], tool: str
) -> AsyncIterator[None]:
    """Report one Ivy run to the client as work-done progress.

    Progress begins with "Running <tool>..." and ends with "Done", also when
    the run raises. Without a token, or when the client does not support
    work-done progress, nothing is reported.

    Args:
        server: The language server.
        token: The client's work-done progress token, or None.
        tool: The Ivy tool's name, shown in the progress message.

    Yields:
        Nothing; the run happens inside the ``async with`` block.
    """
    if token is not None:
        # Skip progress if the client doesn't support work-done progress
        client_supports = server.client_supports_work_done_progress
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
        yield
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


def _editor_result(run: RunResult) -> Dict[str, Any]:
    """Return an Ivy run in the shape the VS Code extension reads.

    The extension reads ``success``, ``message``, ``output`` (one string per
    line) and ``duration``. ``message`` is ``"OK"`` on success and the run's
    error summary otherwise.

    Args:
        run: The Ivy run's result.

    Returns:
        ``success``, ``message``, ``output`` and ``duration``.
    """
    return {
        "success": run["success"],
        "message": "OK" if run["success"] else run["error_summary"],
        "output": run["raw_output"].splitlines(),
        "duration": run["duration_seconds"],
    }


def _redirect_to_enclosing_test(
    server: Any,
    uri: str,
    filepath: str,
    isolate: Optional[str],
    op_name: str,
) -> tuple:
    """Redirect verify/showModel on *filepath* to its check target.

    The check target (:meth:`ScopedRequirementModel.check_target`) is the
    file itself when it has a test scope, else the enclosing test entry
    point, else the enclosing verification harness. A file that is its own
    target, or that no scope encloses, is not redirected. On a redirect with
    no isolate given, the isolate is inferred from the module's basename.

    Only the graph is read: for a file the index holds no row for, the
    no-row fallback could name only the file itself, which is no redirect.

    Args:
        server: The language server.
        uri: The document's URI.
        filepath: The document's path.
        isolate: The isolate given or detected, or None.
        op_name: The command's name, for the log line.

    Returns:
        ``(filepath, isolate, redirected)`` — *filepath* is the check
        target if redirection happened, original otherwise.
    """
    graph = _scoped_graph(getattr(server, "indexer", None))
    target = None if graph is None else graph.check_target(filepath)
    if target is None or target == filepath:
        return filepath, isolate, False

    slog.info(
        "Redirecting %s from module %s to test %s",
        op_name,
        filepath,
        target,
        extra={
            "event": LogEvent(
                LogCategory.ACTIVITY,
                op_name,
                {"module": filepath, "test": target},
            )
        },
    )

    if isolate is None:
        module_basename = os.path.basename(uri_to_path(uri)).replace(".ivy", "")
        # Read actual source for isolate detection
        enc_source = ""
        try:
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                enc_source = f.read()
        except OSError:
            logger.debug("Could not read %s for isolate detection", target)
        all_isolates = _collect_all_isolates(server, target, enc_source)
        if module_basename in all_isolates:
            isolate = module_basename

    return target, isolate, True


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

    The workspace's folders are looked at first, so that a list finds no file whose
    going a later look would miss. Each document's list is made on a worker thread.
    The semantic model is read, never brought up to date, so a list holds what the
    model finds, as an event's list does.
    """
    from ivy_lsp.lsp.diagnostics.publisher import make_list_again

    await _follow_workspace_folders(srv)
    try:
        documents = list(srv.workspace.text_documents.values())
    except (AttributeError, TypeError):
        return
    # The address is read from the document: the workspace's own key for it is
    # unquoted, which names another file when the path holds a "#" or a "%".
    files = [doc for doc in documents if doc.uri.startswith("file://")]
    await asyncio.gather(*(make_list_again(srv, doc) for doc in files))
