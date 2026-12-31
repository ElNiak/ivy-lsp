"""Monitoring request handlers for the Ivy LSP server."""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from lsprotocol import types as lsp

from ivy_lsp import __version__
from ivy_lsp.core.indexer.include_resolver import DiskRefresh
from ivy_lsp.core.ivy_run import readiness
from ivy_lsp.core.protocols import IvyServerProtocol
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.lsp.client_address import client_path

logger = get_logger(__name__)

#: Held while the finding of a look at the folders is handed on: one at a time.
_hand_on_lock = threading.Lock()

# The status's name for each Ivy run, as the VS Code extension reads it.
_STATUS_TOOLS = {"check": "ivyCheck", "compile": "ivyc", "show": "ivyShow"}


# --- Pure handler functions (testable without LSP wiring) ---


def handle_server_status(server: IvyServerProtocol) -> Dict[str, Any]:
    """Return server status including mode, uptime, and tool availability.

    A tool is available when its Ivy run is ready: this server's interpreter
    can import the Ivy module the run would start. It is read at each request,
    so an Ivy installed or removed while the server runs shows at once.
    """
    mode = "full" if server.full_mode else "light"
    ready = readiness()["ready"]
    result = server.state_tracker.to_status_dict(
        mode=mode,
        version=__version__,
        tools={name: ready[run] for run, name in _STATUS_TOOLS.items()},
    )
    result["initializing"] = getattr(server, "initializing", False)
    return result


def handle_indexer_stats(server: IvyServerProtocol) -> Dict[str, Any]:
    """Return indexer statistics such as file, symbol, and edge counts."""
    if server.indexer is None:
        return {
            "fileCount": 0,
            "symbolCount": 0,
            "includeEdgeCount": 0,
            "testScopeCount": 0,
            "perFileErrors": [],
            "staleFiles": [],
            "lastIndexTime": None,
            "lastIndexDuration": None,
        }
    stats = server.indexer.get_stats()
    return {
        "fileCount": stats.file_count,
        "symbolCount": stats.symbol_count,
        "includeEdgeCount": stats.include_edge_count,
        "testScopeCount": stats.test_scope_count,
        "perFileErrors": stats.per_file_errors,
        "staleFiles": stats.stale_files,
        "lastIndexTime": stats.last_index_time,
        "lastIndexDuration": stats.last_index_duration,
    }


def handle_operation_history(server: IvyServerProtocol) -> Dict[str, Any]:
    """Return the recent operation history from the state tracker."""
    history = server.state_tracker.operation_tracker.get_history()
    ops = []
    for rec in history:
        start_iso = datetime.fromtimestamp(rec.start_time, tz=timezone.utc).isoformat()
        ops.append(
            {
                "type": rec.type,
                "file": rec.file,
                "startTime": start_iso,
                "duration": rec.duration or 0,
                "success": rec.success or False,
                "message": rec.message,
            }
        )
    return {"operations": ops}


def handle_reindex(
    server: IvyServerProtocol,
    on_removed: Optional[Callable[[List[str]], None]] = None,
) -> Dict[str, Any]:
    """Read the workspace from disk again, re-index it, and return the result.

    A file found gone from disk leaves the semantic model, the analysis
    pipeline's record, the compile cache, the diagnostic cache and the
    requirement graph's compile-found actions; the removed paths are then
    handed to *on_removed*, which clears them in the editor. Once the record
    is cleared, the covered files are swept through Tier 1 beside the new deep
    index, as at a start.

    Args:
        server: The language server.
        on_removed: Receives the removed files' paths, sorted, when any file
            was removed.

    Returns:
        ``success`` and a ``message`` for the editor.
    """
    if server.indexer is None:
        return {"success": False, "message": "No indexer available"}
    try:
        server.state_tracker.set_indexing()
        start = time.time()
        refresh = server.indexer.reindex()
        removed = sorted(refresh.removed)
        _forget_removed_files(server, removed)
        server.start_tier1_sweep()
        duration = time.time() - start
        server.state_tracker.set_indexed(duration)
        if removed and on_removed is not None:
            on_removed(removed)
        return {"success": True, "message": f"Re-indexed in {duration:.1f}s"}
    except Exception as e:
        server.state_tracker.set_index_error(str(e))
        return {"success": False, "message": str(e)}


def handle_clear_cache(
    server: IvyServerProtocol,
    on_removed: Optional[Callable[[List[str]], None]] = None,
) -> Dict[str, Any]:
    """Re-index the workspace, then forget every compile result the server holds.

    Everything :func:`handle_reindex` does happens first, so the staging
    folder is re-linked in place, never removed. Then the language server's
    compiler manager forgets every cached result, and its next bulk compile
    compiles every test again; the requirement graph forgets every test's
    compile-found actions with them. The MCP process's manager is not
    reached.

    Args:
        server: The language server.
        on_removed: As for :func:`handle_reindex`.

    Returns:
        ``success`` and a ``message`` for the editor.
    """
    result = handle_reindex(server, on_removed)
    if not result["success"]:
        return result
    try:
        if server.compiler_manager is not None:
            server.compiler_manager.invalidate_all()
        if server.indexer is not None:
            server.indexer.requirement_graph.drop_compile_found()
        return {"success": True, "message": "Cache cleared and re-indexed"}
    except Exception as e:
        return {"success": False, "message": str(e)}


def _forget_removed_files(server: IvyServerProtocol, removed: List[str]) -> List[str]:
    """Drop files gone from disk from the index, the model, the record and the caches.

    The one forget for a Re-index, the look at the workspace's folders and
    ``ivy_index``'s refresh. The index's own rows of a gone file go too
    (``forget_files``): a Re-index has already left them out by then, and
    nothing else rebuilds the index after a look or a refresh.

    Returns:
        The files that included a gone file, which its includer pass owes a
        re-index; none after a Re-index.
    """
    if not removed:
        return []
    includers = (
        server.indexer.forget_files(removed) if server.indexer is not None else []
    )
    model = server.semantic_model
    manager = server.compiler_manager
    diagnostics = getattr(server, "diagnostic_cache", None)
    graph = server.indexer.requirement_graph if server.indexer is not None else None
    for path in removed:
        if model is not None:
            model.remove_file(path)
        if manager is not None:
            manager.invalidate(path)
        if graph is not None:
            graph.drop_compile_found(path)
        if diagnostics is not None:
            for uri in _addresses(server, path):
                diagnostics.invalidate(uri)
    if server.analysis_pipeline is not None:
        server.analysis_pipeline.invalidate_files(set(removed))
    return includers


def follow_disk_refresh(
    server: Any,
    refresh: DiskRefresh,
    own: Optional[str] = None,
    loop: Optional[asyncio.AbstractEventLoop] = None,
) -> None:
    """Bring the server's view to a refresh of its workspace files from disk.

    The one follow-up of the look at the workspace's folders, at a tool call, a
    verify, a compile, a refresh of the open documents or a document event, and
    of ``ivy_index``'s refresh. Each removed file is forgotten as a Re-index
    forgets it and cleared in the editor. One that is there again is not: it is an
    arrival of a later look, which can have been handed on before this one. The files
    that included a removed one, and each added file but *own*, are re-indexed on the
    server's event loop by the entry the diagnostics publisher registers
    (``reindex_after_disk_refresh``): an added file gets the Live re-index an open
    gives it, without being opened. Nothing here waits for that.

    A caller hands on a refresh that found no file added or removed too: a file that
    went and returned between two looks can have left an open document a wrong list.

    Args:
        server: The language server.
        refresh: What the refresh found added and removed.
        own: The file of the document event that looked, which that event
            analyses itself.
        loop: The server's event loop; ``server.event_loop`` when not given.
    """
    loop = loop if loop is not None else getattr(server, "event_loop", None)
    with _hand_on_lock:
        gone = refresh.removed
        if gone and server.indexer is not None:
            gone = gone.difference(server.indexer.resolver.find_all_ivy_files())
        removed = sorted(gone)
        includers = _forget_removed_files(server, removed)
        if removed:
            if loop is None or _running_loop() is loop:
                _publish_empty(server, removed)
            else:
                loop.call_soon_threadsafe(_publish_empty, server, removed)
        added = sorted(path for path in refresh.added if path != own)
        entry = getattr(server, "reindex_after_disk_refresh", None)
        if entry is not None:
            entry(added, removed, includers, loop)


def _running_loop() -> Optional[asyncio.AbstractEventLoop]:
    """The event loop running in this thread, or None."""
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _addresses(server: Any, path: str) -> List[str]:
    """The URIs a file's diagnostics may stand at: its real one and the client's."""
    spelled = client_path(server, path)
    return [Path(each).as_uri() for each in dict.fromkeys((path, spelled))]


def _publish_empty(server: Any, paths: List[str]) -> None:
    """Publish an empty diagnostics list for each file, as a closed document gets."""
    for uri in [uri for path in paths for uri in _addresses(server, path)]:
        try:
            server.text_document_publish_diagnostics(
                lsp.PublishDiagnosticsParams(uri=uri, diagnostics=[])
            )
        except Exception:
            logger.warning("Clearing the diagnostics of %s failed", uri, exc_info=True)


def _clear_in_editor(
    server: Any, loop: asyncio.AbstractEventLoop
) -> Callable[[List[str]], None]:
    """Return a hand-off that clears files' diagnostics in the editor, on *loop*.

    The handlers run in a worker thread, and a publish belongs on the event
    loop, so the hand-off only schedules it there.
    """

    def clear(paths: List[str]) -> None:
        loop.call_soon_threadsafe(_publish_empty, server, paths)

    return clear


def handle_feature_status(server: IvyServerProtocol) -> Dict[str, Any]:
    """Compute per-feature availability status."""
    from ivy_lsp.lsp.ui.status import IndexingState

    features = []
    is_full = server.full_mode
    has_indexer = server.indexer is not None
    indexing = server.state_tracker.indexing_state
    indexer_ok = has_indexer and indexing == IndexingState.IDLE
    indexer_loading = has_indexer and indexing == IndexingState.INDEXING
    has_graph = has_indexer and server.indexer.requirement_graph is not None
    has_pipeline = server.analysis_pipeline is not None
    has_model = server.semantic_model is not None
    has_parser = server.parser is not None

    # --- Code Lens ---
    if indexer_loading:
        features.append(
            {
                "id": "codeLens",
                "name": "Code Lens",
                "status": "loading",
                "reason": "Indexing in progress",
                "dependsOn": ["indexing"],
            }
        )
    elif not indexer_ok:
        features.append(
            {
                "id": "codeLens",
                "name": "Code Lens",
                "status": "unavailable",
                "reason": "Requires successful indexing",
                "dependsOn": ["indexing"],
            }
        )
    else:
        features.append(
            {
                "id": "codeLens",
                "name": "Code Lens",
                "status": "ready",
                "reason": (
                    "Requirement graph available" if has_graph else "Index available"
                ),
                "dependsOn": ["indexing"],
            }
        )

    # --- Document Symbols ---
    if has_parser and is_full:
        features.append(
            {
                "id": "documentSymbols",
                "name": "Document Symbols",
                "status": "ready",
                "reason": "Full parser available",
            }
        )
    elif has_parser:
        features.append(
            {
                "id": "documentSymbols",
                "name": "Document Symbols",
                "status": "degraded",
                "reason": "Fallback parser (light mode)",
            }
        )
    else:
        features.append(
            {
                "id": "documentSymbols",
                "name": "Document Symbols",
                "status": "unavailable",
                "reason": "No parser available",
            }
        )

    # --- Diagnostics ---
    features.append(
        {
            "id": "diagnostics",
            "name": "Diagnostics",
            "status": "ready" if is_full else "degraded",
            "reason": (
                "Full diagnostics active"
                if is_full
                else "Structural checks only (light mode)"
            ),
        }
    )

    # --- Semantic Analysis ---
    if not has_pipeline:
        features.append(
            {
                "id": "semanticAnalysis",
                "name": "Semantic Analysis",
                "status": "unavailable",
                "reason": "Pipeline not initialized",
            }
        )
    elif not is_full:
        features.append(
            {
                "id": "semanticAnalysis",
                "name": "Semantic Analysis",
                "status": "degraded",
                "reason": "Tier 1 only (light mode, no z3)",
            }
        )
    else:
        features.append(
            {
                "id": "semanticAnalysis",
                "name": "Semantic Analysis",
                "status": "ready",
                "reason": "All tiers available",
            }
        )

    # --- RFC Coverage ---
    if not has_model:
        features.append(
            {
                "id": "rfcCoverage",
                "name": "RFC Coverage",
                "status": "unavailable",
                "reason": "Semantic model not initialized",
                "dependsOn": ["semanticAnalysis"],
            }
        )
    else:
        model_ready = server.semantic_model.node_count() > 0
        rfc_feature: Dict[str, Any] = {
            "id": "rfcCoverage",
            "name": "RFC Coverage",
            "status": "ready" if model_ready else "degraded",
            "reason": (
                f"Semantic model active ({server.semantic_model.node_count()} nodes)"
                if model_ready
                else "No data in semantic model yet"
            ),
            "dependsOn": ["semanticAnalysis"],
        }
        if model_ready:
            try:
                from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement
                from ivy_lsp.core.semantic.rfc_annotations import compute_coverage

                annotations = server.semantic_model.get_nodes_by_type(RfcAnnotation)
                reqs_list = server.semantic_model.get_nodes_by_type(RfcRequirement)
                reqs = {r.id: r for r in reqs_list}
                if reqs:
                    stats = compute_coverage(annotations, reqs)
                    coverage_payload: Dict[str, Any] = {
                        "total": stats.total,
                        "covered": stats.covered,
                        "uncovered": stats.uncovered,
                        "byLevel": stats.by_level,
                    }
                    # Exact-match coverage counting (see compute_coverage's
                    # docstring) can report a lower "covered" number than a
                    # reader may expect from a prior run. summaryLine and
                    # warnings are additive fields -- omitted when there is
                    # nothing to explain -- so a client reading only the
                    # known total/covered/uncovered/byLevel keys is
                    # unaffected, while one that surfaces them can show WHY
                    # the number dropped instead of it reading as a
                    # regression.
                    if stats.summary_line:
                        coverage_payload["summaryLine"] = stats.summary_line
                    if stats.warnings:
                        coverage_payload["warnings"] = stats.warnings
                    rfc_feature["coverage"] = coverage_payload
            except Exception:
                logger.debug("RFC coverage stats unavailable", exc_info=True)
        features.append(rfc_feature)

    # --- Navigation (completion, definition, hover, references) ---
    if indexer_loading:
        features.append(
            {
                "id": "navigation",
                "name": "Navigation",
                "status": "loading",
                "reason": "Indexing in progress",
                "dependsOn": ["indexing"],
            }
        )
    elif indexer_ok:
        features.append(
            {
                "id": "navigation",
                "name": "Navigation",
                "status": "ready",
                "reason": "Index available",
                "dependsOn": ["indexing"],
            }
        )
    else:
        features.append(
            {
                "id": "navigation",
                "name": "Navigation",
                "status": "unavailable",
                "reason": "Requires indexing",
                "dependsOn": ["indexing"],
            }
        )

    # --- Pipeline state ---
    pipeline_state = {
        "tier1FileCount": 0,
        "tier2FileCount": 0,
        "tier3FileCount": 0,
        "tier3Running": False,
        "tier3Succeeded": 0,
        "tier3Failed": 0,
        "tier3CurrentFile": None,
        "tier3LastFile": None,
        "tier3LastCompletedAt": None,
        "tier3Pending": 0,
        "semanticNodeCount": 0,
        "semanticEdgeCount": 0,
        "semanticModelReady": False,
        "bulkAnalysisRunning": False,
        "bulkAnalysisTotal": 0,
        "bulkAnalysisCompleted": 0,
        "bulkCompileRunning": False,
        "bulkCompileTotal": 0,
        "bulkCompileCompleted": 0,
        "bulkCompileSkipped": None,
        "cachedFiles": 0,
        "activeProcesses": 0,
        "maxConcurrent": 0,
    }
    if has_pipeline:
        pipeline_state = server.analysis_pipeline.get_pipeline_state()

    return {"features": features, "analysisPipeline": pipeline_state}


def handle_deep_index_progress(
    server: IvyServerProtocol, params: dict | None = None
) -> Dict[str, Any]:
    """Return current deep indexing progress.

    By default only summary counts are returned.  Pass
    ``includeFileStatuses: true`` to include the per-file detail array
    (which can be large for workspaces with many test files).
    """
    if server.indexer is None:
        result: Dict[str, Any] = {
            "running": False,
            "totalTests": 0,
            "completedTests": 0,
            "currentFile": None,
            "startedAt": None,
            "elapsedSeconds": None,
            "fileStatusCount": 0,
        }
        if (params or {}).get("includeFileStatuses", False):
            result["fileStatuses"] = []
        return result
    # Thread-safe snapshot via the public accessor — all fields are
    # captured under _progress_lock in a single call.
    snap = server.indexer.get_deep_index_progress()
    running = snap["running"]
    total_tests = snap["total_test_files"]
    completed_tests = snap["completed_test_files"]
    current_file = snap["current_file"]
    started_at = snap["started_at"]
    file_status_count = snap["file_status_count"]
    include_files = (params or {}).get("includeFileStatuses", False)
    file_statuses_snapshot = (
        list(snap["file_statuses"].values()) if include_files else []
    )

    elapsed = None
    started_at_iso = None
    if started_at is not None:
        elapsed = round(time.time() - started_at, 1)
        started_at_iso = datetime.fromtimestamp(started_at, tz=timezone.utc).isoformat()

    result: Dict[str, Any] = {
        "running": running,
        "totalTests": total_tests,
        "completedTests": completed_tests,
        "currentFile": current_file,
        "startedAt": started_at_iso,
        "elapsedSeconds": elapsed,
        "fileStatusCount": file_status_count,
    }

    if include_files:
        result["fileStatuses"] = [
            {
                "file": s.filepath,
                "shallowIndexed": s.shallow_indexed,
                "deepParseAttempted": s.deep_parse_attempted,
                "deepParseSucceeded": s.deep_parse_succeeded,
                "parseError": s.parse_error,
                "parseDuration": (
                    round(s.parse_duration, 2) if s.parse_duration is not None else None
                ),
            }
            for s in file_statuses_snapshot
        ]

    return result


def handle_compilation_progress(server: IvyServerProtocol) -> Dict[str, Any]:
    """Return current bulk compilation progress.

    Reads from the unified ``AnalysisPipeline.get_pipeline_state()``
    which includes both bulk compile tracking and CompilerManager stats.
    ``skipped`` is why the start-up bulk compile was skipped, or None.
    """
    pipeline = server.analysis_pipeline
    if pipeline is not None:
        ps = pipeline.get_pipeline_state()
        return {
            "running": ps.get("bulkCompileRunning", False),
            "total": ps.get("bulkCompileTotal", 0),
            "completed": ps.get("bulkCompileCompleted", 0),
            "skipped": ps.get("bulkCompileSkipped"),
            "cachedFiles": ps.get("cachedFiles", 0),
            "activeProcesses": ps.get("activeProcesses", 0),
            "maxConcurrent": ps.get("maxConcurrent", 0),
        }
    return {
        "running": False,
        "total": 0,
        "completed": 0,
        "skipped": None,
        "cachedFiles": 0,
        "activeProcesses": 0,
        "maxConcurrent": 0,
    }


def handle_analysis_pipeline_detail(
    server: IvyServerProtocol, params: dict | None = None
) -> Dict[str, Any]:
    """The analysis pipeline: tiers, T3 per file, compilation, bulk, semantic."""
    has_pipeline = server.analysis_pipeline is not None

    # Tier counts
    if has_pipeline:
        ps = server.analysis_pipeline.get_pipeline_state()
    else:
        ps = {
            "tier1FileCount": 0,
            "tier2FileCount": 0,
            "tier3FileCount": 0,
            "tier3Running": False,
            "tier3Succeeded": 0,
            "tier3Failed": 0,
            "tier3CurrentFile": None,
            "tier3LastFile": None,
            "tier3LastCompletedAt": None,
            "tier3Pending": 0,
            "semanticNodeCount": 0,
            "semanticEdgeCount": 0,
            "semanticModelReady": False,
            "bulkAnalysisRunning": False,
            "bulkAnalysisTotal": 0,
            "bulkAnalysisCompleted": 0,
            "bulkCompileRunning": False,
            "bulkCompileTotal": 0,
            "bulkCompileCompleted": 0,
            "bulkCompileSkipped": None,
            "cachedFiles": 0,
            "activeProcesses": 0,
            "maxConcurrent": 0,
        }

    # T3 detail
    include_results = (params or {}).get("includeFileResults", False)
    tier3: Dict[str, Any] = {
        "running": ps.get("tier3Running", False),
        "currentFile": ps.get("tier3CurrentFile"),
        "fileCount": ps.get("tier3FileCount", 0),
        "succeeded": ps.get("tier3Succeeded", 0),
        "failed": ps.get("tier3Failed", 0),
        "lastFile": ps.get("tier3LastFile"),
        "lastCompletedAt": ps.get("tier3LastCompletedAt"),
        "pending": ps.get("tier3Pending", 0),
    }
    if include_results and has_pipeline:
        tier3["results"] = server.analysis_pipeline.get_tier3_file_results()

    # Compilation status
    compilation = handle_compilation_progress(server)

    return {
        "tiers": {
            "t1": ps.get("tier1FileCount", 0),
            "t2": ps.get("tier2FileCount", 0),
            "t3": ps.get("tier3FileCount", 0),
        },
        "tier3": tier3,
        "compilation": compilation,
        "bulk": {
            "running": ps.get("bulkAnalysisRunning", False),
            "total": ps.get("bulkAnalysisTotal", 0),
            "completed": ps.get("bulkAnalysisCompleted", 0),
        },
        "semanticModel": {
            "nodeCount": ps.get("semanticNodeCount", 0),
            "edgeCount": ps.get("semanticEdgeCount", 0),
            "ready": ps.get("semanticModelReady", False),
        },
    }


def handle_test_feature_matrix(server: IvyServerProtocol) -> Dict[str, Any]:
    """Return the feature availability of every test scope, with its kind.

    Args:
        server: The language server.

    Returns:
        ``{"tests": [...]}``, one entry per test entry point or verification
        harness: its file, its scope kind, and each feature's availability.
    """
    if server.indexer is None:
        return {"tests": []}
    graph = server.indexer.requirement_graph
    if graph is None:
        return {"tests": []}
    # Snapshots via public accessors. The progress snapshot is taken under the
    # indexer's progress lock; iter_test_scopes() sorts the graph's scopes
    # without taking any lock.
    scopes = graph.iter_test_scopes()
    progress_snap = server.indexer.get_deep_index_progress()
    file_statuses = progress_snap["file_statuses"]

    tests = []
    for filepath, scope in scopes:
        status = file_statuses.get(filepath)
        deep_ok = status is not None and status.deep_parse_succeeded
        if deep_ok:
            features = {
                "completion": "ready",
                "definition": "ready",
                "hover": "ready",
                "diagnostics": "ready",
                "codeLens": "ready",
                "rfcCoverage": "degraded",
            }
        else:
            features = {
                "completion": "degraded",
                "definition": "degraded",
                "hover": "degraded",
                "diagnostics": "unavailable",
                "codeLens": "unavailable",
                "rfcCoverage": "unavailable",
            }
        tests.append({"file": filepath, "kind": scope.kind, "features": features})
    return {"tests": tests}


def handle_batch_status(server: IvyServerProtocol) -> Dict[str, Any]:
    """Return all monitoring data in one round-trip."""
    return {
        "serverStatus": handle_server_status(server),
        "indexerStats": handle_indexer_stats(server),
        "operationHistory": handle_operation_history(server),
        "featureStatus": handle_feature_status(server),
        "deepIndexProgress": handle_deep_index_progress(server),
        "testFeatureMatrix": handle_test_feature_matrix(server),
        "analysisPipelineDetail": handle_analysis_pipeline_detail(server),
    }


# --- LSP wiring ---


async def _read_again(
    server: Any, handle: Callable[..., Dict[str, Any]]
) -> Dict[str, Any]:
    """Re-index by *handle*, then publish the open documents again.

    Their lists may hold errors of included files that the disk has no more.
    """
    from ivy_lsp.lsp.commands_helpers import _refresh_open_diagnostics_async

    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        None, handle, server, _clear_in_editor(server, loop)
    )
    if result["success"]:
        await _refresh_open_diagnostics_async(server)
    return result


def register(server: Any) -> None:
    """Register monitoring request handlers on the server."""

    @server.feature("ivy/serverStatus")
    async def on_server_status(params: Any = None) -> Dict[str, Any]:
        return handle_server_status(server)

    @server.feature("ivy/indexerStats")
    async def on_indexer_stats(params: Any = None) -> Dict[str, Any]:
        return handle_indexer_stats(server)

    @server.feature("ivy/operationHistory")
    async def on_operation_history(params: Any = None) -> Dict[str, Any]:
        return handle_operation_history(server)

    @server.feature("ivy/reindex")
    async def on_reindex(params: Any = None) -> Dict[str, Any]:
        return await _read_again(server, handle_reindex)

    @server.feature("ivy/clearCache")
    async def on_clear_cache(params: Any = None) -> Dict[str, Any]:
        return await _read_again(server, handle_clear_cache)

    @server.feature("ivy/featureStatus")
    async def on_feature_status(params: Any = None) -> Dict[str, Any]:
        return handle_feature_status(server)

    @server.feature("ivy/deepIndexProgress")
    async def on_deep_index_progress(params: Any = None) -> Dict[str, Any]:
        return handle_deep_index_progress(
            server, params if isinstance(params, dict) else None
        )

    @server.feature("ivy/analysisPipelineDetail")
    async def on_analysis_pipeline_detail(params: Any = None) -> Dict[str, Any]:
        return handle_analysis_pipeline_detail(
            server, params if isinstance(params, dict) else None
        )

    @server.feature("ivy/testFeatureMatrix")
    async def on_test_feature_matrix(params: Any = None) -> Dict[str, Any]:
        return handle_test_feature_matrix(server)

    @server.feature("ivy/batchStatus")
    async def on_batch_status(params: Any = None) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, handle_batch_status, server)
