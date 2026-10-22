"""Custom Ivy tool commands: verify, compile, show model."""

from __future__ import annotations

import logging
from typing import Any, Dict

from lsprotocol import types as lsp

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.ivy_run import (
    IvyRunner,
    RunWorkspace,
    ServerInterpreter,
    document_diagnostics,
)
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import LogCategory, LogEvent, StructuredLogAdapter
from ivy_lsp.infra.utils import uri_to_path
from ivy_lsp.infra.utils.validation import validate_ivy_param as _validate_ivy_param
from ivy_lsp.lsp.commands_helpers import (
    _collect_all_isolates,
    _detect_isolate_from_params,
    _editor_result,
    _find_enclosing_test,
    _redirect_to_enclosing_test,
    _refresh_open_diagnostics_async,
    _refusal_unless_ready,
    _runner_staging,
    _track_end,
    _track_error,
    _track_start,
    _work_done_progress,
)

logger = logging.getLogger(__name__)
slog = StructuredLogAdapter(logger, {})


def register(server: Any) -> None:
    """Register custom Ivy command handlers, and the runner they start Ivy through.

    ``server.ivy`` is the server's Ivy runner. It reads the include resolver,
    its staging root and the workspace root when each run starts, so a
    resolver the indexer builds later is the one a run stages through.
    """

    def _run_workspace() -> RunWorkspace:
        staging = _runner_staging(server)
        indexer = getattr(server, "indexer", None)
        return RunWorkspace(
            resolver=staging["resolver"],
            staging_dir=staging["staging_dir"],
            workspace_root=getattr(indexer, "_workspace_root", ""),
        )

    server.ivy = IvyRunner(ServerInterpreter(), _run_workspace)

    @server.feature("ivy/verify")
    async def ivy_verify(params) -> Dict[str, Any]:
        uri = params.textDocument.uri
        document = uri_to_path(uri)
        token = getattr(params, "workDoneToken", None)

        isolate, _ = _detect_isolate_from_params(server, uri, params)

        # Redirect module files to their enclosing test
        filepath, isolate, redirected = _redirect_to_enclosing_test(
            server, uri, document, isolate, "verify"
        )

        op_id = _track_start(server, "verify", filepath)
        refusal = _refusal_unless_ready(server, "check")
        if refusal is not None:
            _track_end(server, op_id, refusal)
            return refusal
        checked_isolate = _validate_ivy_param(isolate) if isolate else None

        try:
            async with _work_done_progress(server, token, "ivy_check"):
                run = await server.ivy.check(
                    filepath,
                    isolate=checked_isolate,
                    timeout=get_config().verify_timeout,
                    coi=not (redirected and not isolate),
                )
            result = _editor_result(run)
            result["isolate"] = isolate

            # A run of a test reports on every file it includes; the
            # document shows only its own diagnostics.
            from ivy_lsp.lsp.diagnostics.compute import diagnostics_from_run

            deep_diags = [
                d.to_lsp()
                for d in diagnostics_from_run(document_diagnostics(run, document))
            ]
            result["diagnosticCount"] = len(deep_diags)

            # Publish merged diagnostics
            from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics

            doc = server.workspace.get_text_document(uri)
            base_diags = compute_diagnostics(
                server.parser, doc.source or "", filepath, server.indexer
            )
            server.text_document_publish_diagnostics(
                lsp.PublishDiagnosticsParams(
                    uri=uri, version=doc.version, diagnostics=base_diags + deep_diags
                )
            )

            _track_end(server, op_id, result)
            return result
        except Exception as e:
            _track_error(server, op_id, e)
            raise

    @server.feature("ivy/compile")
    async def ivy_compile(params) -> Dict[str, Any]:
        uri = params.textDocument.uri
        filepath = uri_to_path(uri)
        token = getattr(params, "workDoneToken", None)
        target = getattr(params, "target", "test")

        # Redirect module files to their enclosing test
        enclosing_test = _find_enclosing_test(server, filepath)
        if enclosing_test is not None:
            slog.info(
                "Redirecting ivyc from module %s to test %s",
                filepath,
                enclosing_test,
                extra={
                    "event": LogEvent(
                        LogCategory.ACTIVITY,
                        "compile",
                        {"module": filepath, "test": enclosing_test},
                    )
                },
            )
            filepath = enclosing_test

        op_id = _track_start(server, "compile", filepath)
        refusal = _refusal_unless_ready(server, "compile")
        if refusal is not None:
            _track_end(server, op_id, refusal)
            return refusal
        checked_target = _validate_ivy_param(target)

        try:
            async with _work_done_progress(server, token, "ivyc"):
                run = await server.ivy.compile(
                    filepath,
                    target=checked_target,
                    timeout=get_config().tool_compile_timeout,
                )
            result = _editor_result(run)
            _track_end(server, op_id, result)
            return result
        except Exception as e:
            _track_error(server, op_id, e)
            raise

    @server.feature("ivy/showModel")
    async def ivy_show_model(params) -> Dict[str, Any]:
        uri = params.textDocument.uri
        filepath = uri_to_path(uri)
        token = getattr(params, "workDoneToken", None)

        isolate, _ = _detect_isolate_from_params(server, uri, params)

        # If still no isolate, collect from file + transitive includes
        if isolate is None:
            doc = server.workspace.get_text_document(uri)
            source = doc.source or ""
            all_isolates = _collect_all_isolates(server, filepath, source)
            if len(all_isolates) == 1:
                isolate = all_isolates[0]
            elif len(all_isolates) > 1:
                return {
                    "success": False,
                    "message": "Multiple isolates found — please select one",
                    "output": [],
                    "duration": 0.0,
                    "availableIsolates": all_isolates,
                }

        # Redirect module files to their enclosing test to avoid
        # circular-include "redefining" errors (mirrors ivy_to_cpp.py).
        filepath, isolate, redirected = _redirect_to_enclosing_test(
            server, uri, filepath, isolate, "show_model"
        )

        op_id = _track_start(server, "showModel", filepath)
        refusal = _refusal_unless_ready(server, "show")
        if refusal is not None:
            _track_end(server, op_id, refusal)
            return refusal
        checked_isolate = _validate_ivy_param(isolate) if isolate else None

        try:
            async with _work_done_progress(server, token, "ivy_show"):
                run = await server.ivy.show(
                    filepath,
                    isolate=checked_isolate,
                    timeout=get_config().show_model_timeout,
                    coi=not (redirected and not isolate),
                )
            result = _editor_result(run)
            result["isolate"] = isolate
            _track_end(server, op_id, result)
            return result
        except Exception as e:
            _track_error(server, op_id, e)
            raise

    @server.feature("ivy/setActiveTest")
    async def ivy_set_active_test(params: Any = None) -> Dict[str, Any]:
        """Set the active test scope for diagnostics and code lenses.

        On success, re-publishes diagnostics for all open documents
        so scoped filtering takes effect immediately.
        """
        if params is None:
            return {"success": False, "error": "No params provided"}

        test_file = getattr(params, "testFile", None)

        try:
            graph = server.indexer.requirement_graph
        except AttributeError:
            return {"success": False, "error": "Indexer not available"}

        if not isinstance(graph, ScopedRequirementModel):
            return {"success": False, "error": "Scoped model not available"}

        if test_file is not None and not graph.has_test_scope(test_file):
            active = graph.get_active_scope()
            return {
                "success": False,
                "error": f"Unknown test: {test_file}",
                "activeTest": active.test_file if active else None,
            }

        graph.set_active_test(test_file)
        active = graph.get_active_scope()

        await _refresh_open_diagnostics_async(server)

        return {
            "success": True,
            "activeTest": active.test_file if active else None,
        }

    @server.feature("ivy/listTests")
    async def ivy_list_tests(params: Any = None) -> Dict[str, Any]:
        """List all discovered test scopes with metadata."""
        try:
            graph = server.indexer.requirement_graph
        except AttributeError:
            return {"tests": [], "activeTest": None}

        if not isinstance(graph, ScopedRequirementModel):
            return {"tests": [], "activeTest": None}

        tests = []
        for _test_file, scope in graph.iter_test_scopes():
            tests.append(
                {
                    "testFile": scope.test_file,
                    "testerRole": scope.tester_role,
                    "exportCount": len(scope.exported_actions),
                    "importCount": len(scope.imported_actions),
                    "includeCount": len(scope.include_closure),
                }
            )

        active = graph.get_active_scope()
        return {
            "tests": tests,
            "activeTest": active.test_file if active else None,
        }

    # Extended commands (compiledModel, activeDocumentChanged, code-lens
    # handlers, recompileAll) are registered via commands_extended.py.
    from ivy_lsp.lsp.commands_extended import register_extended_commands

    register_extended_commands(server)
