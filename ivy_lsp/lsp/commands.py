"""Custom Ivy tool commands: verify, compile, show model."""

from __future__ import annotations

import asyncio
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
    _redirect_to_enclosing_test,
    _refresh_open_diagnostics_async,
    _refusal_unless_ready,
    _scoped_graph,
    _track_end,
    _track_error,
    _track_start,
    _unready_index_state,
    _work_done_progress,
    resolve_tester_target,
)

logger = logging.getLogger(__name__)
slog = StructuredLogAdapter(logger, {})


async def _follow_workspace_folders(server: Any) -> None:
    """Relink the server's layer folders if a workspace folder moved on disk.

    Run before a compile picks its folder, as every MCP tool call does before
    its body: a layer file added since the last walk is linked first, so the
    compile runs through its layer folder rather than being refused. The look
    is a stat per folder, off the event loop; a failed look is logged and the
    compile goes on with the folders it has.

    Args:
        server: The language server.
    """
    resolver = getattr(getattr(server, "indexer", None), "resolver", None)
    refresh = getattr(resolver, "refresh_if_moved", None)
    if refresh is None:
        return
    try:
        await asyncio.to_thread(refresh)
    except Exception:
        logger.warning(
            "The look at the workspace's folders before ivy/compile failed",
            exc_info=True,
        )


def register(server: Any) -> None:
    """Register custom Ivy command handlers, and the runner they start Ivy through.

    ``server.ivy`` is the server's Ivy runner. It reads the include resolver
    and its staging root when each run starts, so a resolver the indexer
    builds later is the one a run stages through.
    """

    def _run_workspace() -> RunWorkspace:
        resolver = getattr(getattr(server, "indexer", None), "resolver", None)
        return RunWorkspace(
            resolver=resolver,
            staging_dir=getattr(resolver, "_staging_dir", None),
        )

    server.ivy = IvyRunner(ServerInterpreter(), _run_workspace)

    @server.feature("ivy/verify")
    async def ivy_verify(params) -> Dict[str, Any]:
        uri = params.textDocument.uri
        document = uri_to_path(uri)
        token = getattr(params, "workDoneToken", None)

        isolate, _ = _detect_isolate_from_params(server, uri, params)

        # Redirect a file to its check target: an enclosing test entry point,
        # else an enclosing verification harness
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
            from ivy_lsp.lsp.diagnostics.publisher import store_and_ask_for_pull

            doc = server.workspace.get_text_document(uri)
            source = doc.source or ""
            # The document's own fast list, whatever test the check ran on. The
            # semantic model is read, never brought up to date, so the list
            # holds what the model finds, as an event's list does. It is
            # computed on a worker thread, as the publisher's lists are: its
            # requirement reads can wait out a graph writer's hold.
            base_diags = await asyncio.get_running_loop().run_in_executor(
                None,
                compute_diagnostics,
                server.parser,
                source,
                document,
                server.indexer,
                getattr(server, "semantic_model", None),
            )
            # Both halves stored as published, so a pull is answered the same.
            store_and_ask_for_pull(
                server, uri, source, fast=base_diags, deep=deep_diags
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

        refusal = _refusal_unless_ready(server, "compile")
        if refusal is not None:
            op_id = _track_start(server, "compile", filepath)
            _track_end(server, op_id, refusal)
            return refusal

        # Only a test entry point compiles to a tester: the file itself, or
        # the one enclosing it. While the index is being built only its graph
        # is asked: a file it cannot place yet is not denied, and its own text
        # is not read as a stand-in. Once it is built, the document's text
        # (the open buffer, else the file on disk) decides only for a file
        # the index has no row for.
        unready = _unready_index_state(server)
        if unready is not None:
            graph = _scoped_graph(getattr(server, "indexer", None))
            tester = graph.tester_target(filepath) if graph is not None else None
        else:
            try:
                source = server.workspace.get_text_document(uri).source or ""
            except (OSError, UnicodeDecodeError):
                logger.warning(
                    "Could not read %s for ivy/compile", filepath, exc_info=True
                )
                source = ""
            tester = resolve_tester_target(server, filepath, source)
        if tester is None:
            if unready is not None:
                message = (
                    f"The workspace index {unready}, so ivy/compile cannot yet "
                    f"tell whether a test entry point encloses {filepath}. Try "
                    "again when indexing finishes."
                )
            else:
                message = (
                    f"No test entry point encloses {filepath}: ivy/compile "
                    "compiles only a test entry point, the file itself or one "
                    "that includes it."
                )
            op_id = _track_start(server, "compile", filepath)
            answer = {
                "success": False,
                "message": message,
                "output": [],
                "duration": 0.0,
            }
            _track_end(server, op_id, answer)
            return answer
        if tester != filepath:
            slog.info(
                "Redirecting ivyc from module %s to test %s",
                filepath,
                tester,
                extra={
                    "event": LogEvent(
                        LogCategory.ACTIVITY,
                        "compile",
                        {"module": filepath, "test": tester},
                    )
                },
            )
            filepath = tester

        op_id = _track_start(server, "compile", filepath)
        checked_target = _validate_ivy_param(target)

        try:
            await _follow_workspace_folders(server)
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

        # Redirect a file to its check target (an enclosing test entry point,
        # else an enclosing verification harness) to avoid circular-include
        # "redefining" errors (mirrors ivy_to_cpp.py).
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
