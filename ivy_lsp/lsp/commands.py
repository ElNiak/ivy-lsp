"""Custom Ivy tool commands: verify, compile, show model."""

from __future__ import annotations

import asyncio
import os
from typing import Any, Dict

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.ivy_run import (
    IvyRunner,
    RunWorkspace,
    ServerInterpreter,
    document_diagnostics,
)
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import (
    LogCategory,
    LogEvent,
    StructuredLogAdapter,
    get_logger,
)
from ivy_lsp.infra.utils import path_as_written, uri_to_path
from ivy_lsp.infra.utils.validation import validate_ivy_param as _validate_ivy_param
from ivy_lsp.lsp.commands_helpers import (
    _collect_all_isolates,
    _detect_isolate_from_params,
    _editor_result,
    _follow_workspace_folders,
    _last_walk,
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

logger = get_logger(__name__)
slog = StructuredLogAdapter(logger, {})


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
            staging_dir=getattr(resolver, "staging_dir", None),
        )

    server.ivy = IvyRunner(ServerInterpreter(), _run_workspace)

    @server.feature("ivy/verify")
    async def ivy_verify(params) -> Dict[str, Any]:
        from ivy_lsp.lsp.diagnostics.included_files import is_open

        uri = params.textDocument.uri
        document = uri_to_path(uri)
        token = getattr(params, "workDoneToken", None)

        # A document that is closed during any wait of this verify gets no list.
        was_open = is_open(server, uri)
        started = server.diagnostic_cache.begin_list()
        # Before the check target is picked: a test that went is none.
        await _follow_workspace_folders(server)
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
            from ivy_lsp.lsp.diagnostics.compute import (
                check_structural_issues,
                compute_diagnostics,
                diagnostics_from_run,
                without_found_includes,
                without_repeats,
            )
            from ivy_lsp.lsp.diagnostics.publisher import (
                _publish_cached,
                _retry_list_later,
                is_on_disk,
                publish_list,
                store_and_ask_for_pull,
                without_includes_found_now,
            )

            checked_text = server.workspace.get_text_document(uri).source or ""
            # Ivy reads the disk, which holds another text beside an unsaved edit.
            was_on_disk = is_on_disk(document, checked_text)
            # What the server itself says as Ivy begins. The stored list counts too:
            # a file that came after the look at the folders is found by the
            # checks, but not by an Ivy that runs in a folder linked at that look.
            own_before = check_structural_issues(checked_text, document, server.indexer)
            stored_before = server.diagnostic_cache.get(uri)
            if stored_before is not None:
                own_before.extend(stored_before.diagnostics)
            walk = _last_walk(server)
            with server.diagnostic_cache.watch_saves(uri) as saved_texts:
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
            deep_diags = [
                d.to_lsp()
                for d in diagnostics_from_run(document_diagnostics(run, document))
            ]
            result["diagnosticCount"] = len(deep_diags)

            # A file that came while Ivy ran is counted before the list can find it:
            # a look after it went then misses it, and the list is made again.
            await _follow_workspace_folders(server)

            # Publish merged diagnostics
            doc = server.workspace.get_text_document(uri)
            source, version = doc.source or "", doc.version
            # When the document was edited while Ivy ran, Ivy's diagnostics are of
            # a text that is gone: they are neither stored nor shown.
            ivys = deep_diags if source == checked_text else None
            # The document's own fast list, whatever test the check ran on. The
            # semantic model is read, never brought up to date, so the list
            # holds what the model finds, as an event's list does. It is
            # computed on a worker thread, as the publisher's lists are: its
            # requirement reads can wait out a graph writer's hold.
            base_diags, begun, lost = None, 0, False
            for _ in range(2):
                walk_of_list = _last_walk(server)
                number = server.diagnostic_cache.begin_list()
                try:
                    made = await asyncio.get_running_loop().run_in_executor(
                        None,
                        compute_diagnostics,
                        server.parser,
                        source,
                        path_as_written(uri),
                        server.indexer,
                        getattr(server, "semantic_model", None),
                    )
                except TimeoutError as exc:
                    # The list's parse lost the parser lock: what Ivy said is shown
                    # without it, or beside the first list when the second one is
                    # lost. A retry brings an open document's list.
                    lost = True
                    _retry_list_later(server, doc, version, number, exc)
                    break
                # Each list goes with its own number: when the second one is lost, a
                # list that was begun after the first is newer than it.
                base_diags, begun = made, number
                # The list misses an include that went and returned as it was made,
                # and no later look would tell. It is then made again, but once only:
                # something may write into the folders all the time.
                await _follow_workspace_folders(server)
                if walk_of_list is _last_walk(server):
                    break
            # An edit made during that wait has its own event: a list of the older
            # text must not replace what that event stored, nor reach the client.
            # A document closed since was cleared by its close, and stays clear.
            closed = was_open and not is_open(server, uri)
            if not closed:
                # A document that was closed and opened again is another object.
                doc = server.workspace.get_text_document(uri)
            if (doc.source or "") == source and not closed:
                # Read on the event loop, so no save lands between this look and
                # the store.
                on_disk = is_on_disk(document, checked_text)
                if (on_disk and not was_on_disk) or saved_texts - {checked_text}:
                    # The file changed since Ivy started, or held another text for
                    # a while: which text it read is not known, so its diagnostics
                    # are neither stored nor shown.
                    ivys = None
                cache = server.diagnostic_cache
                stored = cache.get_merged_for_text(uri, source) is not None
                opened = is_open(server, uri)
                if not stored and cache.later_list_is_shown(uri, begun):
                    # That list was only shown, or was cleared by a close. This one is
                    # older: it takes its place neither on a closed file nor on one
                    # that was opened since and whose own list is on its way.
                    base_diags = None
                listed = base_diags
                if listed is None:
                    # An edit's list takes no parser lock.
                    listed = check_structural_issues(source, document, server.indexer)
                if ivys:
                    # A new file may have mended an include since Ivy began.
                    ivys = without_found_includes(own_before, listed, ivys)
                    if walk is not _last_walk(server):
                        # Ivy had no links yet, or a file may have gone and returned
                        # as it ran: an include that it missed counts only when the
                        # server misses it too.
                        ivys = without_includes_found_now(server, uri, source, ivys)
                # What is stored is shown: a pull answers with the same list. When a
                # later list was shown, only what Ivy said is stored, over a stored one.
                kept = stored or opened or not lost
                # Without a list of its own, this verify shows nothing over one that was
                # shown since it began and is not stored, but Ivy's errors on an open
                # file. A list of the file while it was open was cleared by its close,
                # and the file stays clear.
                silent = (
                    not stored
                    and not (opened and ivys)
                    and cache.later_list_is_shown(uri, started)
                )
                if base_diags is not None and kept:
                    publish_list(
                        server,
                        uri,
                        source,
                        doc.version,
                        base_diags,
                        begun,
                        parsed_after=begun,
                        deep=ivys,
                        deep_of_text=on_disk,
                    )
                elif base_diags is not None:
                    # The file is not open and no list of this text is stored. When the
                    # second list was lost, no retry follows, so the first one is shown
                    # but not stored. A pull makes the list anew.
                    cache.note_shown_list(uri, begun)
                    cache.invalidate(uri)
                    ivys = without_repeats(base_diags, ivys or [])
                    _publish_cached(server, uri, doc.version, [*base_diags, *ivys])
                elif ivys is not None and not silent:
                    # What Ivy said is stored over a list of the text only.
                    if stored or opened:
                        fast = None if stored else listed
                        store_and_ask_for_pull(server, uri, source, fast, ivys, on_disk)
                    else:
                        # No retry would complete a list stored for a file that is
                        # not open: a pull makes it. An older text's goes.
                        cache.invalidate(uri)
                        # What open documents report in the file stays shown where
                        # it stands; it is cleared at that address alone.
                        included = cache.included_errors
                        if included.addresses.get(document) == uri:
                            reported = included.of_file(document)
                            ivys = [*reported, *without_repeats(reported, ivys)]
                    _publish_cached(server, uri, doc.version, ivys)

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

        # Before the tester is picked: a test that went is none.
        await _follow_workspace_folders(server)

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

        # Before the isolate and the check target are picked: a test that went is none.
        await _follow_workspace_folders(server)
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
        if test_file:
            # The index knows a test by its real path.
            test_file = os.path.realpath(test_file)

        try:
            graph = server.indexer.requirement_graph
        except AttributeError:
            return {"success": False, "error": "Indexer not available"}

        if not isinstance(graph, ScopedRequirementModel):
            return {"success": False, "error": "Scoped model not available"}

        if test_file is not None and not graph.has_test_scope(test_file):
            active = graph.get_active_scope()
            unknown = f"Unknown test: {test_file}"
            return {
                "success": False,
                "error": (
                    unknown if test_file else "testFile is empty; null chooses no test"
                ),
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
