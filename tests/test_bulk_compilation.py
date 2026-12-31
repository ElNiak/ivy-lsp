"""Tests for bulk compilation delegation in the server.

The actual compilation logic now lives in ``AnalysisPipeline.run_bulk_tier3``
(tested in ``test_analysis_pipeline.py``).  These tests verify the
server-level wrapper ``_start_bulk_compilation_via_pipeline`` that:

* validates preconditions (pipeline, indexer, compiler_manager)
* checks the IVY_LSP_BULK_COMPILE env var
* collects test files from the ScopedRequirementModel
* delegates to pipeline.run_bulk_tier3
* sends ``ivy/compilationProgress`` notifications via ``_send_compilation_progress``

They also verify how the server's loop holds the compile that ``ivy/recompileAll``
starts: the end of the loop tells it to stop, and its failure is logged, as is a
start the loop's executor refuses.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import threading
import types
import weakref
from unittest.mock import MagicMock

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.core.compilation.ir import ActionIR, CompiledModuleIR
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.server import IvyLanguageServer
from tests.helpers.fake_compiler_manager import FakeCompilerManager

WAIT = 5.0  # seconds: the bound on every wait in this file


class FakeIndexer:
    """Minimal indexer stub."""

    def __init__(self, graph):
        self.requirement_graph = graph

    def active_entry_points(self):
        """Every test entry point: these tests set no active workspace."""
        return self.requirement_graph.list_test_entry_points()


class _NullAdapter:
    """No-op adapter for parser/enrichment/compiler."""

    def parse(self, source, filepath):
        return None

    def enrich(self, parse_result, source, filepath):
        return None

    def compile(self, source, filepath):
        from ivy_lsp.core.adapters.protocols import CompileResult

        return CompileResult(success=True, errors=[])


class TestBulkCompilationViaPipeline:
    """Test _start_bulk_compilation_via_pipeline on the server."""

    def _make_server(self, test_files=None, compile_results=None):
        """Build a minimal server-like object for testing."""
        graph = ScopedRequirementModel()
        if test_files:
            for tf in test_files:
                scope = TestScope(
                    test_file=tf,
                    include_closure=frozenset([tf]),
                    exported_actions=frozenset(["ext:send"]),
                    imported_actions=frozenset(),
                    tester_role="client",
                    kind="entry_point",
                )
                graph.register_test_scope(scope)

        fake_mgr = FakeCompilerManager(compile_results or {})

        adapter = _NullAdapter()
        model = SemanticModel()

        class Server:
            pass

        server = Server()
        server._compiler_manager = fake_mgr
        server._indexer = FakeIndexer(graph)
        server._semantic_model = model
        server._bulk_analysis_cancel = threading.Event()
        server._shutdown_event = threading.Event()
        server._client_supports_work_done_progress = False

        # Mock protocol for notification tests
        server.protocol = MagicMock()
        server.work_done_progress = MagicMock()

        # Bind the actual server methods
        server._start_bulk_compilation_via_pipeline = types.MethodType(
            IvyLanguageServer._start_bulk_compilation_via_pipeline, server
        )
        server._send_compilation_progress = types.MethodType(
            IvyLanguageServer._send_compilation_progress, server
        )
        server.make_progress_callback = types.MethodType(
            IvyLanguageServer.make_progress_callback, server
        )
        server._send_model_ready_notification = lambda: None

        # Create pipeline with notification callback wired to server
        pipeline = AnalysisPipeline(
            model=model,
            parser_adapter=adapter,
            enrichment_adapter=adapter,
            compiler_adapter=adapter,
            compiler_manager=fake_mgr,
            graph_provider=lambda: graph,
            notification_callback=server._send_compilation_progress,
        )
        server._analysis_pipeline = pipeline

        return server

    def test_no_pipeline_is_noop(self):
        server = self._make_server()
        server._analysis_pipeline = None
        # Should not raise
        server._start_bulk_compilation_via_pipeline()

    def test_no_indexer_is_noop(self):
        server = self._make_server()
        server._indexer = None
        server._start_bulk_compilation_via_pipeline()

    def test_no_compiler_manager_is_noop(self):
        server = self._make_server()
        server._compiler_manager = None
        server._start_bulk_compilation_via_pipeline()

    def test_no_test_files_is_noop(self):
        server = self._make_server(test_files=[])
        server._start_bulk_compilation_via_pipeline()
        assert len(server._compiler_manager.compile_calls) == 0

    def test_compiles_each_test_file(self, tmp_path):
        f1 = tmp_path / "test1.ivy"
        f2 = tmp_path / "test2.ivy"
        f1.write_text("#lang ivy1.8\ntype t\n")
        f2.write_text("#lang ivy1.8\ntype s\n")

        ir1 = CompiledModuleIR(
            actions={"ext:send": ActionIR(name="ext:send", is_exported=True)},
            success=True,
            source_file=str(f1),
        )
        ir2 = CompiledModuleIR(
            actions={"ext:recv": ActionIR(name="ext:recv", is_imported=True)},
            success=True,
            source_file=str(f2),
        )

        server = self._make_server(
            test_files=[str(f1), str(f2)],
            compile_results={str(f1): ir1, str(f2): ir2},
        )
        server._start_bulk_compilation_via_pipeline()
        assert len(server._compiler_manager.compile_calls) == 2
        assert str(f1) in server._compiler_manager.compile_calls
        assert str(f2) in server._compiler_manager.compile_calls

    def test_failed_ir_does_not_crash(self, tmp_path):
        f1 = tmp_path / "test1.ivy"
        f1.write_text("#lang ivy1.8\n")
        ir = CompiledModuleIR.empty(str(f1), errors=["parse error"])

        server = self._make_server(
            test_files=[str(f1)],
            compile_results={str(f1): ir},
        )
        # Should not raise even with failed IR
        server._start_bulk_compilation_via_pipeline()
        assert len(server._compiler_manager.compile_calls) == 1

    def test_env_var_disables_bulk_compile(self, tmp_path, monkeypatch):
        monkeypatch.setenv("IVY_LSP_BULK_COMPILE", "0")
        reset_config()
        f1 = tmp_path / "test1.ivy"
        f1.write_text("#lang ivy1.8\n")

        server = self._make_server(
            test_files=[str(f1)],
            compile_results={
                str(f1): CompiledModuleIR(success=True, source_file=str(f1))
            },
        )
        server._start_bulk_compilation_via_pipeline()
        assert len(server._compiler_manager.compile_calls) == 0

    def test_missing_file_skipped(self, tmp_path):
        nonexistent = str(tmp_path / "does_not_exist.ivy")
        server = self._make_server(
            test_files=[nonexistent],
            compile_results={},
        )
        server._start_bulk_compilation_via_pipeline()
        # compile_async not called for unreadable file
        assert len(server._compiler_manager.compile_calls) == 0

    def test_progress_notification_sent(self, tmp_path):
        """ivy/compilationProgress notification is sent for each compiled file."""
        f1 = tmp_path / "test1.ivy"
        f2 = tmp_path / "test2.ivy"
        f1.write_text("#lang ivy1.8\ntype t\n")
        f2.write_text("#lang ivy1.8\ntype s\n")

        ir1 = CompiledModuleIR(
            actions={"ext:send": ActionIR(name="ext:send", is_exported=True)},
            success=True,
            source_file=str(f1),
        )
        ir2 = CompiledModuleIR.empty(str(f2), errors=["parse error"])

        server = self._make_server(
            test_files=[str(f1), str(f2)],
            compile_results={str(f1): ir1, str(f2): ir2},
        )
        server._start_bulk_compilation_via_pipeline()

        # The notification_callback sends ivy/compilationProgress
        notify_calls = [
            c
            for c in server.protocol.notify.call_args_list
            if c[0][0] == "ivy/compilationProgress"
        ]
        assert len(notify_calls) >= 1  # At least the final notification

        # Check final notification payload
        last_payload = notify_calls[-1][0][1]
        assert last_payload["total"] == 2
        assert last_payload["completed"] == 2

    def test_bulk_compile_state_tracking(self, tmp_path):
        """Pipeline state tracking fields are updated during bulk compilation."""
        f1 = tmp_path / "test1.ivy"
        f1.write_text("#lang ivy1.8\ntype t\n")

        ir1 = CompiledModuleIR(success=True, source_file=str(f1))

        server = self._make_server(
            test_files=[str(f1)],
            compile_results={str(f1): ir1},
        )

        pipeline = server._analysis_pipeline
        state_before = pipeline.get_pipeline_state()
        assert state_before["bulkCompileRunning"] is False
        assert state_before["bulkCompileTotal"] == 0
        assert state_before["bulkCompileCompleted"] == 0

        server._start_bulk_compilation_via_pipeline()

        state_after = pipeline.get_pipeline_state()
        assert state_after["bulkCompileRunning"] is False
        assert state_after["bulkCompileTotal"] == 1
        assert state_after["bulkCompileCompleted"] == 1


class TestRecompileAll:
    """``ivy/recompileAll`` as the server's own loop runs it."""

    def _handler(self, monkeypatch, run_bulk_tier3):
        """Make a server with one test file, whose compile is *run_bulk_tier3*.

        Returns the server and its ``ivy/recompileAll`` handler.
        """
        graph = ScopedRequirementModel()
        graph.register_test_scope(
            TestScope(
                test_file="/ws/a_test.ivy",
                include_closure=frozenset(["/ws/a_test.ivy"]),
                exported_actions=frozenset(),
                imported_actions=frozenset(),
                tester_role="client",
                kind="entry_point",
            )
        )
        pipeline = MagicMock()
        pipeline.get_pipeline_state.return_value = {}
        pipeline.run_bulk_tier3.side_effect = run_bulk_tier3
        monkeypatch.setattr(IvyLanguageServer, "indexer", FakeIndexer(graph))
        monkeypatch.setattr(IvyLanguageServer, "analysis_pipeline", pipeline)
        server = IvyLanguageServer()
        return server, server.protocol.fm.features["ivy/recompileAll"]

    @staticmethod
    async def _to_its_end(handler):
        """Send the request, then keep the loop until the compile has ended."""
        await handler()
        await asyncio.wait(asyncio.all_tasks() - {asyncio.current_task()})

    def test_the_end_of_the_loop_stops_it(self, monkeypatch):
        """A client that closes stdin sends no ``shutdown``: the loop just ends."""
        told_to_stop = []

        def compile_until_told(_files, *, cancel_event, **_kwargs):
            told_to_stop.append(cancel_event.wait(WAIT))

        server, handler = self._handler(monkeypatch, compile_until_told)
        reply = asyncio.run(handler())  # the loop ends right after the reply

        # The loop's end waited for the compile, and the stop reached it.
        assert told_to_stop == [True]
        assert (reply["success"], reply["testFileCount"]) == (True, 1)
        assert server.shutdown_event.is_set()
        assert server.bulk_analysis_cancel.is_set()

    def test_it_sets_no_stop_event_when_it_ends_first(self, monkeypatch):
        server, handler = self._handler(monkeypatch, lambda *_args, **_kwargs: None)

        asyncio.run(self._to_its_end(handler))

        server.analysis_pipeline.run_bulk_tier3.assert_called_once()
        assert not server.shutdown_event.is_set()
        assert not server.bulk_analysis_cancel.is_set()

    def test_an_ended_one_is_not_kept(self, monkeypatch):
        _server, handler = self._handler(monkeypatch, lambda *_args, **_kwargs: None)

        async def serve():
            await handler()
            (task,) = asyncio.all_tasks() - {asyncio.current_task()}
            await task
            return weakref.ref(task)

        ended = asyncio.run(serve())
        gc.collect()

        assert ended() is None

    def test_its_failure_is_logged(self, monkeypatch, caplog):
        def fail(*_args, **_kwargs):
            raise RuntimeError("no compiler here")

        _server, handler = self._handler(monkeypatch, fail)
        asyncio.run(self._to_its_end(handler))

        self._assert_failure_logged(caplog, "no compiler here")

    def test_its_failure_after_a_stop_is_logged(self, monkeypatch, caplog):
        def fail_once_told(_files, *, cancel_event, **_kwargs):
            assert cancel_event.wait(WAIT)
            raise RuntimeError("no compiler here")

        _server, handler = self._handler(monkeypatch, fail_once_told)
        asyncio.run(handler())

        self._assert_failure_logged(caplog, "no compiler here")

    def test_a_refusal_by_the_executor_is_warned_about(self, monkeypatch, caplog):
        """The loop is ending: the reply is sent, so a warning says nothing ran."""
        server, handler = self._handler(monkeypatch, lambda *_args, **_kwargs: None)

        async def serve():
            await asyncio.get_running_loop().shutdown_default_executor()
            await self._to_its_end(handler)

        asyncio.run(serve())

        server.analysis_pipeline.run_bulk_tier3.assert_not_called()
        (record,) = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert record.levelno == logging.WARNING
        assert "ivy/recompileAll not started" in record.getMessage()

    @staticmethod
    def _assert_failure_logged(caplog, reason):
        (record,) = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert record.getMessage() == "Recompilation failed"
        assert str(record.exc_info[1]) == reason
