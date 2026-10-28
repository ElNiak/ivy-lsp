"""Tests for LSP custom command handlers (ivy/verify, ivy/compile, etc.)."""

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
from lsprotocol import types as lsp

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.infra.utils.ivy_output import parse_ivy_output
from ivy_lsp.infra.utils.validation import validate_ivy_param as _validate_ivy_param
from ivy_lsp.lsp.commands_helpers import (
    _detect_isolate_at_position,
    resolve_check_target,
    resolve_tester_target,
)
from ivy_lsp.lsp.diagnostics.compute import diagnostics_from_run
from ivy_lsp.lsp.diagnostics.publisher import DiagnosticCache
from ivy_lsp.lsp.ui.status import ServerStateTracker
from tests.helpers import save_targets
from tests.helpers.lsp_helpers import model_with_an_orphaned_tag
from tests.helpers.scripted_interpreter import ScriptedInterpreter


def _plain_resolver(staging_dir=None, file_to_layer=None, partition_staging=None):
    """An include resolver whose staging attributes are real values.

    An Ivy run stages from these four; every other attribute stays a mock,
    for the fast diagnostics the verify handler publishes.
    """
    resolver = MagicMock()
    resolver._staging_dir = staging_dir
    resolver._file_to_layer = file_to_layer or {}
    resolver._partition_staging = partition_staging or {}
    resolver._staging_lock = None
    return resolver


def _as_entry_point(server, path) -> None:
    """Give *server*'s index a graph in which *path* is a test entry point.

    ``ivy/compile`` compiles only a test entry point; a test of what a compile
    does with its file makes the file one.
    """
    graph = ScopedRequirementModel()
    graph.register_test_scope(save_targets.scope(str(path), (), "entry_point"))
    server.indexer.requirement_graph = graph


# ---------------------------------------------------------------------------
# diagnostics_from_run, over the parsed output of a check
# ---------------------------------------------------------------------------


class TestDiagnosticsFromRun:
    def test_errors(self):
        output = "file.ivy:10: error: type mismatch"
        diags = [d.to_lsp() for d in diagnostics_from_run(parse_ivy_output(output))]
        assert len(diags) == 1
        assert diags[0].severity == lsp.DiagnosticSeverity.Error
        assert diags[0].range.start.line == 9  # 0-indexed
        assert "type mismatch" in diags[0].message

    def test_warnings(self):
        output = "file.ivy:5: warning: unused variable"
        diags = [d.to_lsp() for d in diagnostics_from_run(parse_ivy_output(output))]
        assert len(diags) == 1
        assert diags[0].severity == lsp.DiagnosticSeverity.Warning
        assert diags[0].range.start.line == 4

    def test_empty(self):
        assert diagnostics_from_run(parse_ivy_output("")) == []

    def test_mixed_output(self):
        output = (
            "some info line\n"
            "file.ivy:1: error: first\n"
            "file.ivy:2: warning: second\n"
            "another info line\n"
        )
        diags = [d.to_lsp() for d in diagnostics_from_run(parse_ivy_output(output))]
        assert len(diags) == 2
        assert diags[0].severity == lsp.DiagnosticSeverity.Error
        assert diags[1].severity == lsp.DiagnosticSeverity.Warning

    def test_line_zero_clamped(self):
        output = "file.ivy:0: error: at line zero"
        diags = [d.to_lsp() for d in diagnostics_from_run(parse_ivy_output(output))]
        assert len(diags) == 1
        assert diags[0].range.start.line == 0  # max(0, 0-1) = 0


# ---------------------------------------------------------------------------
# _detect_isolate_at_position
# ---------------------------------------------------------------------------


class TestDetectIsolateAtPosition:
    def _make_server(self, symbols):
        server = MagicMock()
        doc = MagicMock()
        doc.source = "#lang ivy1.7\nisolate test_iso = {\n  type t\n}\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        server.parser = MagicMock()
        server.indexer = MagicMock()
        return server

    def test_none_position_returns_none(self):
        server = self._make_server([])
        result = _detect_isolate_at_position(server, "file:///a.ivy", None)
        assert result is None

    @patch("ivy_lsp.lsp.document_symbols.compute_document_symbols")
    def test_inside_isolate(self, mock_compute):
        ns_symbol = lsp.DocumentSymbol(
            name="test_iso",
            kind=lsp.SymbolKind.Namespace,
            range=lsp.Range(start=lsp.Position(1, 0), end=lsp.Position(3, 1)),
            selection_range=lsp.Range(start=lsp.Position(1, 0), end=lsp.Position(1, 8)),
            children=None,
        )
        mock_compute.return_value = [ns_symbol]
        server = self._make_server([ns_symbol])
        result = _detect_isolate_at_position(
            server, "file:///a.ivy", lsp.Position(line=2, character=0)
        )
        assert result == "test_iso"

    @patch("ivy_lsp.lsp.document_symbols.compute_document_symbols")
    def test_outside_isolate(self, mock_compute):
        ns_symbol = lsp.DocumentSymbol(
            name="test_iso",
            kind=lsp.SymbolKind.Namespace,
            range=lsp.Range(start=lsp.Position(1, 0), end=lsp.Position(3, 1)),
            selection_range=lsp.Range(start=lsp.Position(1, 0), end=lsp.Position(1, 8)),
            children=None,
        )
        mock_compute.return_value = [ns_symbol]
        server = self._make_server([ns_symbol])
        result = _detect_isolate_at_position(
            server, "file:///a.ivy", lsp.Position(line=0, character=0)
        )
        assert result is None


# ---------------------------------------------------------------------------
# The editor's result shape and progress
# ---------------------------------------------------------------------------


def _show_params(token=None):
    return _make_namedtuple_params(
        {
            "textDocument": {"uri": "file:///test.ivy"},
            "workDoneToken": token,
            "isolate": "iso",
        }
    )


class TestEditorResult:
    """Each command answers in the shape the VS Code extension reads."""

    @pytest.mark.asyncio
    async def test_success_takes_the_editors_shape(self):
        _server, registered, _ = _make_registered_handlers(
            ScriptedInterpreter("a", "b", duration=1.25)
        )

        result = await registered["ivy/showModel"](_show_params())

        assert result == {
            "success": True,
            "message": "OK",
            "output": ["a", "b"],
            "duration": 1.25,
            "isolate": "iso",
        }

    @pytest.mark.asyncio
    async def test_failure_message_is_the_error_summary(self):
        _server, registered, _ = _make_registered_handlers(
            ScriptedInterpreter("f.ivy:1: error: bad", ok=False)
        )

        result = await registered["ivy/showModel"](_show_params())

        assert result["success"] is False
        assert result["message"] == "f.ivy:1: bad"
        assert result["output"] == ["f.ivy:1: error: bad"]

    @pytest.mark.asyncio
    async def test_with_progress_token(self):
        server, registered, _ = _make_registered_handlers()
        server.work_done_progress.create_async = AsyncMock()

        result = await registered["ivy/showModel"](_show_params(token="tok-1"))

        assert result["success"] is True
        server.work_done_progress.create_async.assert_called_once_with("tok-1")
        begin = server.work_done_progress.begin.call_args[0][1]
        assert begin.message == "Running ivy_show..."
        server.work_done_progress.end.assert_called_once()

    @pytest.mark.asyncio
    async def test_progress_ends_when_the_run_raises(self):
        def crash(_call):
            raise RuntimeError("run crashed")

        server, registered, _ = _make_registered_handlers(
            ScriptedInterpreter(during_run=crash)
        )
        server.work_done_progress.create_async = AsyncMock()

        with pytest.raises(RuntimeError):
            await registered["ivy/showModel"](_show_params(token="tok-1"))

        server.work_done_progress.end.assert_called_once()


class TestVerifyHandler:
    def test_verify_registered(self):
        from ivy_lsp.lsp.commands import register

        server = MagicMock()
        registered = {}

        def fake_feature(method, _options=None):
            def decorator(fn):
                registered[method] = fn
                return fn

            return decorator

        server.feature = fake_feature
        register(server)

        assert "ivy/verify" in registered
        assert "ivy/compile" in registered
        assert "ivy/showModel" in registered

    def test_capabilities_not_registered(self):
        from ivy_lsp.lsp.commands import register

        server = MagicMock()
        registered = {}

        def fake_feature(method, _options=None):
            def decorator(fn):
                registered[method] = fn
                return fn

            return decorator

        server.feature = fake_feature
        register(server)

        assert "ivy/capabilities" not in registered


# ---------------------------------------------------------------------------
# Namedtuple params tests (pygls 2.0.1 sends namedtuples, not dicts)
# ---------------------------------------------------------------------------


def _make_registered_handlers(interpreter=None):
    """Register the handlers on a mock server, its runner on a scripted interpreter.

    Only the interpreter is scripted: the handlers, the server's Ivy runner and
    the workspace it reads at each run are the ones ``register`` builds.

    Returns:
        ``(server, handlers by method, interpreter)``.
    """
    from ivy_lsp.lsp.commands import register

    if interpreter is None:
        interpreter = ScriptedInterpreter("ok")
    server = MagicMock()
    # A server whose start-up and indexing are over, as a real one reports it.
    server.initializing = False
    server.state_tracker = ServerStateTracker()
    registered = {}

    def fake_feature(method, _options=None):
        def decorator(fn):
            registered[method] = fn
            return fn

        return decorator

    server.feature = fake_feature
    with patch("ivy_lsp.lsp.commands.ServerInterpreter", return_value=interpreter):
        register(server)
    return server, registered, interpreter


def _make_namedtuple_params(fields: dict):
    """Build a nested namedtuple mimicking pygls _dict_to_object() output."""
    from collections import namedtuple

    def _convert(obj):
        if isinstance(obj, dict):
            converted = {k: _convert(v) for k, v in obj.items()}
            NT = namedtuple("Object", list(converted.keys()), rename=True)
            return NT(**converted)
        return obj

    return _convert(fields)


class TestShowModelHandlerParams:
    """Verify handlers work with namedtuple params (as pygls actually sends)."""

    @pytest.mark.asyncio
    async def test_show_model_with_namedtuple_params(self):
        """Reproduce the exact bug: pygls sends namedtuple, not dict."""
        _server, registered, _ = _make_registered_handlers()
        _server.indexer.resolver = _plain_resolver()

        params = _make_namedtuple_params(
            {"textDocument": {"uri": "file:///test.ivy"}, "workDoneToken": None}
        )

        result = await registered["ivy/showModel"](params)

        assert result["success"] is True


class TestCompileHandlerParams:
    @pytest.mark.asyncio
    async def test_compile_with_namedtuple_params(self, tmp_path):
        source = tmp_path / "test.ivy"
        source.write_text("#lang ivy1.7\n")
        _server, registered, _ = _make_registered_handlers()
        _server.indexer.resolver = _plain_resolver()
        _as_entry_point(_server, source)

        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": source.as_uri()},
                "workDoneToken": None,
                "target": "test",
            }
        )

        result = await registered["ivy/compile"](params)

        assert result["output"] == ["ok"]

    @pytest.mark.asyncio
    async def test_compile_passes_the_target(self, tmp_path):
        source = tmp_path / "test.ivy"
        source.write_text("#lang ivy1.7\n")
        server, registered, interpreter = _make_registered_handlers()
        server.indexer.resolver = _plain_resolver()
        _as_entry_point(server, source)
        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": source.as_uri()},
                "workDoneToken": None,
                "target": "repl",
            }
        )

        await registered["ivy/compile"](params)

        assert interpreter.calls[0].argv[-2:] == ["target=repl", "test.ivy"]


class TestVerifyHandlerParams:
    @pytest.mark.asyncio
    async def test_verify_with_namedtuple_params(self):
        server, registered, _ = _make_registered_handlers()

        # verify handler calls compute_diagnostics which needs doc.source as a string
        doc = MagicMock()
        doc.source = "#lang ivy1.7\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        server.parser = MagicMock()
        server.indexer = MagicMock()
        server.indexer.resolver = _plain_resolver()

        params = _make_namedtuple_params(
            {"textDocument": {"uri": "file:///test.ivy"}, "workDoneToken": None}
        )

        result = await registered["ivy/verify"](params)

        assert result["success"] is True
        assert "diagnosticCount" in result

    @pytest.mark.asyncio
    async def test_verify_stores_what_it_publishes_and_asks_for_a_new_pull(self):
        server, registered, _ = _make_registered_handlers(
            ScriptedInterpreter("test.ivy:2: error: deep", ok=False)
        )
        server.diagnostic_cache = DiagnosticCache()
        doc = MagicMock()
        doc.source = "#lang ivy1.7\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        server.indexer = MagicMock()
        server.indexer.resolver = _plain_resolver()
        params = _make_namedtuple_params(
            {"textDocument": {"uri": "file:///test.ivy"}, "workDoneToken": None}
        )
        fast = lsp.Diagnostic(
            range=lsp.Range(
                start=lsp.Position(line=0, character=0),
                end=lsp.Position(line=0, character=1),
            ),
            message="fast",
        )

        with patch(
            "ivy_lsp.lsp.diagnostics.compute.compute_diagnostics",
            return_value=[fast],
        ):
            await registered["ivy/verify"](params)

        entry = server.diagnostic_cache.get("file:///test.ivy")
        assert [d.message for d in entry.diagnostics] == ["fast"]
        assert [d.message for d in entry.deep_diagnostics] == ["deep"]
        _rid, merged = server.diagnostic_cache.get_merged("file:///test.ivy")
        published = server.text_document_publish_diagnostics.call_args.args[0]
        assert published.diagnostics == merged
        server.ask_for_new_pull.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_verify_stores_and_pushes_the_semantic_diagnostics(self):
        """The base list holds what the semantic model finds, as an event's does."""
        server, registered, _ = _make_registered_handlers(ScriptedInterpreter("ok"))
        server.diagnostic_cache = DiagnosticCache()
        server.semantic_model = model_with_an_orphaned_tag("/test.ivy")
        server.parser = MagicMock()
        server.parser.parse.return_value = MagicMock(success=True, errors=[])
        doc = MagicMock()
        doc.source = "#lang ivy1.7\nrequire x > 0;  # [rfc9000:99.99]\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        server.indexer = MagicMock()
        server.indexer.resolver = _plain_resolver()
        params = _make_namedtuple_params(
            {"textDocument": {"uri": "file:///test.ivy"}, "workDoneToken": None}
        )

        await registered["ivy/verify"](params)

        stored = server.diagnostic_cache.get("file:///test.ivy").diagnostics
        published = server.text_document_publish_diagnostics.call_args.args[0]
        assert "ivy.rfc.orphanedTag" in [d.code for d in stored]
        assert "ivy.rfc.orphanedTag" in [d.code for d in published.diagnostics]

    @pytest.mark.asyncio
    async def test_verify_computes_the_document_diagnostics_off_the_event_loop(self):
        """Their requirement reads can wait out a graph writer's hold; the loop must not."""
        server, registered, _ = _make_registered_handlers(ScriptedInterpreter("ok"))
        server.diagnostic_cache = DiagnosticCache()
        doc = MagicMock()
        doc.source = "#lang ivy1.7\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        server.indexer = MagicMock()
        server.indexer.resolver = _plain_resolver()
        params = _make_namedtuple_params(
            {"textDocument": {"uri": "file:///test.ivy"}, "workDoneToken": None}
        )
        threads = []

        def record_the_thread(*_args, **_kwargs):
            threads.append(threading.current_thread())
            return []

        with patch(
            "ivy_lsp.lsp.diagnostics.compute.compute_diagnostics",
            side_effect=record_the_thread,
        ):
            await registered["ivy/verify"](params)

        assert len(threads) == 1
        assert threads[0] is not threading.current_thread()


def _layered(tmp_path, name="test.ivy"):
    """A source file in layer ``bgp`` whose staged copy is in the layer's dir.

    Returns ``(source, layer_dir, resolver)``. The flat root also holds a copy,
    which a layered workspace must never compile through.
    """
    source_dir = tmp_path / "src"
    layer_dir = tmp_path / "layer-bgp"
    flat = tmp_path / "flat"
    for d in (source_dir, layer_dir, flat):
        d.mkdir()
    source = source_dir / name
    source.write_text("#lang ivy1.7\n")
    (layer_dir / name).write_text("#lang ivy1.7\n")
    (flat / name).write_text("#lang ivy1.7\n")
    resolver = _plain_resolver(
        staging_dir=str(flat),
        file_to_layer={os.path.realpath(source): "bgp"},
        partition_staging={"bgp": str(layer_dir)},
    )
    return source, layer_dir, resolver


class TestHandlersStageInTheFilesLayer:
    """Each editor command runs Ivy in the file's layer directory.

    It runs under this interpreter and answers in the shape the VS Code
    extension reads.
    """

    @pytest.mark.asyncio
    async def test_verify(self, tmp_path):
        source, layer_dir, resolver = _layered(tmp_path)
        server, registered, interpreter = _make_registered_handlers(
            ScriptedInterpreter("ok", duration=0.5)
        )
        server.indexer.resolver = resolver
        doc = MagicMock()
        doc.source = "#lang ivy1.7\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        params = _make_namedtuple_params(
            {"textDocument": {"uri": source.as_uri()}, "workDoneToken": None}
        )

        result = await registered["ivy/verify"](params)

        (call,) = interpreter.calls
        assert call.argv[0] == interpreter.executable
        assert call.argv[-1] == "test.ivy"
        assert call.cwd == str(layer_dir)
        assert result["success"] is True
        assert result["message"] == "OK"
        assert result["output"] == ["ok"]
        assert result["duration"] == 0.5
        assert result["diagnosticCount"] == 0

    @pytest.mark.asyncio
    async def test_compile(self, tmp_path):
        source, layer_dir, resolver = _layered(tmp_path)
        server, registered, interpreter = _make_registered_handlers()
        server.indexer.resolver = resolver
        server.indexer._workspace_root = str(tmp_path)
        _as_entry_point(server, source)
        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": source.as_uri()},
                "workDoneToken": None,
                "target": "test",
            }
        )

        result = await registered["ivy/compile"](params)

        (call,) = interpreter.calls
        assert call.argv[0] == interpreter.executable
        assert call.argv[-2:] == ["target=test", "test.ivy"]
        assert call.cwd == str(layer_dir)
        # No include or library path beyond the server's own environment:
        # ivyc names its z3, OpenSSL and Z3DIR directories itself.
        env = call.env or {}
        assert env.get("CPLUS_INCLUDE_PATH") == os.environ.get("CPLUS_INCLUDE_PATH")
        assert env.get("LIBRARY_PATH") == os.environ.get("LIBRARY_PATH")
        assert result["output"] == ["ok"]

    @pytest.mark.asyncio
    async def test_show_model(self, tmp_path):
        source, layer_dir, resolver = _layered(tmp_path)
        server, registered, interpreter = _make_registered_handlers()
        server.indexer.resolver = resolver
        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": source.as_uri()},
                "workDoneToken": None,
                "isolate": "iso",
            }
        )

        result = await registered["ivy/showModel"](params)

        (call,) = interpreter.calls
        assert call.argv[0] == interpreter.executable
        assert call.argv[-2:] == ["isolate=iso", "test.ivy"]
        assert call.cwd == str(layer_dir)
        assert result["success"] is True
        assert result["isolate"] == "iso"

    @pytest.mark.asyncio
    async def test_an_unlayered_workspace_runs_in_the_flat_root(self, tmp_path):
        flat = tmp_path / "flat"
        flat.mkdir()
        (flat / "test.ivy").write_text("#lang ivy1.7\n")
        source = tmp_path / "test.ivy"
        source.write_text("#lang ivy1.7\n")
        server, registered, interpreter = _make_registered_handlers()
        server.indexer.resolver = _plain_resolver(staging_dir=str(flat))
        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": source.as_uri()},
                "workDoneToken": None,
                "isolate": "iso",
            }
        )

        await registered["ivy/showModel"](params)

        assert interpreter.calls[0].cwd == str(flat)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("indexer", ["absent", "none"])
    async def test_a_server_without_an_indexer_runs_in_the_files_directory(
        self, tmp_path, indexer
    ):
        source = tmp_path / "test.ivy"
        source.write_text("#lang ivy1.7\n")
        server, _registered, interpreter = _make_registered_handlers()
        if indexer == "absent":
            del server.indexer
        else:
            server.indexer = None

        await server.ivy.check(str(source))

        assert interpreter.calls[0].cwd == str(tmp_path)

    @pytest.mark.asyncio
    async def test_a_compile_checks_its_staging_root_against_the_indexers_root(
        self, tmp_path, monkeypatch
    ):
        from ivy_lsp.core import ivy_run

        root = tmp_path / "proto"
        test = root / "proto_tests" / "proto_test.ivy"
        test.parent.mkdir(parents=True)
        test.write_text("#lang ivy1.7\n")
        (root / ".ivyworkspace").write_text('{"version": 3, "scope_detection": "auto"}')
        include = tmp_path / "include"
        include.mkdir()
        # A test compile copies its layer into Ivy's standard-library folder;
        # the stand-in keeps this test from writing into the real one.
        monkeypatch.setattr(ivy_run, "ivy_stdlib_dir", lambda: str(include))
        server, registered, _ = _make_registered_handlers(
            ScriptedInterpreter("compile failed", ok=False)
        )
        server.indexer.resolver = _plain_resolver()
        server.indexer._workspace_root = str(tmp_path / "elsewhere")
        _as_entry_point(server, test)
        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": test.as_uri()},
                "workDoneToken": None,
                "target": "test",
            }
        )

        result = await registered["ivy/compile"](params)

        assert "is outside the workspace root" in result["message"]


class TestHandlersRefuseWithoutIvy:
    """With Ivy not importable by this interpreter, no command starts Ivy."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "method, module",
        [
            ("ivy/verify", "ivy_check"),
            ("ivy/compile", "ivy_to_cpp"),
            ("ivy/showModel", "ivy_show"),
        ],
    )
    async def test_refusal(self, method, module):
        server, registered, interpreter = _make_registered_handlers(
            ScriptedInterpreter(missing={module})
        )
        server.indexer.resolver = _plain_resolver()
        _as_entry_point(server, "/tests/test_quic.ivy")
        server.work_done_progress.create_async = AsyncMock()
        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///tests/test_quic.ivy"},
                "workDoneToken": "tok-1",
                "isolate": "iso",
                "target": "test",
            }
        )

        result = await registered[method](params)

        assert interpreter.calls == []
        # The refusal comes before any progress is reported.
        server.work_done_progress.begin.assert_not_called()
        assert result == {
            "success": False,
            "message": (
                f"Ivy cannot run here: ivy.{module} is not importable by this "
                "server's interpreter (/scripted/bin/python), and every Ivy run "
                "starts in that interpreter, so Ivy must be installed into it."
            ),
            "output": [],
            "duration": 0.0,
        }


# ---------------------------------------------------------------------------
# _validate_ivy_param
# ---------------------------------------------------------------------------


class TestValidateIvyParam:
    def test_rejects_flags(self):
        with pytest.raises(ValueError):
            _validate_ivy_param("--malicious-flag")

    def test_rejects_shell_metacharacters(self):
        with pytest.raises(ValueError):
            _validate_ivy_param("foo;rm -rf /")

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            _validate_ivy_param("")

    def test_accepts_simple_name(self):
        assert _validate_ivy_param("quic_server") == "quic_server"

    def test_accepts_dotted_name(self):
        assert _validate_ivy_param("tcp.endpoint_1") == "tcp.endpoint_1"

    def test_accepts_underscore_prefix(self):
        assert _validate_ivy_param("_internal") == "_internal"

    def test_accepts_alphanumeric(self):
        assert _validate_ivy_param("frame_ack_v2") == "frame_ack_v2"


# ---------------------------------------------------------------------------
# The save path's two targets: the graph, then the index's no-row fallback
# ---------------------------------------------------------------------------


class TestSaveTargetLookups:
    @pytest.mark.parametrize("case", save_targets.CASES, ids=save_targets.CASE_IDS)
    def test_tester_target(self, case):
        server = SimpleNamespace(indexer=save_targets.save_index())
        assert resolve_tester_target(server, case.filepath, case.text) == case.tester

    @pytest.mark.parametrize("case", save_targets.CASES, ids=save_targets.CASE_IDS)
    def test_check_target(self, case):
        server = SimpleNamespace(indexer=save_targets.save_index())
        assert resolve_check_target(server, case.filepath, case.text) == case.check

    def test_without_an_index_no_file_is_compiled_as_a_tester(self):
        server = SimpleNamespace(indexer=None)
        assert (
            resolve_tester_target(
                server, save_targets.NEW_PLACED, save_targets.EXPORT_TEXT
            )
            is None
        )

    def test_without_an_index_the_check_reads_the_saved_text(self):
        server = SimpleNamespace(indexer=None)
        new_check, new_module = save_targets.NEW_UNPLACED, save_targets.NEW_MODULE
        assert (
            resolve_check_target(server, new_check, save_targets.EXPORT_TEXT)
            == new_check
        )
        assert resolve_check_target(server, new_module, save_targets.PLAIN_TEXT) is None


# ---------------------------------------------------------------------------
# Handler redirection integration tests
# ---------------------------------------------------------------------------


class TestShowModelRedirection:
    """Verify ivy/showModel redirects module files to their enclosing test."""

    @pytest.mark.asyncio
    async def test_show_model_redirects_module_to_test(self):
        server, registered, interpreter = _make_registered_handlers()

        # Set up scoped model with a test that includes the module
        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/tests/test_quic.ivy",
            include_closure=frozenset(
                {
                    "/tests/test_quic.ivy",
                    "/modules/quic_packet.ivy",
                }
            ),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()
        server.indexer.include_graph.get_transitive_includes.return_value = []
        server.indexer._cache = {}

        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///modules/quic_packet.ivy"},
                "workDoneToken": None,
            }
        )

        result = await registered["ivy/showModel"](params)

        assert result["success"] is True
        # The command should have been called with the test file, not the module
        (call,) = interpreter.calls
        assert "test_quic.ivy" in call.argv
        assert "quic_packet.ivy" not in call.argv
        assert call.cwd == "/tests"

    @pytest.mark.asyncio
    async def test_show_model_no_redirect_for_test_file(self):
        server, registered, interpreter = _make_registered_handlers()

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/tests/test_quic.ivy",
            include_closure=frozenset({"/tests/test_quic.ivy"}),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()

        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///tests/test_quic.ivy"},
                "workDoneToken": None,
            }
        )

        result = await registered["ivy/showModel"](params)

        assert result["success"] is True
        (call,) = interpreter.calls
        assert "test_quic.ivy" in call.argv
        assert call.cwd == "/tests"

    @pytest.mark.asyncio
    async def test_show_model_adds_coi_false_when_redirected_no_isolate(self):
        """When redirected and no isolate resolved, coi=false must appear."""
        server, registered, interpreter = _make_registered_handlers()

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/tests/test_quic.ivy",
            include_closure=frozenset(
                {
                    "/tests/test_quic.ivy",
                    "/modules/quic_packet.ivy",
                }
            ),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()
        server.indexer.include_graph.get_transitive_includes.return_value = []
        server.indexer._cache = {}

        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///modules/quic_packet.ivy"},
                "workDoneToken": None,
            }
        )

        await registered["ivy/showModel"](params)

        assert "coi=false" in interpreter.calls[0].argv

    @pytest.mark.asyncio
    async def test_show_model_no_coi_false_when_isolate_matched(self):
        """When redirected but an isolate was resolved, coi=false must NOT appear."""
        server, registered, interpreter = _make_registered_handlers()

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/tests/test_quic.ivy",
            include_closure=frozenset(
                {
                    "/tests/test_quic.ivy",
                    "/modules/quic_packet.ivy",
                }
            ),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()
        server.indexer.include_graph.get_transitive_includes.return_value = []
        server.indexer._cache = {}

        # Return a single isolate "quic_packet" from document symbols.
        # The pre-redirect block finds exactly 1 isolate and auto-selects it.
        ns_symbol = lsp.DocumentSymbol(
            name="quic_packet",
            kind=lsp.SymbolKind.Namespace,
            range=lsp.Range(start=lsp.Position(1, 0), end=lsp.Position(10, 0)),
            selection_range=lsp.Range(
                start=lsp.Position(1, 0), end=lsp.Position(1, 12)
            ),
            children=None,
        )

        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///modules/quic_packet.ivy"},
                "workDoneToken": None,
            }
        )

        with patch(
            "ivy_lsp.lsp.document_symbols.compute_document_symbols",
            return_value=[ns_symbol],
        ):
            await registered["ivy/showModel"](params)

        argv = interpreter.calls[0].argv
        assert "isolate=quic_packet" in argv
        assert "coi=false" not in argv

    @pytest.mark.asyncio
    async def test_show_model_no_coi_false_when_not_redirected(self):
        """When file is a test (no redirection), coi=false must NOT appear."""
        server, registered, interpreter = _make_registered_handlers()

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/tests/test_quic.ivy",
            include_closure=frozenset({"/tests/test_quic.ivy"}),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()

        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///tests/test_quic.ivy"},
                "workDoneToken": None,
            }
        )

        await registered["ivy/showModel"](params)

        assert "coi=false" not in interpreter.calls[0].argv


class TestVerifyRedirection:
    @pytest.mark.asyncio
    async def test_verify_redirects_module_to_test(self):
        server, registered, interpreter = _make_registered_handlers()

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/tests/test_quic.ivy",
            include_closure=frozenset(
                {
                    "/tests/test_quic.ivy",
                    "/modules/quic_packet.ivy",
                }
            ),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()
        server.indexer.include_graph.get_transitive_includes.return_value = []
        server.indexer._cache = {}

        doc = MagicMock()
        doc.source = "#lang ivy1.7\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        server.parser = MagicMock()

        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///modules/quic_packet.ivy"},
                "workDoneToken": None,
            }
        )

        result = await registered["ivy/verify"](params)

        assert result["success"] is True
        (call,) = interpreter.calls
        assert "test_quic.ivy" in call.argv
        assert call.cwd == "/tests"

    @pytest.mark.asyncio
    async def test_verify_adds_coi_false_when_redirected_no_isolate(self):
        """When redirected and no isolate resolved, coi=false must appear."""
        server, registered, interpreter = _make_registered_handlers()

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/tests/test_quic.ivy",
            include_closure=frozenset(
                {
                    "/tests/test_quic.ivy",
                    "/modules/quic_packet.ivy",
                }
            ),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()
        server.indexer.include_graph.get_transitive_includes.return_value = []
        server.indexer._cache = {}

        doc = MagicMock()
        doc.source = "#lang ivy1.7\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        server.parser = MagicMock()

        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///modules/quic_packet.ivy"},
                "workDoneToken": None,
            }
        )

        await registered["ivy/verify"](params)

        assert "coi=false" in interpreter.calls[0].argv

    @pytest.mark.asyncio
    async def test_verify_no_coi_false_when_not_redirected(self):
        """When file is a test (no redirection), coi=false must NOT appear."""
        server, registered, interpreter = _make_registered_handlers()

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/tests/test_quic.ivy",
            include_closure=frozenset({"/tests/test_quic.ivy"}),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()

        doc = MagicMock()
        doc.source = "#lang ivy1.7\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        server.parser = MagicMock()

        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///tests/test_quic.ivy"},
                "workDoneToken": None,
            }
        )

        await registered["ivy/verify"](params)

        assert "coi=false" not in interpreter.calls[0].argv

    @pytest.mark.asyncio
    async def test_a_redirected_verify_computes_the_base_list_for_the_document(self):
        """The check runs on the test; the fast list is the module's own."""
        server, registered, interpreter = _make_registered_handlers()
        graph = ScopedRequirementModel()
        graph.register_test_scope(
            TestScope(
                test_file="/tests/test_quic.ivy",
                include_closure=frozenset(
                    {"/tests/test_quic.ivy", "/modules/quic_packet.ivy"}
                ),
                exported_actions=frozenset(),
                imported_actions=frozenset(),
                tester_role="client",
                kind="entry_point",
            )
        )
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()
        server.indexer.include_graph.get_transitive_includes.return_value = []
        doc = MagicMock()
        doc.source = "#lang ivy1.7\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///modules/quic_packet.ivy"},
                "workDoneToken": None,
            }
        )

        with patch(
            "ivy_lsp.lsp.diagnostics.compute.compute_diagnostics", return_value=[]
        ) as compute:
            await registered["ivy/verify"](params)

        assert "test_quic.ivy" in interpreter.calls[0].argv
        assert compute.call_args.args[2] == "/modules/quic_packet.ivy"


class TestCompileRedirection:
    @pytest.mark.asyncio
    async def test_compile_redirects_module_to_test(self, tmp_path):
        server, registered, interpreter = _make_registered_handlers()
        test_file = tmp_path / "tests" / "test_quic.ivy"
        test_file.parent.mkdir()
        test_file.write_text("#lang ivy1.7\n")
        module = tmp_path / "modules" / "quic_packet.ivy"

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file=str(test_file),
            include_closure=frozenset({str(test_file), str(module)}),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        graph.register_test_scope(scope)
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()

        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": module.as_uri()},
                "workDoneToken": None,
                "target": "test",
            }
        )

        result = await registered["ivy/compile"](params)

        assert result["output"] == ["ok"]
        (call,) = interpreter.calls
        assert call.argv[-1] == "test_quic.ivy"
        assert call.cwd == str(test_file.parent)


def _no_entry_point_answer(filepath) -> dict:
    """The failed result ``ivy/compile`` answers for a file it does not compile."""
    return {
        "success": False,
        "message": (
            f"No test entry point encloses {filepath}: ivy/compile compiles only "
            "a test entry point, the file itself or one that includes it."
        ),
        "output": [],
        "duration": 0.0,
    }


class TestCompileFollowsTheTesterTarget:
    """``ivy/compile`` compiles a test entry point: the file, or one enclosing it.

    Any other file, a verification harness among them, is answered in the
    editor's failed-result shape, and nothing is compiled.
    """

    @staticmethod
    def _layout(tmp_path):
        """An entry point over a module, a harness over another, and a lone file."""
        layout = SimpleNamespace(
            entry=tmp_path / "quic_tests" / "e_test.ivy",
            module=tmp_path / "stack" / "frame.ivy",
            harness=tmp_path / "stack" / "check.ivy",
            harness_module=tmp_path / "stack" / "check_lib.ivy",
            lone=tmp_path / "stack" / "lone.ivy",
            new_test=tmp_path / "quic_tests" / "new_test.ivy",
        )
        for path in vars(layout).values():
            path.parent.mkdir(exist_ok=True)
            path.write_text("#lang ivy1.7\n")
        graph = ScopedRequirementModel()
        graph.register_test_scope(
            save_targets.scope(str(layout.entry), {str(layout.module)}, "entry_point")
        )
        graph.register_test_scope(
            save_targets.scope(
                str(layout.harness), {str(layout.harness_module)}, "harness"
            )
        )
        layout.graph = graph
        return layout

    @staticmethod
    def _server(graph, text="#lang ivy1.7\n", held=True, placed=False):
        """A server whose index holds *graph*; its document has *text*.

        *held* says whether the index holds an export/import row for the
        file, *placed* whether its path is placed as a test.
        """
        server, registered, interpreter = _make_registered_handlers()
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()
        server.indexer.holds_export_row.return_value = held
        server.indexer.is_file_placed_as_test.return_value = placed
        doc = MagicMock()
        doc.source = text
        server.workspace.get_text_document.return_value = doc
        return server, registered, interpreter

    @staticmethod
    async def _compile(registered, path):
        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": path.as_uri()},
                "workDoneToken": None,
                "target": "test",
            }
        )
        return await registered["ivy/compile"](params)

    @staticmethod
    def _redirect_records(caplog):
        return [r for r in caplog.records if "Redirecting ivyc" in r.getMessage()]

    @pytest.mark.asyncio
    async def test_an_entry_point_compiles_as_itself(self, tmp_path, caplog):
        layout = self._layout(tmp_path)
        _server, registered, interpreter = self._server(layout.graph)

        with caplog.at_level("INFO", logger="ivy_lsp.lsp.commands"):
            result = await self._compile(registered, layout.entry)

        assert result["output"] == ["ok"]
        (call,) = interpreter.calls
        assert call.argv[-1] == "e_test.ivy"
        assert call.cwd == str(layout.entry.parent)
        assert self._redirect_records(caplog) == []

    @pytest.mark.asyncio
    async def test_a_module_under_an_entry_point_compiles_that_entry_point(
        self, tmp_path, caplog
    ):
        layout = self._layout(tmp_path)
        _server, registered, interpreter = self._server(layout.graph)

        with caplog.at_level("INFO", logger="ivy_lsp.lsp.commands"):
            result = await self._compile(registered, layout.module)

        assert result["output"] == ["ok"]
        (call,) = interpreter.calls
        assert call.argv[-1] == "e_test.ivy"
        assert call.cwd == str(layout.entry.parent)
        assert len(self._redirect_records(caplog)) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "name", ["harness", "harness_module", "lone"], ids=lambda name: name
    )
    async def test_a_file_no_entry_point_encloses_is_not_compiled(self, tmp_path, name):
        layout = self._layout(tmp_path)
        _server, registered, interpreter = self._server(
            layout.graph, text="#lang ivy1.7\nexport action send\n"
        )
        path = getattr(layout, name)

        result = await self._compile(registered, path)

        assert interpreter.calls == []
        assert result == _no_entry_point_answer(str(path))

    @pytest.mark.asyncio
    async def test_a_graph_without_test_scopes_compiles_nothing(self, tmp_path):
        # The index is built: a graph that carries no test scopes names no test.
        layout = self._layout(tmp_path)
        _server, registered, interpreter = self._server(MagicMock())

        result = await self._compile(registered, layout.entry)

        assert interpreter.calls == []
        assert result == _no_entry_point_answer(str(layout.entry))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "text, compiled",
        [("#lang ivy1.7\nexport action send\n", True), ("#lang ivy1.7\n", False)],
        ids=["export text", "no export text"],
    )
    async def test_a_placed_file_the_index_holds_no_row_for_is_judged_by_its_text(
        self, tmp_path, text, compiled
    ):
        layout = self._layout(tmp_path)
        server, registered, interpreter = self._server(
            layout.graph, text=text, held=False, placed=True
        )

        result = await self._compile(registered, layout.new_test)

        server.workspace.get_text_document.assert_called_with(layout.new_test.as_uri())
        if compiled:
            (call,) = interpreter.calls
            assert call.argv[-1] == "new_test.ivy"
        else:
            assert interpreter.calls == []
            assert result == _no_entry_point_answer(str(layout.new_test))

    @pytest.mark.asyncio
    async def test_an_unreadable_document_still_follows_the_graph(
        self, tmp_path, caplog
    ):
        layout = self._layout(tmp_path)
        server, registered, interpreter = self._server(layout.graph)
        doc = MagicMock()
        type(doc).source = PropertyMock(side_effect=OSError("gone"))
        server.workspace.get_text_document.return_value = doc

        with caplog.at_level("WARNING", logger="ivy_lsp.lsp.commands"):
            await self._compile(registered, layout.module)

        (call,) = interpreter.calls
        assert call.argv[-1] == "e_test.ivy"
        assert any(
            str(layout.module) in r.getMessage() and r.exc_info for r in caplog.records
        )


def _index_not_ready_answer(filepath, state="is still being built") -> dict:
    """The failed result ``ivy/compile`` answers while the index cannot name a test."""
    return {
        "success": False,
        "message": (
            f"The workspace index {state}, so ivy/compile cannot yet tell whether "
            f"a test entry point encloses {filepath}. Try again when indexing "
            "finishes."
        ),
        "output": [],
        "duration": 0.0,
    }


class TestCompileWaitsForTheIndex:
    """While the index is being built, ``ivy/compile`` does not deny a test.

    A full index pass empties the graph and computes test scopes only at its
    end, so a real entry point has a row but no scope until then. A file the
    graph cannot place yet is answered that the index is still being built,
    never that no test entry point encloses it, and its own text is not read
    as a stand-in. What the graph already answers still compiles.
    """

    @staticmethod
    def _entry(tmp_path):
        entry = tmp_path / "quic_tests" / "e_test.ivy"
        entry.parent.mkdir()
        entry.write_text("#lang ivy1.7\nexport action send\n")
        return entry

    @staticmethod
    def _server(graph, held=True, placed=True):
        """A server mid-way through an index pass, its graph *graph*."""
        server, registered, interpreter = TestCompileFollowsTheTesterTarget._server(
            graph, text="#lang ivy1.7\nexport action send\n", held=held, placed=placed
        )
        server.state_tracker.set_indexing()
        return server, registered, interpreter

    @staticmethod
    async def _compile(registered, path):
        return await TestCompileFollowsTheTesterTarget._compile(registered, path)

    @pytest.mark.asyncio
    async def test_an_entry_point_with_a_row_but_no_scope_yet_is_not_denied(
        self, tmp_path
    ):
        entry = self._entry(tmp_path)
        _server, registered, interpreter = self._server(ScopedRequirementModel())

        result = await self._compile(registered, entry)

        assert interpreter.calls == []
        assert result == _index_not_ready_answer(str(entry))

    @pytest.mark.asyncio
    async def test_a_file_the_scan_has_not_reached_is_not_judged_by_its_text(
        self, tmp_path
    ):
        entry = self._entry(tmp_path)
        _server, registered, interpreter = self._server(
            ScopedRequirementModel(), held=False, placed=True
        )

        result = await self._compile(registered, entry)

        assert interpreter.calls == []
        assert result == _index_not_ready_answer(str(entry))

    @pytest.mark.asyncio
    async def test_a_server_still_initializing_is_still_building_its_index(
        self, tmp_path
    ):
        entry = self._entry(tmp_path)
        server, registered, interpreter = self._server(ScopedRequirementModel())
        server.state_tracker.set_indexed(0.0)
        server.initializing = True

        result = await self._compile(registered, entry)

        assert interpreter.calls == []
        assert result == _index_not_ready_answer(str(entry))

    @pytest.mark.asyncio
    async def test_after_a_failed_index_build_the_index_is_not_available(
        self, tmp_path
    ):
        entry = self._entry(tmp_path)
        server, registered, interpreter = self._server(ScopedRequirementModel())
        server.state_tracker.set_index_error("the scan failed")

        result = await self._compile(registered, entry)

        assert interpreter.calls == []
        assert result == _index_not_ready_answer(str(entry), "is not available")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "initializing, state",
        [(False, "is not available"), (True, "is still being built")],
        ids=["after start-up", "during start-up"],
    )
    async def test_a_server_without_an_indexer_says_so(
        self, tmp_path, initializing, state
    ):
        entry = self._entry(tmp_path)
        server, registered, interpreter = _make_registered_handlers()
        server.indexer = None
        server.initializing = initializing
        doc = MagicMock()
        doc.source = "#lang ivy1.7\nexport action send\n"
        server.workspace.get_text_document.return_value = doc

        result = await self._compile(registered, entry)

        assert interpreter.calls == []
        assert result == _index_not_ready_answer(str(entry), state)

    @pytest.mark.asyncio
    async def test_what_the_graph_already_answers_compiles(self, tmp_path):
        entry = self._entry(tmp_path)
        graph = ScopedRequirementModel()
        graph.register_test_scope(save_targets.scope(str(entry), (), "entry_point"))
        _server, registered, interpreter = self._server(graph)

        result = await self._compile(registered, entry)

        assert result["output"] == ["ok"]
        (call,) = interpreter.calls
        assert call.argv[-1] == "e_test.ivy"

    @pytest.mark.asyncio
    async def test_once_scopes_are_computed_the_entry_point_compiles(self, tmp_path):
        entry = self._entry(tmp_path)
        graph = ScopedRequirementModel()
        server, registered, interpreter = self._server(graph)
        assert (await self._compile(registered, entry)) == _index_not_ready_answer(
            str(entry)
        )

        graph.register_test_scope(save_targets.scope(str(entry), (), "entry_point"))
        server.state_tracker.set_indexed(0.0)
        result = await self._compile(registered, entry)

        assert result["output"] == ["ok"]
        (call,) = interpreter.calls
        assert call.argv[-1] == "e_test.ivy"

    @pytest.mark.asyncio
    async def test_a_readiness_refusal_comes_first(self, tmp_path):
        entry = self._entry(tmp_path)
        server, registered, interpreter = _make_registered_handlers(
            ScriptedInterpreter(missing={"ivy_to_cpp"})
        )
        server.indexer = None
        server.initializing = True

        result = await self._compile(registered, entry)

        assert interpreter.calls == []
        assert result["message"].startswith("Ivy cannot run here: ivy.ivy_to_cpp")
        assert list(result) == ["success", "message", "output", "duration"]

    @pytest.mark.asyncio
    async def test_each_answer_is_tracked_once(self, tmp_path):
        entry = self._entry(tmp_path)
        server, registered, _interpreter = self._server(ScopedRequirementModel())

        await self._compile(registered, entry)

        tracker = server.state_tracker.operation_tracker
        assert tracker.get_active() == []
        (record,) = tracker.get_history()
        assert record.type == "compile"
        assert record.success is False


class TestVerifyAndShowModelFollowTheCheckTarget:
    """``ivy/verify`` and ``ivy/showModel`` run on the file's check target.

    That is the file itself when it has a test scope, else the enclosing test
    entry point, else the enclosing verification harness. A file no scope
    encloses runs as itself, as does every file when the graph has no scopes.
    """

    @staticmethod
    def _server(graph):
        server, registered, interpreter = _make_registered_handlers()
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()
        server.indexer.include_graph.get_transitive_includes.return_value = []
        doc = MagicMock()
        doc.source = "#lang ivy1.7\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        server.parser = MagicMock()
        return server, registered, interpreter

    @staticmethod
    async def _run(registered, method, filepath):
        params = _make_namedtuple_params(
            {"textDocument": {"uri": Path(filepath).as_uri()}, "workDoneToken": None}
        )
        return await registered[method](params)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["ivy/verify", "ivy/showModel"])
    @pytest.mark.parametrize(
        "filepath, runs_on",
        [
            # A harness that sorts first also includes this module.
            (save_targets.MODULE, save_targets.ENTRY),
            (save_targets.HARNESS_MODULE, save_targets.HARNESS),
            (save_targets.HARNESS, save_targets.HARNESS),
            (save_targets.ENTRY, save_targets.ENTRY),
            (save_targets.NEW_MODULE, save_targets.NEW_MODULE),
        ],
        ids=[
            "module under an entry point and a harness",
            "module under a harness only",
            "harness",
            "entry point",
            "file in no scope",
        ],
    )
    async def test_runs_on_the_check_target(self, method, filepath, runs_on):
        _server, registered, interpreter = self._server(save_targets.target_graph())

        result = await self._run(registered, method, filepath)

        assert result["success"] is True
        (call,) = interpreter.calls
        assert call.argv[-1] == os.path.basename(runs_on)
        assert call.cwd == os.path.dirname(runs_on)
        # Only a redirected run without an isolate turns cone-of-influence off.
        assert ("coi=false" in call.argv) == (runs_on != filepath)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["ivy/verify", "ivy/showModel"])
    async def test_a_graph_without_test_scopes_runs_the_file_itself(self, method):
        _server, registered, interpreter = self._server(MagicMock())

        await self._run(registered, method, save_targets.MODULE)

        (call,) = interpreter.calls
        assert call.argv[-1] == os.path.basename(save_targets.MODULE)
        assert "coi=false" not in call.argv


class TestVerifyPublishesOnlyTheDocumentsDiagnostics:
    """A run of a test reports on every file it includes; a document shows its own.

    A diagnostic whose file is another one is not published on the document; one
    that names no file is.
    """

    @staticmethod
    def _verify_server(interpreter):
        server, registered, _ = _make_registered_handlers(interpreter)
        server.indexer.resolver = _plain_resolver()
        doc = MagicMock()
        doc.source = "#lang ivy1.7\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        return server, registered

    @staticmethod
    def _published(server):
        return server.text_document_publish_diagnostics.call_args[0][0].diagnostics

    @pytest.mark.asyncio
    async def test_another_files_diagnostic_is_not_published(self):
        server, registered = self._verify_server(
            ScriptedInterpreter(
                "other.ivy:3: error: elsewhere",
                "test.ivy:5: error: here",
                "ValueError: no file named",
                ok=False,
            )
        )
        params = _make_namedtuple_params(
            {"textDocument": {"uri": "file:///work/test.ivy"}, "workDoneToken": None}
        )

        with patch(
            "ivy_lsp.lsp.diagnostics.compute.compute_diagnostics", return_value=[]
        ):
            result = await registered["ivy/verify"](params)

        published = self._published(server)
        assert [d.message for d in published] == ["here", "ValueError: no file named"]
        assert [d.range.start.line for d in published] == [4, 0]
        assert result["diagnosticCount"] == 2

    @pytest.mark.asyncio
    async def test_a_redirected_module_shows_only_its_own(self):
        server, registered = self._verify_server(
            ScriptedInterpreter(
                "test_quic.ivy:9: error: in the test",
                "/abs/modules/quic_packet.ivy:2: error: in the module",
                ok=False,
            )
        )
        graph = ScopedRequirementModel()
        graph.register_test_scope(
            TestScope(
                test_file="/tests/test_quic.ivy",
                include_closure=frozenset(
                    {"/tests/test_quic.ivy", "/modules/quic_packet.ivy"}
                ),
                exported_actions=frozenset(),
                imported_actions=frozenset(),
                tester_role="client",
                kind="entry_point",
            )
        )
        server.indexer.requirement_graph = graph
        server.indexer.include_graph.get_transitive_includes.return_value = []
        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///modules/quic_packet.ivy"},
                "workDoneToken": None,
            }
        )

        with patch(
            "ivy_lsp.lsp.diagnostics.compute.compute_diagnostics", return_value=[]
        ):
            result = await registered["ivy/verify"](params)

        assert [d.message for d in self._published(server)] == ["in the module"]
        assert result["diagnosticCount"] == 1
