"""Tests for LSP custom command handlers (ivy/verify, ivy/compile, etc.)."""

import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from lsprotocol import types as lsp

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.infra.utils.async_subprocess import SubprocessResult
from ivy_lsp.infra.utils.validation import validate_ivy_param as _validate_ivy_param
from ivy_lsp.lsp.commands_helpers import (
    _detect_isolate_at_position,
    _find_enclosing_test,
    _run_runner,
    _runner_staging,
)
from ivy_lsp.lsp.diagnostics.compute import parse_ivy_check_output


@pytest.fixture(autouse=True)
def _ivy_importable():
    """Ivy is importable unless a test says otherwise."""
    with patch(
        "ivy_lsp.lsp.commands_helpers.ivy_entry_importable", return_value=True
    ) as importable:
        yield importable


def _plain_resolver(staging_dir=None, file_to_layer=None, partition_staging=None):
    """An include resolver whose staging attributes are real values.

    The runners stage from these four; every other attribute stays a mock,
    for the fast diagnostics the verify handler publishes.
    """
    resolver = MagicMock()
    resolver._staging_dir = staging_dir
    resolver._file_to_layer = file_to_layer or {}
    resolver._partition_staging = partition_staging or {}
    resolver._staging_lock = None
    return resolver


def _runner_result(success=True, error_summary="", raw_output="ok"):
    """A runner's result, as ``core.verification``'s runners return it."""
    return {
        "success": success,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": error_summary,
        "raw_output": raw_output,
        "duration_seconds": 1.25,
    }


# ---------------------------------------------------------------------------
# parse_ivy_check_output
# ---------------------------------------------------------------------------


class TestParseIvyCheckOutput:
    def test_errors(self):
        output = "file.ivy:10: error: type mismatch"
        diags = [d.to_lsp() for d in parse_ivy_check_output(output)]
        assert len(diags) == 1
        assert diags[0].severity == lsp.DiagnosticSeverity.Error
        assert diags[0].range.start.line == 9  # 0-indexed
        assert "type mismatch" in diags[0].message

    def test_warnings(self):
        output = "file.ivy:5: warning: unused variable"
        diags = [d.to_lsp() for d in parse_ivy_check_output(output)]
        assert len(diags) == 1
        assert diags[0].severity == lsp.DiagnosticSeverity.Warning
        assert diags[0].range.start.line == 4

    def test_empty(self):
        assert parse_ivy_check_output("") == []

    def test_mixed_output(self):
        output = (
            "some info line\n"
            "file.ivy:1: error: first\n"
            "file.ivy:2: warning: second\n"
            "another info line\n"
        )
        diags = [d.to_lsp() for d in parse_ivy_check_output(output)]
        assert len(diags) == 2
        assert diags[0].severity == lsp.DiagnosticSeverity.Error
        assert diags[1].severity == lsp.DiagnosticSeverity.Warning

    def test_line_zero_clamped(self):
        output = "file.ivy:0: error: at line zero"
        diags = [d.to_lsp() for d in parse_ivy_check_output(output)]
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
# _run_runner
# ---------------------------------------------------------------------------


async def _returns(value):
    return value


class TestRunRunner:
    @pytest.mark.asyncio
    async def test_success_takes_the_editors_shape(self):
        server = MagicMock()

        result = await _run_runner(
            server, None, "ivy_check", _returns(_runner_result(raw_output="a\nb"))
        )

        assert result == {
            "success": True,
            "message": "OK",
            "output": ["a", "b"],
            "duration": 1.25,
        }

    @pytest.mark.asyncio
    async def test_failure_message_is_the_error_summary(self):
        server = MagicMock()
        failed = _runner_result(
            success=False,
            error_summary="f.ivy:1: bad",
            raw_output="f.ivy:1: error: bad",
        )

        result = await _run_runner(server, None, "ivy_check", _returns(failed))

        assert result["success"] is False
        assert result["message"] == "f.ivy:1: bad"
        assert result["output"] == ["f.ivy:1: error: bad"]

    @pytest.mark.asyncio
    async def test_with_progress_token(self):
        server = MagicMock()
        server.work_done_progress = MagicMock()
        server.work_done_progress.create_async = AsyncMock()

        result = await _run_runner(
            server, "tok-1", "ivy_check", _returns(_runner_result())
        )

        assert result["success"] is True
        server.work_done_progress.create_async.assert_called_once_with("tok-1")
        begin = server.work_done_progress.begin.call_args[0][1]
        assert begin.message == "Running ivy_check..."
        server.work_done_progress.end.assert_called_once()

    @pytest.mark.asyncio
    async def test_progress_ends_when_the_runner_raises(self):
        server = MagicMock()
        server.work_done_progress = MagicMock()
        server.work_done_progress.create_async = AsyncMock()

        async def boom():
            raise RuntimeError("runner crashed")

        with pytest.raises(RuntimeError):
            await _run_runner(server, "tok-1", "ivy_check", boom())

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


def _make_registered_handlers():
    """Register handlers on a mock server and return (server, handlers dict)."""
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
    return server, registered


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
        _server, registered = _make_registered_handlers()
        _server.indexer.resolver = _plain_resolver()

        params = _make_namedtuple_params(
            {"textDocument": {"uri": "file:///test.ivy"}, "workDoneToken": None}
        )

        with patch("asyncio.create_subprocess_exec") as mock_exec:
            mock_proc = AsyncMock()
            mock_proc.communicate.return_value = (b"ok\n", b"")
            mock_proc.returncode = 0
            mock_exec.return_value = mock_proc

            result = await registered["ivy/showModel"](params)

        assert result["success"] is True


class TestCompileHandlerParams:
    @pytest.mark.asyncio
    async def test_compile_with_namedtuple_params(self):
        _server, registered = _make_registered_handlers()
        _server.indexer.resolver = _plain_resolver()

        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///test.ivy"},
                "workDoneToken": None,
                "target": "test",
            }
        )

        with patch(
            "ivy_lsp.lsp.commands.run_ivy_compile",
            new=AsyncMock(return_value=_runner_result()),
        ):
            result = await registered["ivy/compile"](params)

        assert result["success"] is True


class TestVerifyHandlerParams:
    @pytest.mark.asyncio
    async def test_verify_with_namedtuple_params(self):
        server, registered = _make_registered_handlers()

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

        with patch("asyncio.create_subprocess_exec") as mock_exec:
            mock_proc = AsyncMock()
            mock_proc.communicate.return_value = (b"ok\n", b"")
            mock_proc.returncode = 0
            mock_exec.return_value = mock_proc

            result = await registered["ivy/verify"](params)

        assert result["success"] is True
        assert "diagnosticCount" in result


# ---------------------------------------------------------------------------
# _runner_staging
# ---------------------------------------------------------------------------


class TestRunnerStaging:
    def test_reads_the_resolvers_staging_dir(self):
        resolver = _plain_resolver(staging_dir="/tmp/staging")
        server = MagicMock()
        server.indexer.resolver = resolver
        assert _runner_staging(server) == {
            "staging_dir": "/tmp/staging",
            "resolver": resolver,
        }

    def test_no_indexer(self):
        server = MagicMock(spec=[])
        assert _runner_staging(server) == {"staging_dir": None, "resolver": None}

    def test_indexer_is_none(self):
        server = MagicMock()
        server.indexer = None
        assert _runner_staging(server) == {"staging_dir": None, "resolver": None}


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


def _ok_subprocess():
    return AsyncMock(
        return_value=SubprocessResult(
            success=True, message="OK", output_lines=["ok"], duration=0.5
        )
    )


class TestHandlersStageInTheFilesLayer:
    """Each editor command runs Ivy in the file's layer directory.

    It runs under this interpreter and answers in the shape the VS Code
    extension reads.
    """

    @pytest.mark.asyncio
    async def test_verify(self, tmp_path):
        source, layer_dir, resolver = _layered(tmp_path)
        server, registered = _make_registered_handlers()
        server.indexer.resolver = resolver
        doc = MagicMock()
        doc.source = "#lang ivy1.7\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        params = _make_namedtuple_params(
            {"textDocument": {"uri": source.as_uri()}, "workDoneToken": None}
        )

        with patch(
            "ivy_lsp.core.verification.run_ivy_subprocess", new=_ok_subprocess()
        ) as run:
            result = await registered["ivy/verify"](params)

        cmd = run.call_args[0][0]
        assert cmd[0] == sys.executable
        assert cmd[-1] == "test.ivy"
        assert run.call_args.kwargs["cwd"] == str(layer_dir)
        assert result["success"] is True
        assert result["message"] == "OK"
        assert result["output"] == ["ok"]
        assert result["duration"] == 0.5
        assert result["diagnosticCount"] == 0

    @pytest.mark.asyncio
    async def test_compile(self, tmp_path):
        source, layer_dir, resolver = _layered(tmp_path)
        server, registered = _make_registered_handlers()
        server.indexer.resolver = resolver
        server.indexer._workspace_root = str(tmp_path)
        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": source.as_uri()},
                "workDoneToken": None,
                "target": "test",
            }
        )

        with patch(
            "ivy_lsp.core.verification.run_ivy_subprocess", new=_ok_subprocess()
        ) as run:
            result = await registered["ivy/compile"](params)

        cmd = run.call_args[0][0]
        assert cmd[0] == sys.executable
        assert cmd[-2:] == ["target=test", "test.ivy"]
        assert run.call_args.kwargs["cwd"] == str(layer_dir)
        # No include or library path beyond the server's own environment:
        # ivyc names its z3, OpenSSL and Z3DIR directories itself.
        env = run.call_args.kwargs["env"] or {}
        assert env.get("CPLUS_INCLUDE_PATH") == os.environ.get("CPLUS_INCLUDE_PATH")
        assert env.get("LIBRARY_PATH") == os.environ.get("LIBRARY_PATH")
        assert result["success"] is True
        assert result["output"] == ["ok"]

    @pytest.mark.asyncio
    async def test_show_model(self, tmp_path):
        source, layer_dir, resolver = _layered(tmp_path)
        server, registered = _make_registered_handlers()
        server.indexer.resolver = resolver
        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": source.as_uri()},
                "workDoneToken": None,
                "isolate": "iso",
            }
        )

        with patch(
            "ivy_lsp.core.verification.run_ivy_subprocess", new=_ok_subprocess()
        ) as run:
            result = await registered["ivy/showModel"](params)

        cmd = run.call_args[0][0]
        assert cmd[0] == sys.executable
        assert cmd[-2:] == ["isolate=iso", "test.ivy"]
        assert run.call_args.kwargs["cwd"] == str(layer_dir)
        assert result["success"] is True
        assert result["isolate"] == "iso"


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
    async def test_refusal(self, _ivy_importable, method, module):
        _ivy_importable.return_value = False
        server, registered = _make_registered_handlers()
        server.indexer.resolver = _plain_resolver()
        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///tests/test_quic.ivy"},
                "workDoneToken": None,
                "isolate": "iso",
                "target": "test",
            }
        )

        with patch("ivy_lsp.core.verification.run_ivy_subprocess") as run:
            result = await registered[method](params)

        run.assert_not_called()
        _ivy_importable.assert_called_with(module)
        assert result["success"] is False
        assert result["message"] == (
            f"ivy.{module} is not importable by this server's interpreter "
            f"({sys.executable}). {method} runs Ivy in that interpreter, so "
            "Ivy must be installed into it."
        )
        assert result["output"] == []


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
# _find_enclosing_test
# ---------------------------------------------------------------------------


def _make_scoped_server(
    test_scopes: dict,
    active_test: str | None = None,
) -> MagicMock:
    """Build a mock server with a ScopedRequirementModel containing the given test scopes.

    *test_scopes* maps test_file -> frozenset of included files.
    """
    graph = ScopedRequirementModel()
    for test_file, include_closure in test_scopes.items():
        scope = TestScope(
            test_file=test_file,
            include_closure=frozenset(include_closure) | {test_file},
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="unknown",
        )
        graph.register_test_scope(scope)
    if active_test is not None:
        graph.set_active_test(active_test)

    server = MagicMock()
    server.indexer.requirement_graph = graph
    return server


class TestFindEnclosingTest:
    def test_returns_none_for_test_file(self):
        server = _make_scoped_server(
            {
                "/tests/test_quic.ivy": {"/modules/quic_packet.ivy"},
            }
        )
        result = _find_enclosing_test(server, "/tests/test_quic.ivy")
        assert result is None

    def test_returns_active_test_when_covering(self):
        server = _make_scoped_server(
            {
                "/tests/test_a.ivy": {"/modules/mod.ivy"},
                "/tests/test_b.ivy": {"/modules/mod.ivy"},
            },
            active_test="/tests/test_a.ivy",
        )
        result = _find_enclosing_test(server, "/modules/mod.ivy")
        assert result == "/tests/test_a.ivy"

    def test_returns_any_test_when_no_active(self):
        server = _make_scoped_server(
            {
                "/tests/test_b.ivy": {"/modules/mod.ivy"},
                "/tests/test_a.ivy": {"/modules/mod.ivy"},
            }
        )
        result = _find_enclosing_test(server, "/modules/mod.ivy")
        # Deterministic: sorted picks test_a first
        assert result == "/tests/test_a.ivy"

    def test_returns_none_when_no_test_covers(self):
        server = _make_scoped_server(
            {
                "/tests/test_quic.ivy": {"/modules/quic_packet.ivy"},
            }
        )
        result = _find_enclosing_test(server, "/modules/other.ivy")
        assert result is None

    def test_returns_none_when_no_indexer(self):
        server = MagicMock(spec=[])
        result = _find_enclosing_test(server, "/modules/mod.ivy")
        assert result is None

    def test_returns_none_when_no_scoped_model(self):
        server = MagicMock()
        server.indexer.requirement_graph = "not a ScopedRequirementModel"
        result = _find_enclosing_test(server, "/modules/mod.ivy")
        assert result is None

    def test_prefers_active_over_other_tests(self):
        """When active test covers the file, prefer it over alphabetically earlier tests."""
        server = _make_scoped_server(
            {
                "/tests/test_a.ivy": {"/modules/mod.ivy"},
                "/tests/test_z.ivy": {"/modules/mod.ivy"},
            },
            active_test="/tests/test_z.ivy",
        )
        result = _find_enclosing_test(server, "/modules/mod.ivy")
        assert result == "/tests/test_z.ivy"

    def test_falls_back_when_active_does_not_cover(self):
        """Active test exists but doesn't include the module."""
        server = _make_scoped_server(
            {
                "/tests/test_a.ivy": {"/modules/mod.ivy"},
                "/tests/test_z.ivy": {"/modules/other.ivy"},
            },
            active_test="/tests/test_z.ivy",
        )
        result = _find_enclosing_test(server, "/modules/mod.ivy")
        assert result == "/tests/test_a.ivy"


# ---------------------------------------------------------------------------
# Handler redirection integration tests
# ---------------------------------------------------------------------------


class TestShowModelRedirection:
    """Verify ivy/showModel redirects module files to their enclosing test."""

    @pytest.mark.asyncio
    async def test_show_model_redirects_module_to_test(self):
        server, registered = _make_registered_handlers()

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

        with patch("asyncio.create_subprocess_exec") as mock_exec:
            mock_proc = AsyncMock()
            mock_proc.communicate.return_value = (b"ok\n", b"")
            mock_proc.returncode = 0
            mock_exec.return_value = mock_proc

            result = await registered["ivy/showModel"](params)

        assert result["success"] is True
        # The command should have been called with the test file, not the module
        call_args = mock_exec.call_args[0]
        assert "test_quic.ivy" in call_args
        assert "quic_packet.ivy" not in call_args
        assert mock_exec.call_args.kwargs.get("cwd") == "/tests"

    @pytest.mark.asyncio
    async def test_show_model_no_redirect_for_test_file(self):
        server, registered = _make_registered_handlers()

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/tests/test_quic.ivy",
            include_closure=frozenset({"/tests/test_quic.ivy"}),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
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

        with patch("asyncio.create_subprocess_exec") as mock_exec:
            mock_proc = AsyncMock()
            mock_proc.communicate.return_value = (b"ok\n", b"")
            mock_proc.returncode = 0
            mock_exec.return_value = mock_proc

            result = await registered["ivy/showModel"](params)

        assert result["success"] is True
        call_args = mock_exec.call_args[0]
        assert "test_quic.ivy" in call_args
        assert mock_exec.call_args.kwargs.get("cwd") == "/tests"

    @pytest.mark.asyncio
    async def test_show_model_adds_coi_false_when_redirected_no_isolate(self):
        """When redirected and no isolate resolved, coi=false must appear."""
        server, registered = _make_registered_handlers()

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

        with patch("asyncio.create_subprocess_exec") as mock_exec:
            mock_proc = AsyncMock()
            mock_proc.communicate.return_value = (b"ok\n", b"")
            mock_proc.returncode = 0
            mock_exec.return_value = mock_proc

            await registered["ivy/showModel"](params)

        call_args = mock_exec.call_args[0]
        assert "coi=false" in call_args

    @pytest.mark.asyncio
    async def test_show_model_no_coi_false_when_isolate_matched(self):
        """When redirected but an isolate was resolved, coi=false must NOT appear."""
        server, registered = _make_registered_handlers()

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

        with (
            patch("asyncio.create_subprocess_exec") as mock_exec,
            patch(
                "ivy_lsp.lsp.document_symbols.compute_document_symbols",
                return_value=[ns_symbol],
            ),
        ):
            mock_proc = AsyncMock()
            mock_proc.communicate.return_value = (b"ok\n", b"")
            mock_proc.returncode = 0
            mock_exec.return_value = mock_proc

            await registered["ivy/showModel"](params)

        call_args = mock_exec.call_args[0]
        assert "isolate=quic_packet" in call_args
        assert "coi=false" not in call_args

    @pytest.mark.asyncio
    async def test_show_model_no_coi_false_when_not_redirected(self):
        """When file is a test (no redirection), coi=false must NOT appear."""
        server, registered = _make_registered_handlers()

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/tests/test_quic.ivy",
            include_closure=frozenset({"/tests/test_quic.ivy"}),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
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

        with patch("asyncio.create_subprocess_exec") as mock_exec:
            mock_proc = AsyncMock()
            mock_proc.communicate.return_value = (b"ok\n", b"")
            mock_proc.returncode = 0
            mock_exec.return_value = mock_proc

            await registered["ivy/showModel"](params)

        call_args = mock_exec.call_args[0]
        assert "coi=false" not in call_args


class TestVerifyRedirection:
    @pytest.mark.asyncio
    async def test_verify_redirects_module_to_test(self):
        server, registered = _make_registered_handlers()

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

        with patch("asyncio.create_subprocess_exec") as mock_exec:
            mock_proc = AsyncMock()
            mock_proc.communicate.return_value = (b"ok\n", b"")
            mock_proc.returncode = 0
            mock_exec.return_value = mock_proc

            result = await registered["ivy/verify"](params)

        assert result["success"] is True
        call_args = mock_exec.call_args[0]
        assert "test_quic.ivy" in call_args
        assert mock_exec.call_args.kwargs.get("cwd") == "/tests"

    @pytest.mark.asyncio
    async def test_verify_adds_coi_false_when_redirected_no_isolate(self):
        """When redirected and no isolate resolved, coi=false must appear."""
        server, registered = _make_registered_handlers()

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

        with patch("asyncio.create_subprocess_exec") as mock_exec:
            mock_proc = AsyncMock()
            mock_proc.communicate.return_value = (b"ok\n", b"")
            mock_proc.returncode = 0
            mock_exec.return_value = mock_proc

            await registered["ivy/verify"](params)

        call_args = mock_exec.call_args[0]
        assert "coi=false" in call_args

    @pytest.mark.asyncio
    async def test_verify_no_coi_false_when_not_redirected(self):
        """When file is a test (no redirection), coi=false must NOT appear."""
        server, registered = _make_registered_handlers()

        graph = ScopedRequirementModel()
        scope = TestScope(
            test_file="/tests/test_quic.ivy",
            include_closure=frozenset({"/tests/test_quic.ivy"}),
            exported_actions=frozenset(),
            imported_actions=frozenset(),
            tester_role="client",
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

        with patch("asyncio.create_subprocess_exec") as mock_exec:
            mock_proc = AsyncMock()
            mock_proc.communicate.return_value = (b"ok\n", b"")
            mock_proc.returncode = 0
            mock_exec.return_value = mock_proc

            await registered["ivy/verify"](params)

        call_args = mock_exec.call_args[0]
        assert "coi=false" not in call_args


class TestCompileRedirection:
    @pytest.mark.asyncio
    async def test_compile_redirects_module_to_test(self):
        server, registered = _make_registered_handlers()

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
        )
        graph.register_test_scope(scope)
        server.indexer.requirement_graph = graph
        server.indexer.resolver = _plain_resolver()

        params = _make_namedtuple_params(
            {
                "textDocument": {"uri": "file:///modules/quic_packet.ivy"},
                "workDoneToken": None,
                "target": "test",
            }
        )

        compile_runner = AsyncMock(return_value=_runner_result())
        with patch("ivy_lsp.lsp.commands.run_ivy_compile", new=compile_runner):
            result = await registered["ivy/compile"](params)

        assert result["success"] is True
        assert compile_runner.call_args[0][0] == "/tests/test_quic.ivy"
