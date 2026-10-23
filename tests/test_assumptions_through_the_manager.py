"""``ivy_assumptions`` compiles through a subprocess compile manager of its own.

The tool is never delegated (``local_only``). In the MCP process it compiles
through the ``CompilerManager`` that ``start_mcp`` builds beside the include
resolver, on the tool executor, keyed by the file's full path: the file
compiles in its own layer's staging directory. On a Language Server's sidecar
it compiles through a manager the sidecar builds at its first call once the
server's indexer exists, never the server's own. The in-process compile path
is gone, so no compile holds the parser lock. A snapshot built from the
compiler's IR prints each axiom as Ivy prints a labelled formula, and a
Language Server whose manager cannot be built runs with Tier 3 compilation off.
"""

from __future__ import annotations

import asyncio
import dataclasses
import gc
import json
import logging
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from _silent_handlers import find_silent_broad_handlers
from test_compile_own_layer_dir import _clash_workspace, _manager, _only, _spied_records
from test_compile_queue_manager import _as_stored, _Harness, _queue
from test_ivy_install_gate import _app_payload

import ivy_lsp
from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation.ir import CompiledModuleIR, LabeledFormulaIR
from ivy_lsp.core.semantic.snapshots import ModuleSnapshot
from ivy_lsp.mcp import client as sidecar_client
from tests.helpers.mcp_helpers import extract_text

pytestmark = pytest.mark.unit

_PKG = Path(ivy_lsp.__file__).resolve().parent
_CM_TARGET = "ivy_lsp.core.compilation.compiler_manager.CompilerManager"


def _state_context(root: Path, **state_kwargs):
    """A standalone-server state and the tool context it builds."""
    from ivy_lsp.mcp.server import McpServerState

    state = McpServerState(root=str(root), **state_kwargs)
    return state, state.build_tool_context()


async def _assumptions(ctx, **args) -> dict:
    """Call ``ivy_assumptions`` through a real FastMCP app over *ctx*."""
    from ivy_lsp.mcp.server import create_mcp_app

    result = await create_mcp_app(ctx).call_tool("ivy_assumptions", args)
    return json.loads(extract_text(result))


class _RecordingManager:
    """A compiler manager that records each compile's thread and path."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def compile_sync(self, source: str, filepath: str) -> CompiledModuleIR:
        self.calls.append((threading.current_thread().name, filepath))
        return CompiledModuleIR(success=True, source_file=filepath)


# -- the colliding basename, through the manager -----------------------------


async def test_a_colliding_basename_compiles_against_its_own_layer(tmp_path):
    """Layer quic's test sees quic's ``shared.ivy``; the flat root holds apt's."""
    pytest.importorskip("ivy.ivy_compiler")
    ws, resolver = _clash_workspace(tmp_path)
    mgr = _manager(resolver)
    try:
        _, ctx = _state_context(
            ws, staging_dir=resolver._staging_dir, resolver=resolver
        )
        ctx.compiler_manager = mgr
        with _spied_records() as records:
            payload = await _assumptions(
                ctx, relative_path="protocol-testing/quic/quic_test.ivy", mode="list"
            )
    finally:
        mgr.shutdown()
        resolver.cleanup_staging()

    # Against the flat root's copy (apt's, defining byte) the test fails with
    # "redefining byte"; against its own layer's copy it compiles.
    assert "success" not in payload, payload  # an error carries success=False
    assert payload["file"] == "protocol-testing/quic/quic_test.ivy"
    assert payload["mode"] == "list"
    # The tester's view: no axioms, the synthesised extract isolate.
    assert payload["axioms"] == []
    assert payload["axiom_count"] == 0
    assert isinstance(payload["uninterpreted_sorts"], list)
    assert "extract" in payload["isolates"]
    completed = _only(records, "Compilation completed")["data"]
    assert completed["success"] is True
    assert completed["staging"] == "layer:quic"


# -- the in-process path is gone ---------------------------------------------


def test_no_code_names_compiler_session():
    from ivy_lsp.core.adapters import compiler_adapter

    assert not hasattr(compiler_adapter, "CompilerSession")
    hits = [
        str(path.relative_to(_PKG))
        for path in _PKG.rglob("*.py")
        if "CompilerSession" in path.read_text(encoding="utf-8")
    ]
    assert hits == []


def test_the_in_process_helpers_are_gone():
    from ivy_lsp.core.adapters import compiler_adapter

    gone = {
        "_executor",
        "_extract_module_snapshot",
        "_extract_signature_snapshot",
    }
    assert gone.isdisjoint(vars(compiler_adapter))
    assert not hasattr(compiler_adapter.CompilerAdapter, "COMPILE_TIMEOUT")
    assert "raw_module" not in {f.name for f in dataclasses.fields(ModuleSnapshot)}


def test_the_adapter_requires_a_manager():
    from ivy_lsp.core.adapters.compiler_adapter import CompilerAdapter

    with pytest.raises(TypeError):
        CompilerAdapter()


# -- where a call compiles ---------------------------------------------------


def test_the_tool_is_local_only():
    import ivy_lsp.mcp.tools as tools

    assert "ivy_assumptions" in tools._LOCAL_ONLY_TOOLS


async def test_a_call_with_a_sidecar_port_runs_locally(caplog):
    from ivy_lsp.mcp.tools import _try_sidecar_delegation

    caplog.set_level(logging.DEBUG, logger="ivy_lsp.mcp.tools")
    old_port = sidecar_client.get_sidecar_port()
    try:
        sidecar_client.set_sidecar_port(19847)
        # A host with the same (empty) selection, which would take the call.
        sidecar_client.set_sidecar_host_selection(19847, {"group": None, "layers": []})
        with patch(
            "ivy_lsp.mcp.tools.call_sidecar_once", new_callable=AsyncMock
        ) as sent:
            result = await _try_sidecar_delegation(
                "ivy_assumptions", {"relative_path": "a.ivy"}, 360.0
            )
    finally:
        sidecar_client.set_sidecar_host_selection(None, None)
        sidecar_client.set_sidecar_port(old_port)

    assert result is None
    sent.assert_not_called()
    routes = [
        r.getMessage() for r in caplog.records if "[TOOL-ROUTE]" in r.getMessage()
    ]
    assert routes == ["[TOOL-ROUTE] ivy_assumptions -> local (local_only)"]


async def test_without_a_manager_the_tool_returns_a_plain_error(tmp_path):
    (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    _, ctx = _state_context(tmp_path)
    assert ctx.compiler_manager is None

    payload = await _assumptions(ctx, relative_path="a.ivy")

    assert payload["success"] is False
    assert "no compile manager" in payload["message"]
    assert "MCP server log" in payload["message"]


async def test_the_compile_runs_on_the_tool_executor_with_the_full_path(tmp_path):
    (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    _, ctx = _state_context(tmp_path)
    fake = _RecordingManager()
    ctx.compiler_manager = fake

    payload = await _assumptions(ctx, relative_path="a.ivy", mode="list")

    assert payload["axiom_count"] == 0
    ((thread, filepath),) = fake.calls
    assert thread.startswith("ivy-tool")
    assert thread != threading.current_thread().name
    assert os.path.realpath(filepath) == os.path.realpath(tmp_path / "a.ivy")


def test_the_state_carries_its_manager_into_the_context(tmp_path):
    from ivy_lsp.mcp.context import ToolContext

    manager = object()
    state, ctx = _state_context(tmp_path, compiler_manager=manager)

    assert state.compiler_manager is manager
    assert ctx.compiler_manager is manager
    assert ToolContext(root=str(tmp_path)).compiler_manager is None


# -- a Language Server's sidecar builds its own manager ----------------------


def _fake_indexer(root: Path) -> SimpleNamespace:
    """A Language Server's indexer, as the sidecar's bridge and the shutdown read it."""
    resolver = SimpleNamespace(
        _staging_dir=str(root / "staging"),
        _exclude_paths=(),
        find_all_ivy_files=lambda filter_active=False: [],
        resolve=lambda name, base: None,
        cleanup_staging=lambda: None,
    )
    return SimpleNamespace(
        resolver=resolver,
        _workspace_root=str(root),
        requirement_graph=None,
        request_stop=lambda: None,
    )


def _sidecar_server(root: Path, *, indexed: bool = True) -> SimpleNamespace:
    """A Language Server as the sidecar's bridge reads it.

    Every attribute the bridge reads is set, so nothing reads as already built.
    The server's own manager records its compiles, so a test can show that a
    sidecar call never reaches it.
    """
    (root / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    return SimpleNamespace(
        _indexer=_fake_indexer(root) if indexed else None,
        _workspace_context=None,
        _semantic_model=None,
        _initializing=False,
        _analysis_pipeline=None,
        _compiler_manager=_RecordingManager(),
        _sidecar_compiler_manager=None,
    )


def _sidecar_context(server: SimpleNamespace, root: Path):
    """The sidecar's tool context, rooted as ``start_mcp_http_thread`` roots it."""
    from ivy_lsp.mcp.context import ToolContext

    ctx = ToolContext.from_lsp_server(server)
    # With no indexer yet, the sidecar falls back to IVY_WORKSPACE_ROOT.
    ctx.root = ctx.root or str(root)
    return ctx


async def test_a_sidecar_call_compiles_through_its_own_manager_never_the_servers(
    tmp_path, monkeypatch
):
    from ivy_lsp.infra.config import reset_config

    monkeypatch.setenv("IVY_LSP_COMPILE_TIMEOUT", "77")
    monkeypatch.setenv("IVY_LSP_COMPILE_CACHE_TTL", "11")
    monkeypatch.setenv("IVY_LSP_COMPILE_WORKERS", "3")
    monkeypatch.setenv("IVY_LSP_COMPILE_QUEUE_TIMEOUT", "7.5")
    reset_config()
    server = _sidecar_server(tmp_path)
    ctx = _sidecar_context(server, tmp_path)
    own = _RecordingManager()

    with patch(_CM_TARGET, return_value=own) as made:
        payload = await _assumptions(ctx, relative_path="a.ivy", mode="list")

    assert payload["axiom_count"] == 0, payload
    # Built from the live resolver and staging folder, with the MCP process's keys.
    made.assert_called_once()
    assert made.call_args.args == (str(tmp_path / "staging"),)
    assert made.call_args.kwargs == {
        "timeout": 77.0,
        "cache_ttl": 11.0,
        "max_concurrent": 3,
        "resolver": server._indexer.resolver,
        "queue_timeout": 7.5,
    }
    ((_, filepath),) = own.calls
    assert os.path.realpath(filepath) == os.path.realpath(tmp_path / "a.ivy")
    assert server._compiler_manager.calls == []  # the server's own is never used
    assert ctx.compiler_manager is None


async def test_a_second_sidecar_call_reuses_the_sidecars_manager(tmp_path):
    server = _sidecar_server(tmp_path)
    ctx = _sidecar_context(server, tmp_path)
    own = _RecordingManager()

    with patch(_CM_TARGET, return_value=own) as made:
        await _assumptions(ctx, relative_path="a.ivy", mode="list")
        await _assumptions(ctx, relative_path="a.ivy", mode="list")

    made.assert_called_once()
    assert len(own.calls) == 2


def test_two_first_sidecar_calls_at_once_build_one_manager(tmp_path):
    ctx = _sidecar_context(_sidecar_server(tmp_path), tmp_path)
    entered = threading.Event()
    release = threading.Event()
    built: list = []

    def slow_build(*args, **kwargs):
        built.append(object())
        entered.set()
        release.wait(5)
        return built[-1]

    got: list = []
    with patch(_CM_TARGET, side_effect=slow_build):
        first = threading.Thread(
            target=lambda: got.append(ctx.sidecar_compile_manager())
        )
        first.start()
        assert entered.wait(5)
        second = threading.Thread(
            target=lambda: got.append(ctx.sidecar_compile_manager())
        )
        second.start()
        time.sleep(0.2)  # the second call is in, while the first still builds
        release.set()
        first.join(5)
        second.join(5)

    assert len(built) == 1
    assert got == [built[0], built[0]]


async def test_a_sidecar_call_before_the_index_exists_builds_nothing(tmp_path):
    server = _sidecar_server(tmp_path, indexed=False)
    ctx = _sidecar_context(server, tmp_path)

    with patch(_CM_TARGET) as made:
        payload = await _assumptions(ctx, relative_path="a.ivy", mode="list")

    assert payload["success"] is False
    assert "no workspace index yet" in payload["message"]
    # Readiness means "the interpreter can import Ivy", which is not this.
    assert "ready" not in payload["message"]
    made.assert_not_called()


async def test_a_sidecar_manager_that_fails_to_build_points_at_the_servers_log(
    tmp_path, caplog
):
    caplog.set_level(logging.WARNING, logger="ivy_lsp.mcp.tools.assumptions")
    server = _sidecar_server(tmp_path)
    ctx = _sidecar_context(server, tmp_path)

    with patch(_CM_TARGET, side_effect=OSError("no scratch dir")) as made:
        first = await _assumptions(ctx, relative_path="a.ivy", mode="list")
        second = await _assumptions(ctx, relative_path="a.ivy", mode="list")

    assert first["success"] is False
    assert "could not build its compile manager" in first["message"]
    assert "Language Server's log" in first["message"]
    assert second["message"] == first["message"]
    # Nothing is kept, so the next call tries again.
    assert made.call_count == 2
    warnings = [
        r
        for r in caplog.records
        if r.name == "ivy_lsp.mcp.tools.assumptions"
        and "compile manager" in r.getMessage()
    ]
    assert len(warnings) == 2
    assert all(w.levelno == logging.WARNING and w.exc_info for w in warnings)


def _shut_down(root: Path, *, sidecar_called: bool) -> MagicMock:
    """Shut a Language Server down; return its managers' and sidecar's calls in order.

    When *sidecar_called*, its sidecar first builds its own manager, as at a
    first ``ivy_assumptions`` call, so the server shuts down what it owns.
    """
    from lsprotocol import types as lsp

    from ivy_lsp.lsp.server import IvyLanguageServer
    from ivy_lsp.mcp.context import ToolContext

    order = MagicMock()
    server = IvyLanguageServer()
    server._indexer = _fake_indexer(root)
    server._compiler_manager = order.servers
    if sidecar_called:
        with patch(_CM_TARGET, return_value=order.sidecars):
            ToolContext.from_lsp_server(server).sidecar_compile_manager()
    with (
        patch.object(server, "_stop_mcp_sidecar", order.stop_sidecar),
        patch("ivy_lsp.infra.utils.async_subprocess.kill_all_registered"),
    ):
        server.protocol.fm.features[lsp.SHUTDOWN](None)
    return order


def test_the_server_shuts_the_sidecars_manager_down_beside_its_own(tmp_path):
    order = _shut_down(tmp_path, sidecar_called=True)

    assert order.mock_calls == [
        call.servers.shutdown(),
        call.sidecars.shutdown(),
        call.stop_sidecar(),
    ]


def test_a_sidecar_manager_never_built_is_not_shut_down(tmp_path):
    order = _shut_down(tmp_path, sidecar_called=False)

    assert order.mock_calls == [call.servers.shutdown(), call.stop_sidecar()]


def _start_returning_app(tmp_path):
    """Run ``start_mcp`` without serving; return its app and tool context."""
    from ivy_lsp.mcp import startup

    seen = []
    real = startup.create_mcp_app

    def capture(ctx):
        seen.append(ctx)
        return real(ctx)

    with patch.object(startup, "create_mcp_app", side_effect=capture):
        app = startup.start_mcp(workspace_root=str(tmp_path), _return_app=True)
    (ctx,) = seen
    return app, ctx


def _start_capturing_context(tmp_path):
    """Run ``start_mcp`` without serving; return the tool context it built."""
    return _start_returning_app(tmp_path)[1]


def test_start_mcp_builds_the_manager_with_the_servers_keys(tmp_path, monkeypatch):
    from ivy_lsp.infra.config import reset_config

    monkeypatch.setenv("IVY_LSP_COMPILE_TIMEOUT", "77")
    monkeypatch.setenv("IVY_LSP_COMPILE_CACHE_TTL", "11")
    monkeypatch.setenv("IVY_LSP_COMPILE_WORKERS", "3")
    monkeypatch.setenv("IVY_LSP_COMPILE_QUEUE_TIMEOUT", "7.5")
    reset_config()
    with patch(_CM_TARGET) as made:
        ctx = _start_capturing_context(tmp_path)

    made.assert_called_once()
    assert made.call_args.args == (ctx.staging_dir,)
    # The configured compile_cache_ttl (11), as the Language Server's.
    assert made.call_args.kwargs == {
        "timeout": 77.0,
        "cache_ttl": 11.0,
        "max_concurrent": 3,
        "resolver": ctx.include_resolver,
        "queue_timeout": 7.5,
    }
    assert ctx.include_resolver is not None
    assert ctx.compiler_manager is made.return_value


def test_a_manager_that_fails_to_build_is_logged_and_left_out(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="ivy_lsp.mcp.startup")
    with patch(_CM_TARGET, side_effect=OSError("no scratch dir")):
        ctx = _start_capturing_context(tmp_path)

    assert ctx.compiler_manager is None
    (warning,) = [
        r
        for r in caplog.records
        if r.name == "ivy_lsp.mcp.startup" and "CompilerManager" in r.getMessage()
    ]
    assert warning.levelno == logging.WARNING
    assert warning.exc_info is not None


def _ir_with_axioms(count: int) -> CompiledModuleIR:
    pairs = [(f"a{i}", f"forall X. p{i}(X)") for i in range(count)]
    return CompiledModuleIR(success=True, labeled_axioms=_formulas(pairs))


async def test_an_unchanged_closure_is_served_and_an_include_edit_compiles_again(
    tmp_path, monkeypatch
):
    """The server's manager caches: a call is served while the closure holds."""
    monkeypatch.setenv("IVY_LSP_COMPILE_CACHE_TTL", "600")
    (tmp_path / "inc.ivy").write_text("#lang ivy1.7\ntype t\n")
    (tmp_path / "top.ivy").write_text("#lang ivy1.7\ninclude inc\n")
    harness = _Harness()
    with patch.object(cm, "multiprocessing") as mp:
        mp.get_context.return_value.Pipe = harness.pipe
        mp.get_context.return_value.Process = harness.process
        _app, ctx = _start_returning_app(tmp_path)
        top = ctx.validate_path("top.ivy")

        harness.plan(top, finish_after=0.0, payload=_ir_with_axioms(1))
        first = await _assumptions(ctx, relative_path="top.ivy", mode="list")
        # Planned so that a compile, if one starts, ends at once.
        harness.plan(top, finish_after=0.0, payload=_ir_with_axioms(1))
        served = await _assumptions(ctx, relative_path="top.ivy", mode="list")
        harness.plans.pop(top, None)
        assert len(harness.procs_for(top)) == 1

        (tmp_path / "inc.ivy").write_text("#lang ivy1.7\ntype t\naxiom true\n")
        harness.plan(top, finish_after=0.0, payload=_ir_with_axioms(2))
        third = await _assumptions(ctx, relative_path="top.ivy", mode="list")

    counts = (first["axiom_count"], served["axiom_count"], third["axiom_count"])
    assert counts == (1, 1, 2)
    assert len(harness.procs_for(top)) == 2


def test_the_servers_manager_returns_its_cached_compile_without_a_process(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("IVY_LSP_COMPILE_CACHE_TTL", "600")
    source = "#lang ivy1.7\ninclude inc\n"
    (tmp_path / "inc.ivy").write_text("#lang ivy1.7\ntype t\n")
    (tmp_path / "top.ivy").write_text(source)
    harness = _Harness()
    with patch.object(cm, "multiprocessing") as mp:
        mp.get_context.return_value.Pipe = harness.pipe
        mp.get_context.return_value.Process = harness.process
        _app, ctx = _start_returning_app(tmp_path)
        top = ctx.validate_path("top.ivy")
        manager = ctx.compiler_manager

        harness.plan(top, finish_after=0.0)
        first = manager.compile_sync(source, top)
        harness.plan(top, finish_after=0.0)
        second = manager.compile_sync(source, top)

    assert _as_stored(second) == _as_stored(first)
    assert len(harness.procs_for(top)) == 1


def test_a_returned_app_does_not_leak_its_compile_scratch_dir(tmp_path):
    app, ctx = _start_returning_app(tmp_path)
    scratch = ctx.compiler_manager._scratch_dir
    assert os.path.isdir(scratch)

    del app, ctx
    gc.collect()

    assert not os.path.exists(scratch)


def test_start_mcp_shuts_its_manager_down_when_serving_ends(tmp_path, monkeypatch):
    from ivy_lsp.infra.config import reset_config
    from ivy_lsp.mcp import startup
    from ivy_lsp.mcp.server import McpServerState

    monkeypatch.setenv("IVY_MCP_DISABLE_UPGRADE", "1")
    reset_config()
    with (
        patch(_CM_TARGET) as made,
        patch.object(McpServerState, "prewarm"),
        patch("anyio.run") as served,
    ):
        startup.start_mcp(workspace_root=str(tmp_path))

    served.assert_called_once()
    made.return_value.shutdown.assert_called_once_with()


# -- one file's calls queue; different files' do not -------------------------


async def test_two_calls_on_one_file_queue_and_both_compile(tmp_path):
    from ivy_lsp.mcp.server import create_mcp_app

    (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    with _queue(timeout=5.0, cache_ttl=0.0, queue_timeout=5.0) as (mgr, h):
        _, ctx = _state_context(tmp_path, compiler_manager=mgr)
        path = ctx.validate_path("a.ivy")
        h.plan(path, finish_after=0.3)
        app = create_mcp_app(ctx)

        async def call():
            result = await app.call_tool("ivy_assumptions", {"relative_path": "a.ivy"})
            return json.loads(extract_text(result))

        async def plan_the_second():
            while not h.procs_for(path):
                await asyncio.sleep(0.01)
            h.plan(path, finish_after=0.0)

        first, second, _ = await asyncio.gather(call(), call(), plan_the_second())
        procs = h.procs_for(path)

    assert "success" not in first, first
    assert "success" not in second, second
    assert len(procs) == 2  # each call compiled
    assert not any(p.channel.killed for p in procs)  # neither superseded


async def _wait_for_procs(harness, path, count):
    while len(harness.procs_for(path)) < count:
        await asyncio.sleep(0.01)


async def test_a_call_timed_out_in_the_queue_never_compiles(tmp_path, monkeypatch):
    """Its budget ends while it waits its turn: it leaves without compiling."""
    from ivy_lsp.infra.config import reset_config
    from ivy_lsp.mcp.server import create_mcp_app

    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_ASSUMPTIONS", "1")
    reset_config()
    (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    with _queue(timeout=5.0, cache_ttl=0.0, queue_timeout=5.0) as (mgr, h):
        _, ctx = _state_context(tmp_path, compiler_manager=mgr)
        path = ctx.validate_path("a.ivy")
        h.plan(path, finish_after=1.6)  # the first holds its turn past 1 s
        app = create_mcp_app(ctx)

        async def call():
            result = await app.call_tool("ivy_assumptions", {"relative_path": "a.ivy"})
            return _app_payload(result)

        first = asyncio.create_task(call())
        await _wait_for_procs(h, path, 1)
        second = await call()  # times out at 1 s, queued behind the first
        await first
        await asyncio.sleep(1.0)  # the first's compile ends at ~1.6 s

        assert second["success"] is False
        assert len(h.procs_for(path)) == 1  # the queued call never compiled

        # The turn was handed back: a later call compiles.
        h.plan(path, finish_after=0.0)
        third = await call()
        assert "success" not in third, third
        assert len(h.procs_for(path)) == 2


async def test_a_waiting_call_compiles_the_text_after_its_wait(tmp_path, monkeypatch):
    from ivy_lsp.mcp.server import create_mcp_app

    sources = []
    real_process = _Harness.process

    def recording(self, target=None, args=(), daemon=None):
        sources.append(args[0])
        return real_process(self, target=target, args=args, daemon=daemon)

    monkeypatch.setattr(_Harness, "process", recording)
    top = tmp_path / "a.ivy"
    top.write_text("#lang ivy1.7\ntype before\n")
    with _queue(timeout=5.0, cache_ttl=0.0, queue_timeout=5.0) as (mgr, h):
        _, ctx = _state_context(tmp_path, compiler_manager=mgr)
        path = ctx.validate_path("a.ivy")
        h.plan(path, finish_after=0.5)
        app = create_mcp_app(ctx)

        async def call():
            result = await app.call_tool("ivy_assumptions", {"relative_path": "a.ivy"})
            return _app_payload(result)

        first = asyncio.create_task(call())
        await _wait_for_procs(h, path, 1)
        h.plan(path, finish_after=0.0)
        second = asyncio.create_task(call())
        await asyncio.sleep(0.2)  # the second is waiting its turn
        top.write_text("#lang ivy1.7\ntype after\n")
        await asyncio.gather(first, second)

    assert sources == ["#lang ivy1.7\ntype before\n", "#lang ivy1.7\ntype after\n"]


class _RendezvousManager:
    """Each compile waits to see the other file's compile start."""

    def __init__(self) -> None:
        self.entered = {"a.ivy": threading.Event(), "b.ivy": threading.Event()}
        self.saw_the_other: dict[str, bool] = {}

    def compile_sync(self, source: str, filepath: str) -> CompiledModuleIR:
        name = os.path.basename(filepath)
        other = "b.ivy" if name == "a.ivy" else "a.ivy"
        self.entered[name].set()
        self.saw_the_other[name] = self.entered[other].wait(2.0)
        return CompiledModuleIR(success=True, source_file=filepath)


async def test_calls_on_two_files_run_at_once(tmp_path):
    for name in ("a.ivy", "b.ivy"):
        (tmp_path / name).write_text("#lang ivy1.7\ntype t\n")
    _, ctx = _state_context(tmp_path)
    fake = _RendezvousManager()
    ctx.compiler_manager = fake

    payloads = await asyncio.gather(
        _assumptions(ctx, relative_path="a.ivy"),
        _assumptions(ctx, relative_path="b.ivy"),
    )

    assert all("success" not in p for p in payloads), payloads
    assert fake.saw_the_other == {"a.ivy": True, "b.ivy": True}


class _OneResultManager:
    def __init__(self, ir: CompiledModuleIR) -> None:
        self.ir = ir

    def compile_sync(self, source: str, filepath: str) -> CompiledModuleIR:
        return self.ir


_NEVER_RAN = [
    (["Compilation queue stalled"], {"cause": "queue_timeout"}, "stalled"),
    (["Compilation did not complete"], {}, "usable result"),
    (["Compilation superseded"], {"marker": "superseded"}, "superseded"),
    (["EOF on the pipe"], {"cause": "crashed"}, "crashed"),
    (["Compilation timed out"], {"cause": "timed_out"}, "time budget"),
]


@pytest.mark.parametrize(
    "errors, fields, said",
    _NEVER_RAN,
    ids=["queue_timeout", "did-not-complete", "superseded", "crashed", "timed_out"],
)
async def test_a_compile_that_never_ran_is_not_called_a_compile_error(
    tmp_path, errors, fields, said
):
    (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    _, ctx = _state_context(tmp_path)
    ir = CompiledModuleIR.empty("a.ivy", errors=errors, **fields)
    ctx.compiler_manager = _OneResultManager(ir)

    payload = await _assumptions(ctx, relative_path="a.ivy")

    assert payload["success"] is False
    assert "must compile" not in payload["message"]
    assert said in payload["message"]
    assert errors[0] in payload["message"]


class _OSErrorManager:
    def compile_sync(self, source: str, filepath: str) -> CompiledModuleIR:
        raise OSError(24, "Too many open files")


async def test_an_oserror_from_the_compile_is_not_a_read_failure(tmp_path):
    from ivy_lsp.mcp.server import create_mcp_app

    (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    _, ctx = _state_context(tmp_path)
    ctx.compiler_manager = _OSErrorManager()

    result = await create_mcp_app(ctx).call_tool(
        "ivy_assumptions", {"relative_path": "a.ivy"}
    )
    text = json.dumps(_app_payload(result))

    assert "Could not read" not in text
    assert "Too many open files" in text


async def test_an_unreadable_file_says_it_could_not_be_read(tmp_path):
    top = tmp_path / "a.ivy"
    top.write_text("#lang ivy1.7\ntype t\n")
    top.chmod(0)
    try:
        _, ctx = _state_context(tmp_path)
        ctx.compiler_manager = _RecordingManager()

        payload = await _assumptions(ctx, relative_path="a.ivy")
    finally:
        top.chmod(0o644)

    assert payload["success"] is False
    assert payload["message"].startswith("Could not read ")
    assert ctx.compiler_manager.calls == []  # nothing compiled


async def test_a_compile_error_still_says_the_file_must_compile(tmp_path):
    (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    _, ctx = _state_context(tmp_path)
    failed = CompiledModuleIR.empty(
        "a.ivy", errors=["a.ivy(2): error: boom"], cause="compile_error"
    )
    ctx.compiler_manager = _OneResultManager(failed)

    payload = await _assumptions(ctx, relative_path="a.ivy")

    assert "the file must compile" in payload["message"]
    assert "a.ivy(2): error: boom" in payload["message"]


# -- the snapshot prints a labelled formula as Ivy does ----------------------


def _formulas(pairs):
    return tuple(LabeledFormulaIR(label=label, formula_str=f) for label, f in pairs)


def _ir(axioms, conjectures=()):
    """A compiled IR built by hand: formula text from one process only."""
    return CompiledModuleIR(
        success=True,
        labeled_axioms=_formulas(axioms),
        labeled_conjectures=_formulas(conjectures),
    )


def test_a_labelled_axiom_reads_label_then_formula():
    snap = ModuleSnapshot.from_ir(_ir([("axiom1", "forall X. ~r(X,X)")]))
    assert snap.axioms == ["[axiom1] forall X. ~r(X,X)"]


def test_an_unlabelled_axiom_is_the_bare_formula():
    snap = ModuleSnapshot.from_ir(_ir([("", "forall X. ~r(X,X)")]))
    assert snap.axioms == ["forall X. ~r(X,X)"]


def test_conjectures_read_as_axioms_do():
    snap = ModuleSnapshot.from_ir(
        _ir([], conjectures=[("inv1", "forall X. p(X)"), ("", "q")])
    )
    assert snap.conjectures == ["[inv1] forall X. p(X)", "q"]


# -- the Language Server's fallback ------------------------------------------


def test_a_manager_that_fails_in_the_language_server_turns_tier_3_off(caplog):
    from ivy_lsp.core.adapters.null_adapter import NullCompilerAdapter
    from ivy_lsp.lsp.server import IvyLanguageServer

    caplog.set_level(logging.WARNING)
    server = IvyLanguageServer.__new__(IvyLanguageServer)
    server._semantic_model = None
    server._full_mode = True
    server._indexer = None
    server._parser = MagicMock()
    server._compiler_manager = None
    server.window_show_message = MagicMock()
    with (
        patch(_CM_TARGET, side_effect=OSError("no scratch dir")),
        patch("ivy_lsp.core.adapters.ast_enrichment_adapter.AstEnrichmentAdapter"),
        patch("ivy_lsp.core.semantic.analysis_pipeline.AnalysisPipeline") as pipeline,
    ):
        server._setup_analysis_pipeline()

    pipeline.assert_called_once()  # the pipeline is still built
    assert isinstance(pipeline.call_args.args[3], NullCompilerAdapter)
    assert any(
        r.levelno == logging.WARNING and "Tier 3 compilation is off" in r.getMessage()
        for r in caplog.records
    )
    shown = [c.args[0].message for c in server.window_show_message.call_args_list]
    assert any("Tier 3 compilation is off" in m for m in shown)


# -- standing rule: no silent broad handler in a touched file ----------------


@pytest.mark.parametrize(
    "relative",
    [
        "core/adapters/compiler_adapter.py",
        "core/adapters/protocols.py",
        "core/compilation/compiler_manager.py",
        "core/parsing/parser_session.py",
        "core/semantic/snapshots.py",
        "infra/config.py",
        "lsp/server_setup.py",
        "mcp/context.py",
        "mcp/server.py",
        "mcp/startup.py",
        "mcp/tool_budgets.py",
        "mcp/tools/__init__.py",
        "mcp/tools/assumptions.py",
    ],
)
def test_no_silent_broad_handler(relative):
    assert find_silent_broad_handlers(str(_PKG / relative)) == []
