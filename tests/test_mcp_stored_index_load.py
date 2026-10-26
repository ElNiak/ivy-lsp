"""A build the MCP process starts waits for the process's stored-index load.

The standalone MCP process registers its tools, then its pre-warm thread loads the stored
indexes. A model or graph build started meanwhile used to read ``workspace_context`` as
``None`` and rebuild every protocol from source. ``McpServerState.stored_index_load`` records
the load: ``prewarm()`` marks it loading before the thread starts, the thread ends it, and the
two build functions wait while it reads loading. A state built without ``prewarm()`` reads not
started and builds at once, as before.

Builds are started through ``get_model_or_none(timeout=0)`` and the graph builder's
``get_or_wait(0)`` and waited on through ``wait_for_active()``.

A tool call during the load waits for it only briefly, polling on the event loop, then is
told the build is queued, waiting for the stored-index load; ``ivy_status`` and
``ivy_readback`` say the load is in progress rather than that nothing is loaded. Those
tests shorten ``server.STORED_INDEX_LOAD_WAIT_SECONDS``; one pins its value.

An ``ivy_index`` build that finishes during the load owes the record a reload: the pre-warm
reads the stored indexes again before the load ends, hands only the final context to both
holders, and drops the file caches but never the builders. Outside the load, ``ivy_index``'s
callback reloads the tool context's copy as before.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ivy_lsp.core.parsing import parser_session
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.index_builder import IndexBuilder
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp import server, startup
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState, create_mcp_app
from ivy_lsp.mcp.tools import queued_waiting_for
from ivy_lsp.mcp.tools._helpers import get_model_or_error
from ivy_lsp.mcp.tools.readback import register_readback_tools
from tests.helpers.mcp_helpers import extract_text

pytestmark = pytest.mark.unit

_SERVER_LOGGER = "ivy_lsp.mcp.server"
_WAIT_STARTS = "waits for the stored-index load"
_WAIT_ENDS = "for the stored-index load, which"
_OWN_THREADS = ("mcp-prewarm", "-build", "-deadline")


class _FakeContext:
    """A loaded workspace context holding one protocol's stored index."""

    protocol_indexes = {"quic": object()}
    index_refusals: dict[str, str] = {}

    def has_index(self) -> bool:
        return True

    def list_protocols(self) -> list[str]:
        return ["quic"]


def _wait_for(condition, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "condition not reached in time"
        time.sleep(0.01)


def _logged(caplog, text: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if text in r.getMessage()]


# Threads alive when the test started. A build another module leaked into this worker is
# neither joined here nor blamed on this file.
_PRESENT: set[threading.Thread] = set()


@pytest.fixture(autouse=True)
def _note_present_threads():
    _PRESENT.clear()
    _PRESENT.update(threading.enumerate())
    yield
    _PRESENT.clear()


def _join_own_threads(names: tuple[str, ...] = _OWN_THREADS) -> None:
    for thread in threading.enumerate():
        if thread in _PRESENT:
            continue
        if thread.name == names[0] or thread.name.endswith(names[1:]):
            thread.join(timeout=30)
            assert not thread.is_alive(), f"{thread.name} did not finish"


class _SlowLoad:
    """A ``WorkspaceContext.load`` that blocks until the test releases it.

    It returns ``context`` on every call, or, when ``contexts`` is set, its n-th item on
    the n-th call (the last item from then on); an item that is an exception is raised.
    """

    def __init__(self) -> None:
        self.release = threading.Event()
        self.context = _FakeContext()
        self.contexts: list | None = None
        self.calls = 0
        self.error: Exception | None = None
        self.on_load = None

    def load(self, cls, root):
        self.calls += 1
        if self.on_load is not None:
            self.on_load()
        assert self.release.wait(30), "the test never released the stored-index load"
        if self.error is not None:
            raise self.error
        if self.contexts is None:
            return self.context
        item = self.contexts[min(self.calls, len(self.contexts)) - 1]
        if isinstance(item, BaseException):
            raise item
        return item


@pytest.fixture
def slow_load(monkeypatch):
    """Replace ``WorkspaceContext.load`` with one the test releases; release it at teardown."""
    fake = _SlowLoad()
    monkeypatch.setattr(
        WorkspaceContext, "load", classmethod(lambda cls, root: fake.load(cls, root))
    )
    yield fake
    fake.release.set()


@pytest.fixture
def builds(monkeypatch):
    """Record the ``workspace_context`` each model and graph build receives."""
    seen: dict[str, list] = {"model": [], "graph": []}
    results = {"model": object(), "graph": object()}

    def _model(**kwargs):
        seen["model"].append(kwargs["workspace_context"])
        return results["model"]

    def _graph(**kwargs):
        seen["graph"].append(kwargs["workspace_context"])
        return results["graph"]

    monkeypatch.setattr("ivy_lsp.mcp.server.build_mcp_model", _model)
    monkeypatch.setattr("ivy_lsp.mcp.server.build_requirement_graph", _graph)
    return seen, results


@pytest.fixture
def make_state(tmp_path, monkeypatch, slow_load):
    """Build a state whose pre-warm runs the stored-index load and no build of its own."""
    _wait_for(lambda: parser_session.build_lock_holder() is None)
    monkeypatch.setenv("IVY_LSP_PREWARM_MODEL", "0")
    monkeypatch.setenv("IVY_LSP_PREWARM_GRAPH", "0")
    reset_config()
    states: list[McpServerState] = []

    def _make() -> McpServerState:
        state = McpServerState(root=str(tmp_path))
        states.append(state)
        return state

    yield _make

    slow_load.release.set()
    _join_own_threads()
    for state in states:
        state._tool_executor.shutdown(wait=False)
    reset_config()
    assert (
        parser_session.build_lock_holder() is None
    ), "a build was left holding the build lock"


def _join_prewarm() -> None:
    _join_own_threads(names=(_OWN_THREADS[0],))


def test_a_model_build_waits_for_the_stored_index_load(
    make_state, slow_load, builds, caplog
):
    seen, results = builds
    state = make_state()
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        state.prewarm()
        assert asyncio.run(state.get_model_or_none(timeout=0)) is None
        _wait_for(lambda: seen["model"] or _logged(caplog, _WAIT_STARTS))
        assert seen["model"] == [], "the build ran before the stored-index load ended"
        slow_load.release.set()
        asyncio.run(state._model_builder.wait_for_active())

    assert seen["model"] == [slow_load.context]
    assert state.semantic_model is results["model"]
    ended = _logged(caplog, _WAIT_ENDS)
    assert len(ended) == 1 and ended[0].startswith("[MCP-INDEX] "), ended
    assert ended[0].endswith("which loaded"), ended


def test_a_graph_build_waits_for_the_stored_index_load(
    make_state, slow_load, builds, caplog
):
    seen, results = builds
    state = make_state()
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        state.prewarm()
        assert asyncio.run(state._graph_builder.get_or_wait(0)) is None
        _wait_for(lambda: seen["graph"] or _logged(caplog, _WAIT_STARTS))
        assert seen["graph"] == [], "the build ran before the stored-index load ended"
        slow_load.release.set()
        asyncio.run(state._graph_builder.wait_for_active())

    assert seen["graph"] == [slow_load.context]
    assert state._graph_builder.value is results["graph"]
    started = _logged(caplog, _WAIT_STARTS)
    assert len(started) == 1 and started[0].startswith("[MCP-INDEX] "), started


def test_a_failed_load_releases_the_waiting_build_with_no_context(
    make_state, slow_load, builds, caplog
):
    seen, _ = builds
    slow_load.error = RuntimeError("boom")
    state = make_state()
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        state.prewarm()
        assert asyncio.run(state.get_model_or_none(timeout=0)) is None
        _wait_for(lambda: seen["model"] or _logged(caplog, _WAIT_STARTS))
        assert seen["model"] == []
        slow_load.release.set()
        asyncio.run(state._model_builder.wait_for_active())

    assert seen["model"] == [None]
    assert state.stored_index_load.snapshot() == {
        "state": "failed",
        "error": "RuntimeError: boom",
    }
    ended = _logged(caplog, _WAIT_ENDS)
    assert len(ended) == 1 and ended[0].endswith("which failed"), ended


@pytest.fixture
def model_build_calls(tmp_path, monkeypatch):
    """Run the real model build on one indexed protocol; record its keywords.

    The protocol has a manifest on disk, so its rebuilt model is never written
    and lands in a "Rebuilt in memory only" line.
    """
    from ivy_lsp.core.semantic.model import SemanticModel
    from ivy_lsp.core.semantic.nodes import RfcRequirement
    from ivy_lsp.mcp import model_builder

    proto_dir = tmp_path / "protocol-testing" / "quic"
    (proto_dir / ".ivy-index").mkdir(parents=True)
    (proto_dir / "quic.ivy").write_text("#lang ivy1.7\n")
    (proto_dir / ".ivy-index" / "manifest.json").write_text('{"files": {}}')

    def _fake_build(root, find_files_fn, **kwargs):
        model = SemanticModel()
        model.add_node(
            RfcRequirement(
                id=root, rfc="RFC9000", section="4.1", text="...", level="MUST"
            )
        )
        return model

    monkeypatch.setattr(
        "ivy_lsp.core.semantic.model_builder.build_semantic_model", _fake_build
    )
    calls: list[dict] = []

    def _recording(**kwargs):
        calls.append(kwargs)
        return model_builder.build_mcp_model(**kwargs)

    monkeypatch.setattr("ivy_lsp.mcp.server.build_mcp_model", _recording)
    return calls


def test_a_failed_load_hands_its_error_to_the_model_build(
    make_state, slow_load, model_build_calls, caplog
):
    slow_load.error = RuntimeError("boom")
    state = make_state()
    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.model_builder"):
        state.prewarm()
        assert asyncio.run(state.get_model_or_none(timeout=0)) is None
        slow_load.release.set()
        asyncio.run(state._model_builder.wait_for_active())

    assert [c["workspace_context"] for c in model_build_calls] == [None]
    assert model_build_calls[0]["stored_index_load_error"] == "RuntimeError: boom"
    rebuilt = _logged(caplog, "Loaded semantic model")
    assert len(rebuilt) == 1, rebuilt
    assert rebuilt[0].endswith(
        "(rebuilt quic(the stored-index load failed: RuntimeError: boom))"
    ), rebuilt
    memory_only = _logged(caplog, "Rebuilt in memory only")
    assert len(memory_only) == 1 and "RuntimeError: boom" in memory_only[0]
    assert "every start" not in memory_only[0]


def test_a_state_with_no_load_hands_the_model_build_no_error(
    make_state, model_build_calls, caplog
):
    state = make_state()
    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.model_builder"):
        asyncio.run(state.get_model_or_none(timeout=0))
        asyncio.run(state._model_builder.wait_for_active())

    assert model_build_calls[0]["stored_index_load_error"] is None
    rebuilt = _logged(caplog, "Loaded semantic model")
    assert rebuilt[0].endswith("(rebuilt quic(stored indexes not loaded))"), rebuilt


def test_a_pre_warm_thread_that_dies_mid_load_still_releases_the_build(
    make_state, slow_load, builds
):
    """Something no ``except Exception`` catches ends the thread; the record still ends."""
    seen, _ = builds
    slow_load.error = SystemExit("stopped")
    state = make_state()
    state.prewarm()
    assert asyncio.run(state.get_model_or_none(timeout=0)) is None
    slow_load.release.set()
    _join_prewarm()

    assert state.stored_index_load.snapshot() == {
        "state": "failed",
        "error": "the pre-warm thread stopped before the stored-index load ended",
    }
    asyncio.run(state._model_builder.wait_for_active())
    assert seen["model"] == [None]


def test_a_state_with_no_prewarm_builds_at_once_without_a_context(
    make_state, builds, caplog
):
    seen, results = builds
    state = make_state()
    assert state.stored_index_load.snapshot() == {"state": "not_started"}
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        asyncio.run(state.get_model_or_none(timeout=0))
        asyncio.run(state._model_builder.wait_for_active())

    assert seen["model"] == [None]
    assert state.semantic_model is results["model"]
    assert not _logged(caplog, "stored-index load")


def test_the_record_reads_loading_as_soon_as_prewarm_returns(make_state, slow_load):
    state = make_state()
    state.prewarm()

    snapshot = state.stored_index_load.snapshot()
    assert snapshot["state"] == "loading"
    assert set(snapshot) == {"state", "seconds"}
    assert isinstance(snapshot["seconds"], float) and snapshot["seconds"] >= 0
    assert state.stored_index_load.is_loading()

    slow_load.release.set()
    _join_prewarm()
    assert state.stored_index_load.snapshot() == {"state": "loaded"}
    assert not state.stored_index_load.is_loading()


def test_the_default_tool_context_reads_not_started(tmp_path):
    ctx = ToolContext(root=str(tmp_path), staging_dir=None)

    assert ctx.get_stored_index_load() == {"state": "not_started"}


def test_a_built_tool_context_reads_the_states_record(make_state, slow_load):
    state = make_state()
    ctx = state.build_tool_context()
    assert ctx.get_stored_index_load() == {"state": "not_started"}

    state.prewarm(tool_context=ctx)
    assert ctx.get_stored_index_load()["state"] == "loading"

    slow_load.release.set()
    _join_prewarm()
    assert ctx.get_stored_index_load() == {"state": "loaded"}
    assert ctx.workspace_context is slow_load.context


@pytest.fixture
def recorded_states(monkeypatch):
    """Record every ``McpServerState`` that ``start_mcp`` builds."""
    built: list[McpServerState] = []

    class _Recording(McpServerState):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(startup, "McpServerState", _Recording)
    yield built
    for state in built:
        state._tool_executor.shutdown(wait=False)


@pytest.mark.parametrize(
    "error, outcome",
    [
        (None, {"state": "loaded"}),
        (RuntimeError("boom"), {"state": "failed", "error": "RuntimeError: boom"}),
    ],
    ids=["loaded", "failed"],
)
def test_the_synchronous_start_path_records_its_load(
    tmp_path, slow_load, recorded_states, error, outcome
):
    during_load: list[str] = []
    slow_load.error = error
    slow_load.release.set()
    slow_load.on_load = lambda: during_load.append(
        recorded_states[0].stored_index_load.snapshot()["state"]
    )

    startup.start_mcp(workspace_root=str(tmp_path), _return_app=True)

    assert len(recorded_states) == 1
    assert during_load == ["loading"]
    assert recorded_states[0].stored_index_load.snapshot() == outcome


# --- What a tool call sees while the stored indexes load ---------------------------------

_BOUND = 0.5  # the shortened wait; a call that waits it out returns within _LATE
_LATE = 2 * _BOUND
_ROOMY_BOUND = 3.0  # for a load the test ends inside the window
_QUEUED_FOR_LOAD = "Semantic model build is queued, waiting for the stored-index load"


def _set_bound(monkeypatch, seconds: float) -> None:
    # raising=False: the red run sets it on code that does not define it yet.
    monkeypatch.setattr(
        server, "STORED_INDEX_LOAD_WAIT_SECONDS", seconds, raising=False
    )


def _loading(make_state) -> tuple[McpServerState, ToolContext]:
    """Return a state whose stored-index load is in progress, and its tool context."""
    state = make_state()
    ctx = state.build_tool_context()
    state.prewarm(tool_context=ctx)
    assert state.stored_index_load.is_loading()
    return state, ctx


def _timed(coro, limit: float = 4 * _BOUND):
    """Run *coro* on a fresh loop; return its result and the seconds it took.

    A call that does not return within *limit* fails the test: before the bounded wait,
    a reader during the load blocked until the build landed.
    """

    async def _bounded():
        return await asyncio.wait_for(coro, limit)

    started = time.monotonic()
    try:
        result = asyncio.run(_bounded())
    except asyncio.TimeoutError:
        pytest.fail(f"the call was still waiting after {limit} s")
    return result, time.monotonic() - started


def _release_after(slow_load, seconds: float) -> None:
    timer = threading.Timer(seconds, slow_load.release.set)
    timer.daemon = True
    timer.start()


def _assert_queued_for_the_load(payload: dict) -> None:
    assert payload["message"] == _QUEUED_FOR_LOAD
    assert payload["outcome"]["status"] == oc.INCOMPLETE
    assert payload["outcome"]["reason"] == "still_computing"
    assert "stored indexes" in payload["note"]
    assert "Only one build runs at a time" not in payload["note"]


def test_the_wait_bound_is_five_seconds():
    assert server.STORED_INDEX_LOAD_WAIT_SECONDS == 5.0


def test_a_model_reader_during_the_load_is_told_it_is_queued_within_the_bound(
    make_state, slow_load, builds, monkeypatch
):
    _set_bound(monkeypatch, _BOUND)
    seen, _ = builds
    _, ctx = _loading(make_state)

    (model, payload), took = _timed(get_model_or_error(ctx, "ivy_coverage"))

    assert model is None
    _assert_queued_for_the_load(payload)
    assert payload["outcome"]["tool"] == "ivy_coverage"
    assert _BOUND * 0.8 <= took < _LATE, took
    assert seen["model"] == [], "the build ran before the stored-index load ended"


def test_a_load_that_ends_inside_the_window_answers_with_the_model(
    make_state, slow_load, builds, monkeypatch
):
    _set_bound(monkeypatch, _ROOMY_BOUND)
    seen, results = builds
    _, ctx = _loading(make_state)
    _release_after(slow_load, 0.2)

    (model, payload), took = _timed(get_model_or_error(ctx, "ivy_coverage"), 10.0)

    assert payload is None
    assert model is results["model"]
    assert seen["model"] == [slow_load.context]
    assert took < _ROOMY_BOUND, took


def test_a_build_that_fails_inside_the_window_answers_none_at_once(
    make_state, slow_load, monkeypatch
):
    _set_bound(monkeypatch, _ROOMY_BOUND)
    monkeypatch.setattr("ivy_lsp.mcp.server.build_mcp_model", lambda **_: None)
    state, _ = _loading(make_state)
    _release_after(slow_load, 0.2)

    model, took = _timed(state.get_model(), 10.0)

    assert model is None
    assert took < _ROOMY_BOUND / 2, took


def test_a_graph_reader_during_the_load_gets_none_within_the_bound(
    make_state, slow_load, builds, monkeypatch
):
    _set_bound(monkeypatch, _BOUND)
    seen, _ = builds
    state, _ = _loading(make_state)

    graph, took = _timed(state.get_req_graph())

    assert graph is None
    assert _BOUND * 0.8 <= took < _LATE, took
    assert seen["graph"] == []


def test_a_load_that_ends_inside_the_window_answers_with_the_graph(
    make_state, slow_load, builds, monkeypatch
):
    _set_bound(monkeypatch, _ROOMY_BOUND)
    seen, results = builds
    state, _ = _loading(make_state)
    _release_after(slow_load, 0.2)

    graph, took = _timed(state.get_req_graph(), 10.0)

    assert graph is results["graph"]
    assert seen["graph"] == [slow_load.context]
    assert took < _ROOMY_BOUND, took


def test_the_model_status_during_the_load_reads_queued_for_the_load(
    make_state, slow_load, builds
):
    state, _ = _loading(make_state)

    before_any_build = state.get_model_status()
    asyncio.run(state.get_model_or_none(timeout=0))  # a build now waits on the load
    with_a_build = state.get_model_status()

    for status in (before_any_build, with_a_build):
        assert status["state"] == "queued", status
        assert status["waiting_for"] == server.WAITING_FOR_STORED_INDEX_LOAD
        assert set(status) == {"state", "waiting_for", "waited_s"}
        assert isinstance(status["waited_s"], float)
        assert queued_waiting_for(status) == "the stored-index load"

    slow_load.release.set()
    _join_prewarm()
    asyncio.run(state._model_builder.wait_for_active())
    assert state.get_model_status() == {"state": "ready"}


def test_a_ready_model_reads_ready_during_the_load(make_state, slow_load):
    state = make_state()
    model = object()
    state.semantic_model = model
    state.prewarm()

    assert state.get_model_status() == {"state": "ready"}
    assert asyncio.run(state.get_model()) is model


async def _health_workspace_context(ctx: ToolContext) -> str:
    result = await create_mcp_app(ctx).call_tool("ivy_status", {"mode": "health"})
    return json.loads(extract_text(result))["workspace_context"]


def test_health_reads_the_load_in_progress_then_loaded(make_state, slow_load):
    _, ctx = _loading(make_state)

    during = asyncio.run(_health_workspace_context(ctx))
    slow_load.release.set()
    _join_prewarm()
    after = asyncio.run(_health_workspace_context(ctx))

    assert re.fullmatch(r"loading \(\d+\.\d s so far\)", during), during
    assert after == "loaded"


def test_health_reads_a_failed_load_and_a_load_never_started(make_state, slow_load):
    slow_load.error = RuntimeError("boom")
    _, ctx = _loading(make_state)
    slow_load.release.set()
    _join_prewarm()
    never = make_state().build_tool_context()

    assert (
        asyncio.run(_health_workspace_context(ctx))
        == "unavailable (RuntimeError: boom)"
    )
    assert asyncio.run(_health_workspace_context(never)) == "unavailable (not loaded)"


def test_health_reads_the_records_error_when_the_tool_context_holds_none(
    make_state, slow_load
):
    """A pre-warm thread that stops mid-load leaves only the record's error to read."""
    slow_load.error = SystemExit("stopped")
    _, ctx = _loading(make_state)
    slow_load.release.set()
    _join_prewarm()

    assert ctx.workspace_context_error is None
    assert asyncio.run(_health_workspace_context(ctx)) == (
        "unavailable (the pre-warm thread stopped before the stored-index load ended)"
    )


def _readback_tool(ctx: ToolContext):
    """Register ``ivy_readback`` on a mock MCP and return the tool function."""
    mcp = MagicMock()
    captured = []
    mcp.tool = lambda: lambda fn: captured.append(fn) or fn
    register_readback_tools(mcp, ctx)
    (tool_fn,) = captured
    return tool_fn


@pytest.mark.parametrize("protocol", [None, "quic"], ids=["inferred", "named"])
def test_a_readback_report_during_the_load_says_the_indexes_are_still_loading(
    make_state, slow_load, monkeypatch, protocol
):
    _set_bound(monkeypatch, _BOUND)
    _, ctx = _loading(make_state)

    result, took = _timed(_readback_tool(ctx)(mode="report", protocol=protocol))

    assert result["success"] is False
    assert result["outcome"]["status"] == oc.INCOMPLETE
    assert result["outcome"]["reason"] == "still_computing"
    assert "still loading" in result["message"]
    assert "ivy_index" not in result["message"]
    assert _BOUND * 0.8 <= took < _LATE, took


def test_a_readback_report_waits_for_a_load_that_ends_inside_the_window(
    tmp_path, make_state, slow_load, monkeypatch
):
    _set_bound(monkeypatch, _ROOMY_BOUND)
    index = SimpleNamespace(index_dir=str(tmp_path / "quic-index"))
    slow_load.context.protocol_indexes = {"quic": index}
    _, ctx = _loading(make_state)
    _release_after(slow_load, 0.2)

    result, took = _timed(_readback_tool(ctx)(mode="report"), 10.0)

    assert "pairs" in result, result
    assert took < _ROOMY_BOUND, took


def test_without_a_load_a_build_that_lands_inside_the_bound_answers_the_starter(
    make_state, builds
):
    seen, results = builds
    model = object()
    default = ToolContext(root="/w", staging_dir=None)

    async def _get_model_or_none(timeout: float = 5.0):
        return model

    default.get_model_or_none = _get_model_or_none
    assert default.get_stored_index_load() == {"state": "not_started"}
    assert asyncio.run(get_model_or_error(default, "ivy_coverage")) == (model, None)

    no_prewarm = make_state().build_tool_context()
    built, payload = asyncio.run(get_model_or_error(no_prewarm, "ivy_coverage"))
    assert payload is None
    assert built is results["model"]
    assert seen["model"] == [None]


def test_concurrent_readers_during_the_load_do_not_block_each_other(
    make_state, slow_load, builds, monkeypatch
):
    _set_bound(monkeypatch, _BOUND)
    _, ctx = _loading(make_state)

    async def _both():
        return await asyncio.gather(
            get_model_or_error(ctx, "ivy_coverage"),
            get_model_or_error(ctx, "ivy_model_info"),
        )

    answers, took = _timed(_both())

    for model, payload in answers:
        assert model is None
        _assert_queued_for_the_load(payload)
    # Run one after the other, the two waits would take at least _LATE.
    assert took < _LATE, took


_TOOLS_LOGGER = "ivy_lsp.mcp.tools"


async def _coverage_diff(ctx: ToolContext) -> dict:
    result = await create_mcp_app(ctx).call_tool("ivy_coverage", {"mode": "diff"})
    return json.loads(extract_text(result))


def _routes(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _TOOLS_LOGGER and "[TOOL-ROUTE]" in r.getMessage()
    ]


def _assert_ran_locally(caplog) -> None:
    routes = _routes(caplog)
    assert len(routes) == 1, routes
    assert routes[0].startswith("[TOOL-ROUTE] ivy_coverage -> local "), routes


def test_a_coverage_diff_during_the_load_is_told_it_is_queued_not_that_no_baseline_exists(
    make_state, slow_load, builds, monkeypatch, caplog
):
    _set_bound(monkeypatch, _BOUND)
    caplog.set_level(logging.DEBUG, logger=_TOOLS_LOGGER)
    _, ctx = _loading(make_state)

    payload, took = _timed(_coverage_diff(ctx))

    _assert_ran_locally(caplog)
    _assert_queued_for_the_load(payload)
    assert payload["outcome"]["tool"] == "ivy_coverage"
    assert _BOUND * 0.8 <= took < _LATE, took


def test_a_coverage_diff_queued_behind_another_build_is_told_so_not_that_no_baseline_exists(
    tmp_path, caplog
):
    caplog.set_level(logging.DEBUG, logger=_TOOLS_LOGGER)
    ctx = ToolContext(root=str(tmp_path), staging_dir=None)
    ctx.get_model_status = lambda: {
        "state": "queued",
        "behind": "index",
        "waited_s": 1.0,
    }
    ctx.get_model_or_none = AsyncMock(return_value=None)

    payload, _ = _timed(_coverage_diff(ctx))

    _assert_ran_locally(caplog)
    assert payload["success"] is False
    assert "No coverage baseline cached" not in payload["message"]
    assert payload["message"] == (
        "Semantic model build is queued, waiting for the index build"
    )
    assert "Only one build runs at a time" in payload["note"]
    assert payload["outcome"]["status"] == oc.INCOMPLETE
    assert payload["outcome"]["reason"] == "still_computing"
    assert payload["outcome"]["tool"] == "ivy_coverage"
    # A build queued behind another is refused at once, never waited on.
    ctx.get_model_or_none.assert_not_awaited()


# --- An index build that finishes during the load is loaded when the load ends ------------

_ANALYSIS_LOGGER = "ivy_lsp.mcp.tools.analysis"
_RELOADS = "loading the stored indexes again"  # the pre-warm, once per owed reload
_OWED = "Stored indexes are still loading"  # _on_complete, when it owed the reload
_REBUILT_INDEX_LOADED = "Loaded offline index for: quic"


class _RebuiltContext(_FakeContext):
    """The stored index as an index build rewrote it."""


@pytest.fixture
def index_builds(monkeypatch):
    """Make ``ivy_index``'s builds run their ``on_complete`` and return at once."""
    ran: list[str] = []
    summary = {"protocol": "quic", "status": "empty", "files": 0, "files_available": 0}

    def _build_protocol(self, protocol_dir, *, on_complete=None):
        ran.append("build")
        if on_complete is not None:
            on_complete()
        return dict(summary)

    def _build_all(self, *, on_complete=None):
        return [_build_protocol(self, None, on_complete=on_complete)]

    monkeypatch.setattr(IndexBuilder, "build_protocol", _build_protocol)
    monkeypatch.setattr(IndexBuilder, "build_all", _build_all)
    return ran


def _ivy_index(ctx: ToolContext) -> dict:
    """Call the registered ``ivy_index`` tool for every protocol; return its payload."""

    async def _call() -> dict:
        result = await create_mcp_app(ctx).call_tool("ivy_index", {"protocol": "all"})
        return json.loads(extract_text(result))

    return asyncio.run(_call())


def test_an_index_build_that_finishes_during_the_load_is_loaded_when_it_ends(
    make_state, slow_load, index_builds, caplog
):
    first, rebuilt = _FakeContext(), _RebuiltContext()
    slow_load.contexts = [first, rebuilt]
    state, ctx = _loading(make_state)
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        with caplog.at_level(logging.INFO, logger=_ANALYSIS_LOGGER):
            data = _ivy_index(ctx)
            assert index_builds == ["build"], data
            slow_load.release.set()
            _join_prewarm()

    assert slow_load.calls == 2, "the index build's reload was skipped"
    assert state.workspace_context is rebuilt
    assert ctx.workspace_context is rebuilt
    assert state.stored_index_load.snapshot() == {"state": "loaded"}
    owed = _logged(caplog, _OWED)
    assert len(owed) == 1 and owed[0].startswith("[MCP-INDEX] "), owed
    reloads = _logged(caplog, _RELOADS)
    assert len(reloads) == 1 and reloads[0].startswith("[MCP-INDEX] "), reloads
    assert "[INDEX-" not in reloads[0] and "[MCP-PREWARM-" not in reloads[0]
    assert len(_logged(caplog, _REBUILT_INDEX_LOADED)) == 1
    assert not _logged(caplog, "Reloaded WorkspaceContext after index build")
    assert len(_logged(caplog, "Invalidated model caches after index rebuild")) == 1


def test_a_model_build_waiting_on_the_load_while_a_reload_is_owed_lands_on_the_rebuilt_index(
    make_state, slow_load, index_builds, builds, caplog
):
    seen, results = builds
    first, rebuilt = _FakeContext(), _RebuiltContext()
    slow_load.contexts = [first, rebuilt]
    state, ctx = _loading(make_state)
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        _ivy_index(ctx)
        # The build takes the build lock the index build released, then waits on the load.
        assert asyncio.run(state.get_model_or_none(timeout=0)) is None
        _wait_for(lambda: _logged(caplog, _WAIT_STARTS))
        assert parser_session.build_lock_holder()[0] == "semantic_model"
        slow_load.release.set()
        asyncio.run(state._model_builder.wait_for_active())

    assert slow_load.calls == 2
    assert seen["model"] == [rebuilt]
    assert state.semantic_model is results["model"], "the waiting build was superseded"
    assert not _logged(caplog, "superseded")


def test_an_owed_reload_drops_the_file_caches_and_keeps_the_builders(
    tmp_path, make_state, slow_load, index_builds
):
    slow_load.contexts = [_FakeContext(), _RebuiltContext()]
    proto = tmp_path / "protocol-testing" / "quic"
    proto.mkdir(parents=True)
    (proto / "quic_types.ivy").write_text("#lang ivy1.7\n")
    state, ctx = _loading(make_state)
    _ivy_index(ctx)
    # A tool call during the load fills the file caches again after the index build.
    before = list(state.find_ivy_files_cached(str(tmp_path)))
    assert "quic_new" not in state.get_basename_cache()
    model, graph = object(), object()
    state.semantic_model = model
    state._graph_builder.value = graph
    (proto / "quic_new.ivy").write_text("#lang ivy1.7\n")

    slow_load.release.set()
    _join_prewarm()

    after = state.find_ivy_files_cached(str(tmp_path))
    assert len(after) == len(before) + 1, (before, after)
    assert any(path.endswith("quic_new.ivy") for path in after), after
    assert "quic_new" in state.get_basename_cache()
    assert state.semantic_model is model
    assert state._graph_builder.value is graph


@pytest.mark.parametrize("load", ["never_started", "ended"])
def test_outside_the_load_on_complete_reloads_the_tool_contexts_copy_as_before(
    make_state, slow_load, index_builds, caplog, load
):
    first, rebuilt = _FakeContext(), _RebuiltContext()
    state = make_state()
    ctx = state.build_tool_context()
    slow_load.release.set()
    if load == "ended":
        slow_load.contexts = [first, rebuilt]
        state.prewarm(tool_context=ctx)
        _join_prewarm()
        assert ctx.workspace_context is first
    else:
        slow_load.contexts = [rebuilt]
        ctx.workspace_context = first
    loads_before = slow_load.calls
    assert ctx.owe_stored_index_reload() is False

    with caplog.at_level(logging.INFO, logger=_ANALYSIS_LOGGER):
        _ivy_index(ctx)

    assert slow_load.calls == loads_before + 1
    assert ctx.workspace_context is rebuilt
    assert len(_logged(caplog, "Reloaded WorkspaceContext after index build")) == 1
    assert len(_logged(caplog, "Invalidated model caches after index rebuild")) == 1
    assert not _logged(caplog, _OWED)


def test_the_owe_call_returns_false_outside_a_load_and_by_default(
    make_state, slow_load
):
    assert ToolContext(root="/w", staging_dir=None).owe_stored_index_reload() is False
    state = make_state()
    ctx = state.build_tool_context()
    assert ctx.owe_stored_index_reload() is False
    slow_load.release.set()
    state.prewarm(tool_context=ctx)
    _join_prewarm()
    assert ctx.owe_stored_index_reload() is False
    assert slow_load.calls == 1


def test_a_reload_owed_during_the_reload_makes_one_more_load(
    make_state, slow_load, index_builds, caplog
):
    first, second, third = _FakeContext(), _RebuiltContext(), _RebuiltContext()
    slow_load.contexts = [first, second, third]
    owed_during_the_reload: list[bool] = []
    state, ctx = _loading(make_state)
    slow_load.on_load = lambda: (
        owed_during_the_reload.append(ctx.owe_stored_index_reload())
        if slow_load.calls == 2
        else None
    )
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        _ivy_index(ctx)
        slow_load.release.set()
        _join_prewarm()

    assert owed_during_the_reload == [True]
    assert slow_load.calls == 3
    assert state.workspace_context is third and ctx.workspace_context is third
    assert len(_logged(caplog, _RELOADS)) == 2
    assert len(_logged(caplog, _REBUILT_INDEX_LOADED)) == 1


def test_a_failed_reload_ends_the_record_failed_with_its_error(
    make_state, slow_load, index_builds
):
    slow_load.contexts = [_FakeContext(), RuntimeError("torn index")]
    state, ctx = _loading(make_state)
    _ivy_index(ctx)
    slow_load.release.set()
    _join_prewarm()

    assert slow_load.calls == 2
    assert state.stored_index_load.snapshot() == {
        "state": "failed",
        "error": "RuntimeError: torn index",
    }
    assert ctx.workspace_context_error == "RuntimeError: torn index"
    assert state.workspace_context is None and ctx.workspace_context is None


def test_a_failed_first_load_with_a_reload_owed_loads_again(
    make_state, slow_load, index_builds, caplog
):
    """The first load reads while the index build rewrites the files, and fails on it."""
    rebuilt = _RebuiltContext()
    slow_load.contexts = [RuntimeError("half-written index"), rebuilt]
    state, ctx = _loading(make_state)
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        _ivy_index(ctx)
        slow_load.release.set()
        _join_prewarm()

    assert slow_load.calls == 2, "the owed reload was dropped by the failed load"
    assert state.stored_index_load.snapshot() == {"state": "loaded"}
    assert state.workspace_context is rebuilt and ctx.workspace_context is rebuilt
    assert ctx.workspace_context_error is None
    assert len(_logged(caplog, _RELOADS)) == 1
    assert len(_logged(caplog, _REBUILT_INDEX_LOADED)) == 1


class _RefusingToolContext(ToolContext):
    """A tool context that refuses to hold a loaded workspace context."""

    def __setattr__(self, name, value):
        if name == "workspace_context" and value is not None:
            raise RuntimeError("the tool context refused the context")
        super().__setattr__(name, value)


@pytest.mark.parametrize("owed", [False, True], ids=["first_load", "owed_reload"])
def test_a_raise_as_the_load_ends_fails_the_record_and_the_pre_warm_goes_on(
    tmp_path, make_state, slow_load, caplog, owed
):
    """Handing the context to its holders is part of the load: a raise there fails it."""
    state = make_state()
    ctx = _RefusingToolContext(root=str(tmp_path), staging_dir=None)
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        state.prewarm(tool_context=ctx)
        if owed:
            assert state.stored_index_load.owe_reload() is True
        slow_load.release.set()
        _join_prewarm()

    error = "RuntimeError: the tool context refused the context"
    assert slow_load.calls == (2 if owed else 1)
    assert state.stored_index_load.snapshot() == {"state": "failed", "error": error}
    assert ctx.workspace_context_error == error
    assert ctx.workspace_context is None
    assert not _logged(caplog, _REBUILT_INDEX_LOADED)
    tokens = _logged(caplog, "[MCP-PREWARM-")
    assert len(tokens) == 1 and tokens[0].startswith("[MCP-PREWARM-SKIPPED]"), tokens


def test_the_record_owes_a_reload_only_while_it_reads_loading():
    record = server.StoredIndexLoad()
    published: list[str] = []
    assert record.owe_reload() is False

    record.mark_loading()
    assert record.owe_reload() is True
    assert record.owe_reload() is True
    assert not record.mark_loaded_unless_reload_owed(lambda: published.append("1st"))
    assert published == [] and record.is_loading() and not record.ended.is_set()
    assert record.mark_loaded_unless_reload_owed(lambda: published.append("2nd"))
    assert published == ["2nd"]
    assert record.snapshot() == {"state": "loaded"} and record.ended.is_set()
    assert record.owe_reload() is False

    record.mark_loading()
    assert record.owe_reload() is True
    record.mark_failed("boom")
    assert record.owe_reload() is False
    record.mark_loading()
    assert record.mark_loaded_unless_reload_owed(lambda: None), "a stale owe survived"

    record.mark_loading()
    assert record.owe_reload() is True
    assert not record.mark_failed_unless_reload_owed("half-written")
    assert record.is_loading() and not record.ended.is_set()
    assert record.mark_failed_unless_reload_owed("boom")
    assert record.snapshot() == {"state": "failed", "error": "boom"}
    assert record.owe_reload() is False


def test_a_reload_owed_while_the_load_ends_is_refused_not_lost():
    """An owe racing the end step either is seen by it or reads the load ended."""
    record = server.StoredIndexLoad()
    record.mark_loading()
    answers: list[bool] = []
    about_to_owe = threading.Event()

    def _race() -> None:
        about_to_owe.set()
        answers.append(record.owe_reload())

    racer = threading.Thread(target=_race)

    def _publish() -> None:
        racer.start()
        assert about_to_owe.wait(5), "the racer never started"
        # The racer is at its owe_reload call: an end step that does not exclude it
        # lets it owe a reload well inside this window.
        racer.join(0.2)

    assert record.mark_loaded_unless_reload_owed(_publish)
    racer.join(5)
    assert not racer.is_alive(), "the racer never finished"
    assert answers == [False], "a reload was owed after the end step looked"
    assert record.snapshot() == {"state": "loaded"}


def test_the_wait_returns_the_state_the_load_ended_in():
    record = server.StoredIndexLoad()
    assert record.wait_until_not_loading() == "not_started"
    record.mark_loading()
    timer = threading.Timer(0.05, record.mark_failed, args=("boom",))
    timer.start()
    assert record.wait_until_not_loading() == "failed"
    timer.join()


class _LoadingAgainOnceWaited(server.StoredIndexLoad):
    """A record that reads loading again as soon as a wait on it returns."""

    waited = False

    def wait_until_not_loading(self):
        ended = super().wait_until_not_loading()
        self.waited = True
        return ended

    def snapshot(self) -> dict:
        if self.waited:
            return {"state": self.LOADING, "seconds": 0.0}
        return super().snapshot()


def test_the_wait_end_line_names_the_state_the_load_ended_in(
    make_state, slow_load, builds, caplog
):
    state = make_state()
    state.stored_index_load = _LoadingAgainOnceWaited()
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        state.prewarm()
        assert asyncio.run(state.get_model_or_none(timeout=0)) is None
        _wait_for(lambda: _logged(caplog, _WAIT_STARTS))
        slow_load.release.set()
        asyncio.run(state._model_builder.wait_for_active())

    ended = _logged(caplog, _WAIT_ENDS)
    assert len(ended) == 1 and ended[0].endswith("which loaded"), ended
