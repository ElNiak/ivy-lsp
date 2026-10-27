"""A lazy build's timeout is a *reporting deadline*, not a kill (engine-landing ticket 18).

At the deadline a caller is told "not ready" and the build runs on: ``_building`` stays true until
the build thread exits, the late result is stored, and nothing overlaps it. The builder owns the
build thread, so a result never travels through the caller's event loop -- which the pre-warm closes
right after its stage returns.

Every test builds with stub synchronous functions gated on ``threading.Event`` and sub-second
budgets. The config floor of 30 s does not apply here: the tests set a builder's ``_timeout``
directly, or construct ``LazyAsyncBuilder`` themselves.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from _silent_handlers import find_silent_broad_handlers

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp.server import McpServerState

pytestmark = pytest.mark.unit

_BUDGET = 0.2
_SERVER_LOGGER = "ivy_lsp.mcp.server"

_KINDS = {
    "model": {
        "subject": "SemanticModel",
        "token": "MODEL",
        "build_attr": "_build_model",
        "builder_attr": "_model_builder",
        "get": "get_model",
        "thread": "semantic_model-build",
        "late_tail": "stored in memory and on disk",
    },
    "graph": {
        "subject": "RequirementGraph",
        "token": "GRAPH",
        "build_attr": "_build_requirement_graph",
        "builder_attr": "_graph_builder",
        "get": "get_req_graph",
        "thread": "requirement_graph-build",
        "late_tail": "stored in memory",
    },
}


class GatedBuild:
    """A synchronous build stub that blocks until ``release`` is set.

    The first call blocks and then returns ``result`` / raises ``exc``; a later call returns a
    fresh object at once, so a test can tell a second build from the first.
    """

    def __init__(self, result=None, exc: Exception | None = None) -> None:
        self.result = result
        self.exc = exc
        self.calls = 0
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self):
        self.calls += 1
        if self.calls > 1:
            return object()
        self.started.set()
        assert self.release.wait(30), "the test never released the build"
        if self.exc is not None:
            raise self.exc
        return self.result


# Threads started while a test runs. A build leaked by another module in the same xdist worker
# is neither joined here nor allowed to add log records to an assertion.
_STARTED: list[threading.Thread] = []


@pytest.fixture(autouse=True)
def _track_started_threads(monkeypatch):
    _STARTED.clear()
    original = threading.Thread.start

    def _start(self):
        _STARTED.append(self)
        return original(self)

    monkeypatch.setattr(threading.Thread, "start", _start)
    yield
    _STARTED.clear()


def _join_builder_threads() -> None:
    for thread in list(_STARTED):
        if thread.name.endswith(("-build", "-deadline")):
            thread.join(timeout=10)
            assert not thread.is_alive(), f"{thread.name} did not exit"


def _wait_for(predicate, timeout: float = 5.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached in time")


@pytest.fixture
def make_state(tmp_path, monkeypatch):
    """Build a ``McpServerState`` with the pre-warm off and both budgets set to ``_BUDGET``."""
    states: list[McpServerState] = []

    def _make(budget: float | None = _BUDGET) -> McpServerState:
        monkeypatch.setenv("IVY_LSP_PREWARM_MODEL", "0")
        monkeypatch.setenv("IVY_LSP_PREWARM_GRAPH", "0")
        reset_config()
        state = McpServerState(root=str(tmp_path))
        if budget is not None:
            state._model_builder._timeout = budget
            state._graph_builder._timeout = budget
        states.append(state)
        return state

    yield _make

    _join_builder_threads()
    for state in states:
        state._tool_executor.shutdown(wait=False)
    reset_config()


@pytest.fixture(autouse=True)
def _capture_info(caplog):
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.INFO, logger=_SERVER_LOGGER)


def _server_records(caplog) -> list[logging.LogRecord]:
    own = {t.ident for t in _STARTED} | {threading.get_ident()}
    return [r for r in caplog.records if r.name == _SERVER_LOGGER and r.thread in own]


def _token_records(caplog, token: str) -> list[logging.LogRecord]:
    return [r for r in _server_records(caplog) if r.getMessage().startswith(token)]


def _install(state: McpServerState, kind: str, build) -> None:
    setattr(state, _KINDS[kind]["build_attr"], build)


def _builder(state: McpServerState, kind: str):
    return getattr(state, _KINDS[kind]["builder_attr"])


def _get(state: McpServerState, kind: str):
    return asyncio.run(getattr(state, _KINDS[kind]["get"])())


# --- 1. past the deadline: None, still building, the result is stored ---------------------


def test_past_the_deadline_get_returns_none_and_the_late_result_is_stored():
    from ivy_lsp.infra.utils.lazy_builder import LazyAsyncBuilder

    build = GatedBuild(result="model")
    builder = LazyAsyncBuilder(
        build, timeout=_BUDGET, retry_cooldown=0.0, name="semantic_model"
    )

    assert asyncio.run(builder.get()) is None
    assert builder._building is True
    assert builder.get_status() == {"state": "building"}
    assert builder._last_failure == 0.0 and builder._last_error is None

    build.release.set()
    _join_builder_threads()
    assert builder.value == "model"
    assert builder._building is False


# --- 2. no overlap ---------------------------------------------------------------------


def test_a_second_get_during_a_timed_out_build_starts_nothing():
    from ivy_lsp.infra.utils.lazy_builder import LazyAsyncBuilder

    build = GatedBuild(result="model")
    builder = LazyAsyncBuilder(
        build, timeout=_BUDGET, retry_cooldown=0.0, name="semantic_model"
    )

    assert asyncio.run(builder.get()) is None
    assert asyncio.run(builder.get()) is None
    assert asyncio.run(builder.get_or_wait(0.1)) is None

    assert build.calls == 1
    build.release.set()
    _join_builder_threads()
    assert build.calls == 1
    assert builder.value == "model"


# --- 3. the graph builder carries the timeout ----------------------------------------


def test_both_builders_carry_the_configured_build_timeout(make_state, monkeypatch):
    monkeypatch.setenv("IVY_LSP_MODEL_BUILD_TIMEOUT", "45")
    state = make_state(budget=None)

    assert state._model_builder._timeout == 45.0
    assert state._graph_builder._timeout == 45.0


@pytest.mark.parametrize("kind", ["model", "graph"])
def test_state_builders_share_the_deadline_semantics(make_state, kind):
    state = make_state()
    build = GatedBuild(result=object())
    _install(state, kind, build)

    assert _get(state, kind) is None
    builder = _builder(state, kind)
    assert builder._building is True
    assert builder._last_failure == 0.0 and builder._last_error is None
    assert builder.get_status() == {"state": "building"}
    assert _get(state, kind) is None
    assert build.calls == 1

    build.release.set()
    _join_builder_threads()
    assert builder.value is build.result


# --- 4. DEADLINE / LATE / FAILED lines, exactly as the vocabulary says -----------------


@pytest.mark.parametrize("kind", ["model", "graph"])
def test_late_landing_logs_deadline_then_late_then_ready(make_state, caplog, kind):
    """DEADLINE, LATE and READY, in that order, with the configured budget rendered."""
    spec = _KINDS[kind]
    state = make_state(budget=_BUDGET)
    build = GatedBuild(result=object())
    _install(state, kind, build)

    assert _get(state, kind) is None
    build.release.set()
    _join_builder_threads()

    token = spec["token"]
    lines = [
        (r.levelno, r.getMessage())
        for r in _server_records(caplog)
        if r.getMessage().startswith("[INDEX-")
    ]
    assert len(lines) == 3, lines
    assert lines[0] == (
        logging.WARNING,
        f"[INDEX-{token}-DEADLINE] {spec['subject']} build passed its 0.2 s "
        "reporting deadline; still running",
    )
    level, message = lines[1]
    assert level == logging.WARNING
    assert re.fullmatch(
        rf"\[INDEX-{token}-LATE\] {spec['subject']} build landed at \d+ s "
        rf"\(\d+ s past deadline\); {spec['late_tail']}",
        message,
    ), message
    assert lines[2] == (
        logging.INFO,
        f"[INDEX-{token}-READY] {spec['subject']} build landed",
    )


@pytest.mark.parametrize("kind", ["model", "graph"])
def test_the_deadline_is_logged_once_even_with_no_waiter(make_state, caplog, kind):
    """The build owns the DEADLINE line: a caller that returned at once still gets one."""
    spec = _KINDS[kind]
    state = make_state(budget=_BUDGET)
    build = GatedBuild(result=object())
    _install(state, kind, build)

    assert asyncio.run(_builder(state, kind).get_or_wait(0.0)) is None
    _wait_for(lambda: bool(_token_records(caplog, f"[INDEX-{spec['token']}-DEADLINE]")))
    time.sleep(_BUDGET * 3)
    assert len(_token_records(caplog, f"[INDEX-{spec['token']}-DEADLINE]")) == 1
    assert _builder(state, kind)._last_error is None

    build.release.set()
    _join_builder_threads()
    assert len(_token_records(caplog, f"[INDEX-{spec['token']}-DEADLINE]")) == 1


@pytest.mark.parametrize("kind", ["model", "graph"])
def test_a_build_that_raises_logs_failed_with_the_traceback(make_state, caplog, kind):
    spec = _KINDS[kind]
    state = make_state(budget=5.0)
    build = GatedBuild(exc=RuntimeError("boom"))
    build.release.set()
    _install(state, kind, build)

    assert _get(state, kind) is None
    _join_builder_threads()

    failed = _token_records(caplog, f"[INDEX-{spec['token']}-FAILED]")
    assert len(failed) == 1
    assert failed[0].levelno == logging.ERROR
    assert failed[0].getMessage() == (
        f"[INDEX-{spec['token']}-FAILED] {spec['subject']} build raised: boom"
    )
    assert failed[0].exc_info is not None
    assert _builder(state, kind)._last_error == "boom"
    assert not _token_records(caplog, f"[INDEX-{spec['token']}-DEADLINE]")


@pytest.mark.parametrize("kind", ["model", "graph"])
def test_a_build_that_returns_none_logs_failed(make_state, caplog, kind):
    spec = _KINDS[kind]
    state = make_state(budget=5.0)
    build = GatedBuild(result=None)
    build.release.set()
    _install(state, kind, build)

    assert _get(state, kind) is None
    _join_builder_threads()

    failed = _token_records(caplog, f"[INDEX-{spec['token']}-FAILED]")
    assert len(failed) == 1
    assert failed[0].levelno == logging.WARNING
    assert failed[0].getMessage() == (
        f"[INDEX-{spec['token']}-FAILED] {spec['subject']} build finished with None"
    )
    assert (
        _builder(state, kind)._last_error
        == "Build returned None (missing dependencies?)"
    )


# --- 5. the late store survives the caller's closed loop ------------------------------


@pytest.mark.parametrize("kind", ["model", "graph"])
def test_the_late_store_survives_the_callers_closed_loop(make_state, caplog, kind):
    spec = _KINDS[kind]
    state = make_state(budget=_BUDGET)
    build = GatedBuild(result=object())
    _install(state, kind, build)

    loop = asyncio.new_event_loop()
    try:
        assert loop.run_until_complete(getattr(state, spec["get"])()) is None
    finally:
        loop.close()

    build.release.set()
    _join_builder_threads()

    assert _builder(state, kind).value is build.result
    token = spec["token"]
    order = [
        m
        for m in (r.getMessage() for r in _server_records(caplog))
        if m.startswith((f"[INDEX-{token}-LATE]", f"[INDEX-{token}-READY]"))
    ]
    assert [m.split("]")[0] + "]" for m in order] == [
        f"[INDEX-{token}-LATE]",
        f"[INDEX-{token}-READY]",
    ]
    noisy = [
        r
        for r in caplog.records
        if r.levelno >= logging.ERROR
        and r.name.split(".")[0] in ("asyncio", "concurrent")
    ]
    assert noisy == []


# --- 6. superseded by invalidate() -----------------------------------------------------


@pytest.mark.parametrize("outcome", ["value", "none", "raise"])
@pytest.mark.parametrize("kind", ["model", "graph"])
def test_a_superseded_build_changes_no_state_and_logs_one_warning(
    make_state, caplog, kind, outcome
):
    spec = _KINDS[kind]
    state = make_state(budget=5.0)
    build = GatedBuild(
        result=object() if outcome == "value" else None,
        exc=RuntimeError("stale boom") if outcome == "raise" else None,
    )
    _install(state, kind, build)
    builder = _builder(state, kind)

    assert asyncio.run(builder.get_or_wait(0.0)) is None
    assert build.started.wait(5)

    builder.invalidate()
    assert builder._building is True
    assert _get(state, kind) is None
    assert build.calls == 1

    build.release.set()
    _wait_for(lambda: builder._building is False)
    _join_builder_threads()

    assert builder.value is None
    assert builder._last_failure == 0.0
    assert builder._last_error is None
    assert builder._permanent_failed is False

    superseded = [
        r
        for r in _server_records(caplog)
        if "superseded by invalidate()" in r.getMessage()
    ]
    assert len(superseded) == 1
    assert superseded[0].levelno == logging.WARNING
    message = superseded[0].getMessage()
    assert re.fullmatch(
        rf"{spec['subject']} build superseded by invalidate\(\); its landing at \d+ s "
        r"was discarded \(not stored in memory( or on disk)?\)",
        message,
    ), message
    assert "[" not in message
    assert not [
        r
        for r in _server_records(caplog)
        if re.match(rf"\[INDEX-{spec['token']}-(LATE|READY|FAILED)\]", r.getMessage())
    ]

    assert _get(state, kind) is not None
    assert build.calls == 2


def test_the_model_disk_write_follows_the_generation(make_state, monkeypatch, caplog):
    """``_write_protocol_models`` writes for a current build -- late included -- not a superseded one."""
    writes: list[object] = []
    monkeypatch.setattr(
        "ivy_lsp.mcp.server.write_protocol_models",
        lambda **kwargs: writes.append(kwargs["models"]),
    )

    state = make_state(budget=_BUDGET)
    model = object()
    gate = threading.Event()
    seen = {"calls": 0}

    def _build():
        seen["calls"] += 1
        assert gate.wait(30)
        state._write_protocol_models(model)
        return model

    state._build_model = _build

    # A late but current build still writes to disk.
    assert asyncio.run(state.get_model()) is None
    gate.set()
    _join_builder_threads()
    assert writes == [model]
    assert state._model_builder.value is model

    # A build superseded before its write writes nothing and logs once.
    writes.clear()
    caplog.clear()
    gate.clear()
    state._model_builder.invalidate()
    assert asyncio.run(state.get_model_or_none(0.0)) is None
    _wait_for(lambda: seen["calls"] == 2)
    state._model_builder.invalidate()
    gate.set()
    _wait_for(lambda: state._model_builder._building is False)
    _join_builder_threads()

    assert writes == []
    unwritten = [
        r
        for r in _server_records(caplog)
        if r.getMessage()
        == "SemanticModel build superseded by invalidate(); not written to .ivy-index"
    ]
    assert len(unwritten) == 1
    assert unwritten[0].levelno == logging.WARNING


# --- 8. get_or_wait starts the build itself -------------------------------------------


def test_get_or_wait_starts_a_build_without_ensure_future(monkeypatch):
    from ivy_lsp.infra.utils.lazy_builder import LazyAsyncBuilder

    def _forbidden(*args, **kwargs):
        raise AssertionError("get_or_wait must not schedule get() as a task")

    monkeypatch.setattr(asyncio, "ensure_future", _forbidden)

    build = GatedBuild(result="model")
    builder = LazyAsyncBuilder(
        build, timeout=_BUDGET, retry_cooldown=0.0, name="semantic_model"
    )

    assert asyncio.run(builder.get_or_wait(0.1)) is None
    assert build.started.wait(5)
    assert builder._building is True

    build.release.set()
    _join_builder_threads()
    assert builder.value == "model"
    assert build.calls == 1


# --- the visualization proxy waits for the graph build it starts ---------------------------


def test_the_viz_proxy_builds_the_graph_on_a_cold_builder(make_state):
    state = make_state(budget=5.0)
    graph = object()
    build = GatedBuild(result=graph)
    state._build_requirement_graph = build

    # Release only after the proxy call has started the build, so the build cannot land
    # before the proxy looks: the proxy must wait for it, not merely find a landed value.
    def _release_later():
        assert build.started.wait(10)
        time.sleep(0.2)
        build.release.set()

    releaser = threading.Thread(target=_release_later)
    releaser.start()
    try:
        proxy = asyncio.run(state.make_viz_server_proxy())
    finally:
        build.release.set()
        releaser.join(timeout=10)

    assert proxy.indexer.requirement_graph is graph
    assert build.calls == 1


def test_the_viz_proxy_that_finds_a_build_another_caller_started_answers_at_once(
    make_state,
):
    """It reads the graph's status first, as a tool's own graph read does; the build runs on."""
    state = make_state(budget=5.0)
    graph = object()
    build = GatedBuild(result=graph)
    state._build_requirement_graph = build
    assert asyncio.run(state._graph_builder.get_or_wait(0.0)) is None
    assert build.started.wait(5)

    started = time.monotonic()
    try:
        proxy = asyncio.run(state.make_viz_server_proxy())
        took = time.monotonic() - started
    finally:
        build.release.set()
    _join_builder_threads()

    assert proxy.indexer.requirement_graph is None
    assert took < 0.2, took
    assert state._graph_builder.value is graph
    assert build.calls == 1


# --- a superseded graph build does not feed the live semantic model -------------------


def _graph_stub():
    return SimpleNamespace(
        requirements={"r": object()}, actions={}, state_vars={}, properties={}, edges=[]
    )


def test_a_superseded_graph_build_is_not_merged_into_the_semantic_model(
    make_state, caplog
):
    state = make_state(budget=5.0)
    state.semantic_model = MagicMock()
    gate = threading.Event()
    started = threading.Event()

    def _build():
        started.set()
        assert gate.wait(30)
        state._populate_semantic_model_from_graph(_graph_stub())
        return _graph_stub()

    state._build_requirement_graph = _build
    assert asyncio.run(state._graph_builder.get_or_wait(0.0)) is None
    assert started.wait(5)
    state._graph_builder.invalidate()
    gate.set()
    _wait_for(lambda: state._graph_builder._building is False)
    _join_builder_threads()

    state.semantic_model.add_node.assert_not_called()
    warned = [
        r
        for r in _server_records(caplog)
        if r.getMessage() == "RequirementGraph build superseded by invalidate(); "
        "not merged into the SemanticModel"
    ]
    assert len(warned) == 1 and warned[0].levelno == logging.WARNING


def test_a_current_graph_build_is_merged_into_the_semantic_model(make_state):
    state = make_state(budget=5.0)
    state.semantic_model = MagicMock()

    def _build():
        graph = _graph_stub()
        state._populate_semantic_model_from_graph(graph)
        return graph

    state._build_requirement_graph = _build

    assert asyncio.run(state.get_req_graph()) is not None
    _join_builder_threads()
    assert state.semantic_model.add_node.call_count == 1


# --- 9. ticket 16 ruling 1 -------------------------------------------------------------


def test_lazy_builder_has_no_silent_broad_handlers():
    path = os.path.join(
        os.path.dirname(__file__), "..", "ivy_lsp", "infra", "utils", "lazy_builder.py"
    )

    assert find_silent_broad_handlers(path) == []
