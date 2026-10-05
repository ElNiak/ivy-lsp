"""One build at a time: ``LazyAsyncBuilder`` builds queue on the process-wide build lock.

Engine-landing ticket 26 (map #9's 32 ruling 3, read through 68 Q1, Q2, Q7 and Q8). A builder given
the build-lock gate marks itself busy at once but has no clock and no generation until its thread
acquires the lock: meanwhile ``get_status()`` reads ``queued``, naming the build it waits behind.
At acquisition the build stamps its generation, starts its reporting-deadline clock and logs one
plain INFO line naming the holder it waited behind, the wait, and the budget whose clock starts now.

Every test here uses the real process-wide gate. The autouse ``_build_lock_is_free`` fixture fails a
test fast -- instead of hanging it -- when a build leaked by another test still holds the lock, and
fails the test that leaks one.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from _silent_handlers import find_silent_broad_handlers

from ivy_lsp.core.parsing import parser_session
from ivy_lsp.mcp import outcome as oc
from tests.test_lazy_builder_deadline import _STARTED as _DEADLINE_STARTED
from tests.test_lazy_builder_deadline import (
    GatedBuild,
    _capture_info,
    _join_builder_threads,
)
from tests.test_lazy_builder_deadline import (
    _track_started_threads as _track_deadline_threads,
)
from tests.test_lazy_builder_deadline import _wait_for, make_state
from tests.test_mcp_prewarm_sentinels import _assert_invariants, _run_prewarm
from tests.test_mcp_prewarm_sentinels import (
    _track_started_threads as _track_prewarm_threads,
)
from tests.test_mcp_prewarm_sentinels import make_state as make_prewarm_state

pytestmark = pytest.mark.unit

# Imported fixtures register under the names they are bound to here; listed so linters keep them.
_FIXTURES = (
    _capture_info,
    _track_deadline_threads,
    _track_prewarm_threads,
    make_state,
    make_prewarm_state,
)

_BUDGET = 0.2
_SERVER_LOGGER = "ivy_lsp.mcp.server"

_ACQUIRED_RE = (
    r"(?P<subject>\w+) build acquired the build lock after waiting (?P<wait>\d+\.\d) s "
    r"(?:behind (?P<behind>\S+)|\(no other build held it\)); "
    r"(?:its (?P<budget>[\d.]+) s reporting deadline starts now|it has no reporting deadline)"
)


# Release events of every build a test holds; set at teardown so a failing test cannot leave a
# build -- and with it the process-wide build lock -- held for the next one.
_HELD: list[threading.Event] = []


def _held(event: threading.Event) -> threading.Event:
    _HELD.append(event)
    return event


def _gated(result) -> GatedBuild:
    build = GatedBuild(result=result)
    _held(build.release)
    return build


@pytest.fixture(autouse=True)
def _build_lock_is_free(_track_deadline_threads, _track_prewarm_threads):
    """Start with the process-wide build lock free, and leave it free.

    Depends on both thread trackers so it is torn down first, while they still list the
    builder threads its join must wait for.
    """
    try:
        _wait_for(lambda: not parser_session._ivy_build_lock.locked(), timeout=10.0)
    except AssertionError:
        pytest.fail(
            "the build lock was still held when this test started "
            f"(holder: {parser_session.build_lock_holder()}); a build leaked by an earlier test"
        )
    _HELD.clear()
    yield
    for event in _HELD:
        event.set()
    _HELD.clear()
    _join_builder_threads()
    assert (
        not parser_session._ivy_build_lock.locked()
    ), f"this test left the build lock held by {parser_session.build_lock_holder()}"


def _own_records(caplog) -> list[logging.LogRecord]:
    """Records from this test's threads only (the current one and the ones it started)."""
    own = {t.ident for t in _DEADLINE_STARTED} | {threading.get_ident()}
    return [r for r in caplog.records if r.thread in own]


def _acquisitions(caplog, subject: str) -> list[tuple[logging.LogRecord, re.Match]]:
    found = []
    for record in _own_records(caplog):
        match = re.fullmatch(_ACQUIRED_RE, record.getMessage())
        if match and match["subject"] == subject:
            found.append((record, match))
    return found


def _starting_with(caplog, prefix: str) -> list[logging.LogRecord]:
    return [r for r in _own_records(caplog) if r.getMessage().startswith(prefix)]


def _gated_builder(build, *, holder: str, subject: str, budget: float | None):
    """A ``LazyAsyncBuilder`` on the real build-lock gate, logging like the server's builders."""
    from ivy_lsp.core.parsing.parser_session import ivy_build_gate
    from ivy_lsp.infra.utils.lazy_builder import LazyAsyncBuilder

    return LazyAsyncBuilder(
        build,
        timeout=budget,
        retry_cooldown=0.0,
        name=holder,
        subject=subject,
        deadline_token=f"[{subject}-DEADLINE]",
        late_token=f"[{subject}-LATE]",
        ready_token=f"[{subject}-READY]",
        failed_token=f"[{subject}-FAILED]",
        gate=ivy_build_gate,
        holder=holder,
    )


def _hold_first(budget: float = 30.0):
    """Start build A (holder ``semantic_model``) and wait until it holds the build lock."""
    build_a = _gated("A")
    builder_a = _gated_builder(
        build_a, holder="semantic_model", subject="BuildA", budget=budget
    )
    assert asyncio.run(builder_a.get_or_wait(0.0)) is None
    assert build_a.started.wait(5), "build A never started"
    return build_a, builder_a


def _queue_second(budget: float = _BUDGET):
    """Start build B (holder ``requirement_graph``) behind A; wait until it reads ``queued``."""
    build_b = _gated("B")
    builder_b = _gated_builder(
        build_b, holder="requirement_graph", subject="BuildB", budget=budget
    )
    assert asyncio.run(builder_b.get_or_wait(0.0)) is None
    _wait_for(lambda: builder_b.get_status().get("state") == "queued")
    return build_b, builder_b


# --- serialisation and the clock (32 r3, 68 Q2) ----------------------------------------


def test_a_second_build_queues_behind_the_first_and_its_clock_starts_at_acquisition(
    caplog,
):
    build_a, builder_a = _hold_first()
    build_b, builder_b = _queue_second(budget=_BUDGET)

    status = builder_b.get_status()
    assert set(status) == {"state", "behind", "waited_s"}, status
    assert status["state"] == "queued"
    assert status["behind"] == "semantic_model"
    assert isinstance(status["waited_s"], float) and status["waited_s"] >= 0.0
    assert round(status["waited_s"], 1) == status["waited_s"]
    assert build_b.calls == 0

    # The queue outlasts B's budget three times over: B has no clock yet, so no DEADLINE.
    time.sleep(_BUDGET * 3)
    assert build_b.calls == 0
    assert builder_b.get_status()["state"] == "queued"
    assert builder_b.get_status()["waited_s"] >= _BUDGET * 3 - 0.05
    assert not _starting_with(caplog, "[BuildB-DEADLINE]")

    build_a.release.set()
    assert build_b.started.wait(5), "B never acquired after A landed"
    assert builder_a.value == "A"
    assert builder_b.get_status() == {"state": "building"}

    # Provoked now: B's DEADLINE comes a full budget after its acquisition line.
    _wait_for(lambda: bool(_starting_with(caplog, "[BuildB-DEADLINE]")))
    ((acquired, _match),) = _acquisitions(caplog, "BuildB")
    (deadline,) = _starting_with(caplog, "[BuildB-DEADLINE]")
    assert deadline.created - acquired.created >= _BUDGET - 0.02
    records = _own_records(caplog)
    assert records.index(acquired) < records.index(deadline)

    build_b.release.set()
    _join_builder_threads()
    assert builder_b.value == "B"
    (late,) = _starting_with(caplog, "[BuildB-LATE]")
    landed_at = int(re.search(r"landed at (\d+) s", late.getMessage())[1])
    # LATE's elapsed time counts from acquisition, not from the queue (which lasted >= 0.6 s).
    assert landed_at < 1


def test_get_while_queued_waits_through_the_queue_and_returns_the_landed_value():
    build_a, _builder_a = _hold_first()
    build_b = _gated("B")
    builder_b = _gated_builder(
        build_b, holder="requirement_graph", subject="BuildB", budget=30.0
    )
    build_b.release.set()
    result: dict = {}

    caller = threading.Thread(
        target=lambda: result.setdefault("value", asyncio.run(builder_b.get())),
        name="queued-caller",
    )
    caller.start()
    _wait_for(lambda: builder_b.get_status().get("state") == "queued")
    time.sleep(0.3)
    assert caller.is_alive(), "get() returned while its build was still queued"

    build_a.release.set()
    caller.join(timeout=10)
    assert not caller.is_alive()
    assert result["value"] == "B"


def test_a_queued_status_with_nobody_holding_the_lock_names_no_one(monkeypatch):
    """``behind`` is read live from the gate: ``None`` once the holder has let go."""
    build_a, builder_a = _hold_first()
    build_b, builder_b = _queue_second(budget=30.0)
    # The real lock is still held by A; only the gate's holder report says nobody.
    from ivy_lsp.core.parsing.parser_session import ivy_build_gate

    with monkeypatch.context() as patch:
        patch.setattr(ivy_build_gate, "holder", lambda: None)
        status = builder_b.get_status()
    assert status["state"] == "queued" and status["behind"] is None
    assert builder_b.get_status()["behind"] == "semantic_model"

    build_a.release.set()
    build_b.release.set()
    _join_builder_threads()
    assert (builder_a.value, builder_b.value) == ("A", "B")


# --- get_or_wait treats queued as busy ---------------------------------------------------


def test_get_or_wait_on_a_queued_build_returns_none_and_starts_nothing():
    build_a, _builder_a = _hold_first()
    build_b, builder_b = _queue_second(budget=30.0)

    assert asyncio.run(builder_b.get_or_wait(0.1)) is None
    assert asyncio.run(builder_b.get()) is None
    assert build_b.calls == 0
    assert [t.name for t in _DEADLINE_STARTED].count("requirement_graph-build") == 1

    build_a.release.set()
    build_b.release.set()
    _join_builder_threads()
    assert build_b.calls == 1
    assert builder_b.value == "B"


# --- the generation is stamped at acquisition (68 Q8) -----------------------------------


def test_a_build_invalidated_while_queued_adopts_the_current_generation_and_lands(
    caplog,
):
    build_a, _builder_a = _hold_first()
    seen: dict = {}
    release_b = _held(threading.Event())

    def _build_b():
        seen["current_inside"] = builder_b.is_current_build()
        assert release_b.wait(30)
        return "B"

    builder_b = _gated_builder(
        _build_b, holder="requirement_graph", subject="BuildB", budget=30.0
    )
    assert asyncio.run(builder_b.get_or_wait(0.0)) is None
    _wait_for(lambda: builder_b.get_status().get("state") == "queued")

    builder_b.invalidate()
    assert builder_b._building is True
    assert builder_b.is_current_build() is True, "a queued build is current"

    build_a.release.set()
    _wait_for(lambda: "current_inside" in seen)
    release_b.set()
    _join_builder_threads()

    assert seen["current_inside"] is True
    assert builder_b.value == "B"
    assert not [
        r
        for r in _own_records(caplog)
        if "superseded by invalidate()" in r.getMessage()
    ]


def test_a_running_build_invalidated_after_acquisition_is_still_superseded(caplog):
    """68 Q8 narrows 51 r4 to running builds; a running gated build is superseded as before."""
    build_b = _gated("B")
    builder_b = _gated_builder(
        build_b, holder="requirement_graph", subject="BuildB", budget=30.0
    )
    assert asyncio.run(builder_b.get_or_wait(0.0)) is None
    assert build_b.started.wait(5)

    builder_b.invalidate()
    assert builder_b.is_current_build() is False
    build_b.release.set()
    _join_builder_threads()

    assert builder_b.value is None
    superseded = [
        r
        for r in _own_records(caplog)
        if "superseded by invalidate()" in r.getMessage()
    ]
    assert len(superseded) == 1 and superseded[0].levelno == logging.WARNING


# --- the acquisition line (68 Q7, reading R1) -------------------------------------------


def test_an_uncontended_build_logs_its_acquisition_line_with_no_wait(caplog):
    build = _gated("A")
    build.release.set()
    builder = _gated_builder(
        build, holder="semantic_model", subject="BuildA", budget=_BUDGET
    )

    assert asyncio.run(builder.get()) == "A"
    _join_builder_threads()

    ((record, match),) = _acquisitions(caplog, "BuildA")
    assert record.levelno == logging.INFO
    assert record.getMessage() == (
        "BuildA build acquired the build lock after waiting 0.0 s "
        "(no other build held it); its 0.2 s reporting deadline starts now"
    )
    assert "[" not in record.getMessage()


def test_a_contended_build_names_the_holder_and_a_positive_wait(caplog):
    build_a, _builder_a = _hold_first()
    build_b, builder_b = _queue_second(budget=_BUDGET)
    build_b.release.set()
    time.sleep(0.3)
    build_a.release.set()
    _join_builder_threads()

    ((record, match),) = _acquisitions(caplog, "BuildB")
    assert record.levelno == logging.INFO
    assert match["behind"] == "semantic_model"
    assert float(match["wait"]) > 0.0
    assert match["budget"] == "0.2"
    assert "[" not in record.getMessage()
    assert builder_b.value == "B"


def test_a_build_with_no_budget_says_it_has_no_reporting_deadline(caplog):
    build = _gated("A")
    build.release.set()
    builder = _gated_builder(
        build, holder="semantic_model", subject="BuildA", budget=None
    )

    assert asyncio.run(builder.get()) == "A"
    _join_builder_threads()

    ((record, _match),) = _acquisitions(caplog, "BuildA")
    assert record.getMessage().endswith("; it has no reporting deadline")


def test_a_builder_without_a_gate_behaves_as_before(caplog):
    """No gate: no queue, no acquisition line, the generation and clock stamped at the start."""
    from ivy_lsp.infra.utils.lazy_builder import LazyAsyncBuilder

    build = _gated("A")
    builder = LazyAsyncBuilder(
        build, timeout=30.0, retry_cooldown=0.0, name="semantic_model"
    )
    assert asyncio.run(builder.get_or_wait(0.0)) is None
    assert builder.get_status() == {"state": "building"}
    assert builder._active.generation == 0
    assert isinstance(builder._active.started, float)
    assert not parser_session._ivy_build_lock.locked()

    build.release.set()
    _join_builder_threads()
    assert builder.value == "A"
    assert not [
        r for r in _own_records(caplog) if "acquired the build lock" in r.getMessage()
    ]


# --- McpServerState: both builders on the gate, no cross-wait ---------------------------


def test_a_queued_graph_build_never_blocks_the_model_build_holding_the_lock(make_state):
    state = make_state(budget=30.0)
    model = _gated(object())
    graph_calls: list[bool] = []

    def _graph():
        graph_calls.append(state._model_builder.value is not None)
        return object()

    state._build_model = model
    state._build_requirement_graph = _graph

    # make_state's teardown joins before _build_lock_is_free releases: release here on failure.
    try:
        assert asyncio.run(state.get_model_or_none(0.0)) is None
        assert model.started.wait(5)
        assert asyncio.run(state._graph_builder.get_or_wait(0.0)) is None
        _wait_for(lambda: state._graph_builder.get_status().get("state") == "queued")
        assert state._graph_builder.get_status()["behind"] == "semantic_model"
        assert state.get_model_status() == {"state": "building"}
        assert graph_calls == []
    finally:
        model.release.set()
    _wait_for(lambda: state._graph_builder.value is not None)
    _join_builder_threads()

    assert state._model_builder.value is model.result
    assert graph_calls == [True], "the graph built before the model had landed"


def test_a_model_build_queued_behind_the_graph_names_requirement_graph(make_state):
    state = make_state(budget=30.0)
    graph = _gated(object())
    state._build_requirement_graph = graph
    state._build_model = lambda: object()

    try:
        assert asyncio.run(state._graph_builder.get_or_wait(0.0)) is None
        assert graph.started.wait(5)
        assert asyncio.run(state.get_model_or_none(0.0)) is None
        _wait_for(lambda: state.get_model_status().get("state") == "queued")
        assert state.get_model_status()["behind"] == "requirement_graph"
    finally:
        graph.release.set()
    _wait_for(lambda: state.semantic_model is not None)
    _join_builder_threads()


# --- the replaced third test (68's departure on plan task 26 Step 1) --------------------


def test_past_the_model_deadline_the_graph_stage_starts_but_its_build_queues(
    make_prewarm_state, caplog
):
    """The pre-warm moves on at the model's DEADLINE (51 r1); the graph *build* waits its turn.

    68 replaces plan task 26's third test ("the graph pre-warm starts only after the model thread
    exits"): past the model's deadline the graph *stage* starts, and the graph build's acquisition
    line follows the model thread's landing.
    """
    state = make_prewarm_state()
    state._model_builder._timeout = _BUDGET
    # The graph gets the same short budget: a graph clock started at queue time (not at
    # acquisition) would then pass it while queued and log a graph DEADLINE below.
    state._graph_builder._timeout = _BUDGET
    release = _held(threading.Event())
    graph_calls: list[int] = []

    def _slow_model():
        assert release.wait(30), "the test never released the model build"
        return object()

    def _graph():
        graph_calls.append(1)
        return object()

    state._build_model = _slow_model
    state._build_requirement_graph = _graph
    seen: dict = {}

    def _observe():
        try:
            end = time.monotonic() + 5
            while time.monotonic() < end:
                status = state._graph_builder.get_status()
                if status.get("state") == "queued":
                    seen["status"] = status
                    seen["graph_calls"] = len(graph_calls)
                    seen["graph_stage_started"] = any(
                        r.getMessage() == "[INDEX-PREWARM] Starting graph pre-warm..."
                        for r in list(caplog.records)
                    )
                    seen["model_deadline"] = any(
                        r.getMessage().startswith("[INDEX-MODEL-DEADLINE]")
                        for r in list(caplog.records)
                    )
                    break
                time.sleep(0.01)
            # Held a while longer, past the model's budget again: the queue never starts a clock.
            time.sleep(_BUDGET * 2)
        finally:
            release.set()

    observer = threading.Thread(target=_observe, name="queue-observer")
    observer.start()
    try:
        pairs = _run_prewarm(state, caplog)
    finally:
        release.set()
        observer.join(timeout=30)

    assert "status" in seen, "the graph build never read 'queued' during the pre-warm"
    assert seen["status"]["behind"] == "semantic_model"
    assert seen["graph_calls"] == 0
    assert seen["graph_stage_started"] is True
    assert seen["model_deadline"] is True

    tokens = [token for token, _ in pairs]
    assert tokens == [
        "[INDEX-PREWARM]",
        "[INDEX-MODEL-DEADLINE]",
        "[INDEX-PREWARM]",
        "[INDEX-MODEL-LATE]",
        "[INDEX-MODEL-READY]",
        "[INDEX-GRAPH-READY]",
        "[MCP-PREWARM-FAILED]",
    ], tokens
    assert not any(t == "[INDEX-GRAPH-DEADLINE]" for t in tokens)
    _assert_invariants(tokens)

    server_records = [r for r in caplog.records if r.name == _SERVER_LOGGER]
    messages = [r.getMessage() for r in server_records]
    model_landed = messages.index("[INDEX-MODEL-READY] SemanticModel build landed")
    graph_acquired = next(
        i
        for i, m in enumerate(messages)
        if m.startswith("RequirementGraph build acquired the build lock")
    )
    assert model_landed < graph_acquired, messages
    match = re.fullmatch(_ACQUIRED_RE, messages[graph_acquired])
    assert match and match["behind"] == "semantic_model"
    assert float(match["wait"]) > 0.0
    assert graph_calls == [1]


# --- queued consumers (68 Q2, "queued consumers") -----------------------------------------


class _QueuedContext:
    """A workspace context whose model build is queued behind *behind*."""

    def __init__(self, behind: str | None) -> None:
        self.semantic_model = None
        self._status = {"state": "queued", "behind": behind, "waited_s": 3.4}
        self.get_model = AsyncMock(return_value=None)

    def get_model_status(self) -> dict:
        return dict(self._status)


@pytest.mark.parametrize(
    "behind,wording",
    [
        ("semantic_model", "waiting for the semantic_model build"),
        ("index", "waiting for the index build"),
        (None, "waiting for the build lock"),
    ],
)
def test_model_unavailable_on_a_queued_build_is_incomplete_still_computing(
    behind, wording
):
    from ivy_lsp.mcp.tools._helpers import model_unavailable_response

    payload = model_unavailable_response(_QueuedContext(behind), tool="ivy_coverage")

    out = payload["outcome"]
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "still_computing"
    assert out["tool"] == "ivy_coverage"
    assert payload["success"] is False
    assert wording in payload["message"]
    assert "building" not in payload["message"]
    oc.validate(out)


def test_get_model_or_error_refuses_a_queued_model_without_waiting_for_it():
    from ivy_lsp.mcp.tools._helpers import get_model_if_ready, get_model_or_error

    ctx = _QueuedContext("requirement_graph")
    model, error = asyncio.run(get_model_or_error(ctx, tool="ivy_coverage"))

    assert model is None
    assert error["outcome"]["status"] == oc.INCOMPLETE
    assert error["outcome"]["reason"] == "still_computing"
    assert "waiting for the requirement_graph build" in error["message"]
    assert asyncio.run(get_model_if_ready(ctx)) is None
    ctx.get_model.assert_not_called()


@pytest.mark.parametrize(
    "behind,wording",
    [("index", "waiting for the index build"), (None, "waiting for the build lock")],
)
def test_the_readiness_gate_returns_incomplete_on_a_queued_model(behind, wording):
    from ivy_lsp.mcp.tools import _check_model_readiness

    res = _check_model_readiness(_QueuedContext(behind), "ivy_coverage")

    assert res is not None, "a queued model must take the early exit"
    out = res.structuredContent["outcome"]
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "still_computing"
    assert out["tool"] == "ivy_coverage"
    oc.validate(out)
    message = res.structuredContent["message"]
    assert wording in message
    assert "still building" not in message
    assert res.structuredContent["retry_after_seconds"] == 30


def test_the_readiness_gate_keeps_its_building_wording():
    from ivy_lsp.mcp.tools import _check_model_readiness

    ctx = SimpleNamespace(
        semantic_model=None, get_model_status=lambda: {"state": "building"}
    )
    res = _check_model_readiness(ctx, "ivy_coverage")

    assert res is not None
    assert res.structuredContent["message"].startswith(
        "Model is still building (~30s remaining)"
    )


# --- ticket 16 ruling 1 -------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel",
    [
        "ivy_lsp/infra/utils/lazy_builder.py",
        "ivy_lsp/core/parsing/parser_session.py",
        "ivy_lsp/mcp/server.py",
        "ivy_lsp/mcp/tools/_helpers.py",
        "ivy_lsp/mcp/tools/__init__.py",
    ],
)
def test_no_silent_broad_handlers_in_slice_b_files(rel):
    path = os.path.join(os.path.dirname(__file__), "..", rel)

    assert find_silent_broad_handlers(path) == []
