"""Pin the readiness sentinels ``McpServerState.prewarm`` writes to the MCP log.

The panther-ivy-plugin hooks ``mcp/indexing-ready.py`` and ``mcp/indexing-wait.py`` poll
the MCP log for these tokens to decide whether a semantic model exists. A token that is
logged on two different outcomes cannot be read: ``[INDEX-MODEL-READY]`` was logged for
a pre-warmed model *and* for ``Model pre-warm returned None``, and
``[MCP-PREWARM-DONE]`` sat in the ``try``'s ``else`` and so followed that failure line
too. The hooks discriminated on message prose to cope, which is the coupling these tests
exist to keep out.

The vocabulary has three levels, and **one token asserts one outcome**:

* start  -- ``[INDEX-PREWARM]``: a stage, or the thread, is starting. Never an outcome.
* stage  -- ``[INDEX-MODEL-READY]`` / ``[INDEX-MODEL-FAILED]`` and the ``GRAPH`` pair,
  plus ``[INDEX-MODEL-DEADLINE]`` / ``[INDEX-MODEL-LATE]`` and their ``GRAPH`` twins. A
  reached stage ends in READY, in FAILED, or in DEADLINE followed later by LATE + READY
  or by FAILED (a build's timeout is a reporting deadline: the build runs on). The
  builders log DEADLINE, LATE, FAILED and the READY of a late landing from their own
  threads. A stage that was not requested logs ``[INDEX-MODEL-SKIPPED]`` or
  ``[INDEX-GRAPH-SKIPPED]`` instead, once, at the thread's start and before the
  workspace load, and nothing else: its reader needs no other token to say "off".
* thread -- ``[MCP-PREWARM-SKIPPED]`` / ``[MCP-PREWARM-DONE]`` /
  ``[MCP-PREWARM-FAILED]``: exactly one per run. LATE and READY may follow it, when a
  stage was still running past its deadline.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import time
from unittest.mock import AsyncMock

import pytest

from ivy_lsp.mcp import server
from ivy_lsp.mcp.server import McpServerState
from tests.helpers.prewarm_runs import (
    DONE,
    FAILED,
    GRAPH_DEADLINE,
    GRAPH_FAILED,
    GRAPH_LATE,
    GRAPH_READY,
    GRAPH_SKIPPED,
    MODEL_DEADLINE,
    MODEL_FAILED,
    MODEL_LATE,
    MODEL_READY,
    MODEL_SKIPPED,
    PREWARM_THREAD,
    SENTINEL_RE,
    SKIPPED,
    START,
    assert_invariants,
    run_prewarm,
)
from tests.helpers.started_threads import STARTED, track_started_threads

_VOCABULARY = {
    START,
    MODEL_READY,
    MODEL_FAILED,
    GRAPH_READY,
    GRAPH_FAILED,
    MODEL_SKIPPED,
    GRAPH_SKIPPED,
    SKIPPED,
    DONE,
    FAILED,
}


@pytest.fixture
def make_state(make_prewarm_state):
    """The state factory of ``tests/helpers/prewarm_runs.py``."""
    return make_prewarm_state


@pytest.fixture(autouse=True)
def _track_started_threads(monkeypatch):
    yield from track_started_threads(monkeypatch)


def _prewarm_sentinels(state: McpServerState, caplog, after_thread=None) -> list[str]:
    """Run the pre-warm to its end; return the tokens it and its builders logged."""
    return [token for token, _ in run_prewarm(state, caplog, after_thread)]


def test_both_stages_succeed(make_state, caplog):
    """Both stages produce a value: one READY each, then DONE."""
    state = make_state()
    state.get_model = AsyncMock(return_value=object())
    state.get_req_graph = AsyncMock(return_value=object())

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [START, MODEL_READY, START, GRAPH_READY, DONE]
    assert_invariants(tokens)


def test_a_failed_model_build_is_not_followed_by_done(make_state, caplog):
    """The reproduction: a failed model build must end in FAILED, never DONE.

    A model build failure reaches ``prewarm`` as ``None``, never as a raise:
    ``LazyAsyncBuilder.get`` catches every build exception and returns ``None``;
    the builder's own thread logs the FAILED line. Graph pre-warm is deliberately
    NOT stubbed -- it runs for real over the empty workspace, which is what shows
    it does not raise on a missing model and therefore that the old
    ``else: DONE`` was reachable.
    """
    state = make_state()

    def _boom():
        raise RuntimeError("model build failed")

    state._build_model = _boom

    tokens = _prewarm_sentinels(state, caplog)

    assert MODEL_FAILED in tokens, f"sentinel sequence was: {tokens}"
    assert MODEL_READY not in tokens, f"sentinel sequence was: {tokens}"
    assert DONE not in tokens, f"sentinel sequence was: {tokens}"
    assert tokens[-1] == FAILED, f"sentinel sequence was: {tokens}"
    assert_invariants(tokens)


def test_graph_returns_none(make_state, caplog):
    """A graph stage that returns None fails the thread and leaves the model READY."""
    state = make_state()
    state.get_model = AsyncMock(return_value=object())
    # Drive the real builder: it, not the pre-warm, logs
    # [INDEX-GRAPH-FAILED] for a None build.
    state._build_requirement_graph = lambda: None

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [START, MODEL_READY, START, GRAPH_FAILED, FAILED]
    assert_invariants(tokens)


def test_a_raise_in_the_model_stage_is_attributed_to_it(make_state, caplog):
    """A raise is attributed to the stage it happened in.

    Without a stage-level token a raising model stage leaves only ``[INDEX-PREWARM]``
    behind, which a reader takes for "still building" -- forever.
    """
    state = make_state()
    state.get_model = AsyncMock(side_effect=RuntimeError("event loop trouble"))
    state.get_req_graph = AsyncMock(return_value=object())

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [START, MODEL_FAILED, FAILED]
    assert_invariants(tokens)
    state.get_req_graph.assert_not_called()


def test_a_raise_in_the_graph_stage_leaves_the_model_ready(make_state, caplog):
    """A raise in the graph stage is attributed to the graph, not to the model."""
    state = make_state()
    state.get_model = AsyncMock(return_value=object())
    state.get_req_graph = AsyncMock(side_effect=RuntimeError("graph trouble"))

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [START, MODEL_READY, START, GRAPH_FAILED, FAILED]
    assert_invariants(tokens)


def test_prewarm_disabled_is_skipped_not_done(make_state, caplog):
    """With nothing requested the start logs SKIPPED -- never DONE.

    DONE would claim stages ran. Every stored index can vouch here (the workspace
    has none), so the start defers the load:
    ``prewarm()`` itself logs each stage's SKIPPED, then the thread-level SKIPPED,
    and starts no thread. A reader of the model token never needs the thread's.
    """
    state = make_state(prewarm_model=False, prewarm_graph=False)

    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.server"):
        state.prewarm()
    tokens = [
        match.group(0)
        for record in caplog.records
        if (match := SENTINEL_RE.match(record.getMessage()))
    ]

    assert tokens == [MODEL_SKIPPED, GRAPH_SKIPPED, SKIPPED]
    assert not [t for t in STARTED if t.name == PREWARM_THREAD]
    assert_invariants(tokens)


def test_graph_only_prewarm_is_done_without_a_model_token(make_state, caplog):
    """DONE means every REQUESTED stage produced a value.

    With model pre-warm switched off it says nothing about a model, which is why the
    hooks read the model's own tokens and never DONE: here ``[INDEX-MODEL-SKIPPED]``,
    logged before the graph stage starts, so the model reads "off" for the whole graph
    stage rather than "building".
    """
    state = make_state(prewarm_model=False, prewarm_graph=True)
    state.get_req_graph = AsyncMock(return_value=object())

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [MODEL_SKIPPED, START, GRAPH_READY, DONE]
    assert_invariants(tokens)


def test_model_only_prewarm_skips_the_graph_stage(make_state, caplog):
    """The model twin: a graph stage that is off logs SKIPPED and never starts."""
    state = make_state(prewarm_model=True, prewarm_graph=False)
    state.get_model = AsyncMock(return_value=object())
    state.get_req_graph = AsyncMock(return_value=object())

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [GRAPH_SKIPPED, START, MODEL_READY, DONE]
    assert_invariants(tokens)
    state.get_req_graph.assert_not_called()


def test_a_skipped_stage_is_logged_before_the_workspace_load(
    make_state, caplog, monkeypatch
):
    """A stage that the config switches off logs its token before anything is loaded.

    The workspace load can take a while on a large tree; a reader that waited for it
    would show the graph as "building" in the meantime.

    A start loads with one stage off only when the other is on (with both off, it
    defers the load).
    """
    from ivy_lsp.core.workspace.context import WorkspaceContext

    original = WorkspaceContext.load.__func__
    seen_at_load: list[str] = []

    def _load(cls, root):
        seen_at_load.extend(record.getMessage() for record in caplog.records)
        return original(cls, root)

    monkeypatch.setattr(WorkspaceContext, "load", classmethod(_load))
    state = make_state(prewarm_model=True, prewarm_graph=False)
    state.get_model = AsyncMock(return_value=object())

    _prewarm_sentinels(state, caplog)

    assert any(m.startswith(GRAPH_SKIPPED) for m in seen_at_load), seen_at_load
    assert not any(m.startswith(MODEL_SKIPPED) for m in seen_at_load), seen_at_load
    assert not any(m.startswith(SKIPPED) for m in seen_at_load), seen_at_load


def test_every_sentinel_is_a_literal_from_the_vocabulary():
    """Every sentinel in ``prewarm`` is a string literal from the known vocabulary.

    Consumers grep for these tokens, so each must appear verbatim in the source -- a
    token composed at run time is invisible to that grep and to the plugin's parity
    test. Every token closes with ``]``: the hooks match by substring, and the bracket
    is what stops ``[INDEX-PREWARM]`` matching inside a longer tag.
    """
    found = set(SENTINEL_RE.findall(inspect.getsource(McpServerState.prewarm)))

    assert found == _VOCABULARY


def test_a_model_stage_past_its_deadline_moves_on_and_lands_late(make_state, caplog):
    """Past the reporting deadline the pre-warm goes on to the graph.

    The thread line says the model is still running past its deadline; after the build
    is released LATE and READY follow the thread line.
    """
    state = make_state(budget=0.2)
    release = threading.Event()

    def _slow_build():
        assert release.wait(30), "the test never released the model build"
        return object()

    state._build_model = _slow_build
    state.get_req_graph = AsyncMock(return_value=object())

    pairs = run_prewarm(state, caplog, after_thread=release.set)
    tokens = [token for token, _ in pairs]

    assert tokens == [
        START,
        MODEL_DEADLINE,
        START,
        GRAPH_READY,
        FAILED,
        MODEL_LATE,
        MODEL_READY,
    ], f"sentinel sequence was: {tokens}"
    thread_line = next(message for token, message in pairs if token == FAILED)
    assert "model (still running past its reporting deadline)" in thread_line
    assert thread_line.endswith(
        "Pre-warming finished without: model "
        "(still running past its reporting deadline)"
    )
    assert_invariants(tokens)


def test_the_pre_warm_waits_past_a_tool_calls_bound_for_its_build(
    make_state, caplog, monkeypatch
):
    """A tool call's bound on its wait for a build never reaches the pre-warm.

    The model build outlasts the shortened bound and lands well inside its reporting
    deadline: the pre-warm waits for it and logs READY, not a bounded "not ready".
    """
    monkeypatch.setattr(server, "STORED_INDEX_LOAD_WAIT_SECONDS", 0.1)
    state = make_state()

    def _slow_build():
        time.sleep(1.0)
        return object()

    state._build_model = _slow_build
    state.get_req_graph = AsyncMock(return_value=object())

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [START, MODEL_READY, START, GRAPH_READY, DONE], tokens
    assert_invariants(tokens)


def test_an_on_time_model_failure_is_logged_by_the_builder_before_the_thread_line(
    make_state, caplog
):
    """A build that raised in time: its FAILED line, then the thread line.

    The thread line names ``model``.
    """
    state = make_state()

    def _boom():
        raise RuntimeError("model build failed")

    state._build_model = _boom
    state.get_req_graph = AsyncMock(return_value=object())

    pairs = run_prewarm(state, caplog)
    tokens = [token for token, _ in pairs]

    assert tokens == [START, MODEL_FAILED, START, GRAPH_READY, FAILED], tokens
    assert not any(
        "Model pre-warm returned None" in record.getMessage()
        for record in caplog.records
    ), "the removed 'Model pre-warm returned None' line must not be logged"
    assert (
        pairs[1][1]
        == "[INDEX-MODEL-FAILED] SemanticModel build raised: model build failed"
    )
    assert pairs[-1][1].endswith("Pre-warming finished without: model")
    assert_invariants(tokens)


def _start_model_build_from_another_caller(state):
    """Start the model build as a tool call does, before the pre-warm reaches it."""
    release = threading.Event()

    def _slow_build():
        assert release.wait(30), "the test never released the model build"
        return object()

    state._build_model = _slow_build
    assert asyncio.run(state._model_builder.get_or_wait(0.0)) is None
    # The build is queued until its thread acquires the build lock (68 Q2); wait
    # for that.
    end = time.monotonic() + 5
    while (
        state._model_builder.get_status() != {"state": "building"}
        and time.monotonic() < end
    ):
        time.sleep(0.01)
    assert state._model_builder.get_status() == {"state": "building"}
    return release


def test_a_build_another_caller_started_is_waited_on_and_lands_on_time(
    make_state, caplog
):
    """``get()`` answers None at once for a running build; the pre-warm still waits.

    The build has passed no deadline, so the stage ends in READY and the thread in DONE:
    no DEADLINE, and no "still running" text.
    """
    state = make_state(budget=30.0)
    release = _start_model_build_from_another_caller(state)
    state.get_req_graph = AsyncMock(return_value=object())
    threading.Timer(0.5, release.set).start()

    pairs = run_prewarm(state, caplog)
    tokens = [token for token, _ in pairs]

    assert tokens == [START, MODEL_READY, START, GRAPH_READY, DONE], tokens
    assert not any("still running" in message for _, message in pairs)
    assert_invariants(tokens)


def test_a_build_another_caller_started_that_passes_its_deadline(make_state, caplog):
    """Past the deadline the pre-warm moves on; the thread line says "still running"."""
    state = make_state(budget=0.2)
    release = _start_model_build_from_another_caller(state)
    state.get_req_graph = AsyncMock(return_value=object())

    pairs = run_prewarm(state, caplog, after_thread=release.set)
    tokens = [token for token, _ in pairs]

    graph_start = len(tokens) - 1 - tokens[::-1].index(START)
    assert tokens.count(START) == 2, tokens
    assert tokens.index(MODEL_DEADLINE) < graph_start, tokens
    assert tokens[graph_start:] == [
        START,
        GRAPH_READY,
        FAILED,
        MODEL_LATE,
        MODEL_READY,
    ], tokens
    thread_line = next(message for token, message in pairs if token == FAILED)
    assert thread_line.endswith(
        "Pre-warming finished without: model "
        "(still running past its reporting deadline)"
    )
    assert_invariants(tokens)


def test_a_graph_stage_past_its_deadline_moves_on_and_lands_late(make_state, caplog):
    """The graph twin: DEADLINE, the thread line's graph part, then LATE + READY."""
    state = make_state(prewarm_model=False, budget=0.2)
    release = threading.Event()

    def _slow_build():
        assert release.wait(30), "the test never released the graph build"
        return object()

    state._build_requirement_graph = _slow_build

    pairs = run_prewarm(state, caplog, after_thread=release.set)
    tokens = [token for token, _ in pairs]

    assert tokens == [
        MODEL_SKIPPED,
        START,
        GRAPH_DEADLINE,
        FAILED,
        GRAPH_LATE,
        GRAPH_READY,
    ], f"sentinel sequence was: {tokens}"
    thread_line = next(message for token, message in pairs if token == FAILED)
    assert thread_line.endswith(
        "Pre-warming finished without: graph "
        "(still running past its reporting deadline)"
    )
    assert_invariants(tokens)
