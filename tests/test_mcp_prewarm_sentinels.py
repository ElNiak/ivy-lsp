"""Pin the readiness sentinels ``McpServerState.prewarm`` writes to the MCP log.

The panther-ivy-plugin hooks ``mcp/indexing-ready.py`` and ``mcp/indexing-wait.py`` poll the MCP
log for these tokens to decide whether a semantic model exists. A token that is logged on two
different outcomes cannot be read: ``[INDEX-MODEL-READY]`` was logged for a pre-warmed model *and*
for ``Model pre-warm returned None``, and ``[MCP-PREWARM-DONE]`` sat in the ``try``'s ``else`` and so
followed that failure line too. The hooks discriminated on message prose to cope, which is the
coupling these tests exist to keep out.

The vocabulary has three levels, and **one token asserts one outcome**:

* start  -- ``[INDEX-PREWARM]``: a stage, or the thread, is starting. Never an outcome.
* stage  -- ``[INDEX-MODEL-READY]`` / ``[INDEX-MODEL-FAILED]`` and the ``GRAPH`` pair, plus
  ``[INDEX-MODEL-DEADLINE]`` / ``[INDEX-MODEL-LATE]`` and their ``GRAPH`` twins. A reached stage ends
  in READY, in FAILED, or in DEADLINE followed later by LATE + READY or by FAILED (a build's
  timeout is a reporting deadline: the build runs on). The builders log DEADLINE, LATE, FAILED and
  the READY of a late landing from their own threads. A stage that was not requested logs
  ``[INDEX-MODEL-SKIPPED]`` or ``[INDEX-GRAPH-SKIPPED]`` instead, once, at the thread's start and
  before the workspace load, and nothing else: its reader needs no other token to say "off".
* thread -- ``[MCP-PREWARM-SKIPPED]`` / ``[MCP-PREWARM-DONE]`` / ``[MCP-PREWARM-FAILED]``: exactly
  one per run. LATE and READY may follow it, when a stage was still running past its deadline.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import threading
import time
from unittest.mock import AsyncMock

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp import server
from ivy_lsp.mcp.server import McpServerState

_PREWARM_THREAD = "mcp-prewarm"
_SENTINEL_RE = re.compile(r"\[(?:INDEX-[A-Z-]+|MCP-PREWARM-[A-Z]+)\]")

_START = "[INDEX-PREWARM]"
_MODEL_READY = "[INDEX-MODEL-READY]"
_MODEL_FAILED = "[INDEX-MODEL-FAILED]"
_GRAPH_READY = "[INDEX-GRAPH-READY]"
_GRAPH_FAILED = "[INDEX-GRAPH-FAILED]"
_MODEL_SKIPPED = "[INDEX-MODEL-SKIPPED]"
_GRAPH_SKIPPED = "[INDEX-GRAPH-SKIPPED]"
_SKIPPED = "[MCP-PREWARM-SKIPPED]"
_DONE = "[MCP-PREWARM-DONE]"
_FAILED = "[MCP-PREWARM-FAILED]"

_MODEL_DEADLINE = "[INDEX-MODEL-DEADLINE]"
_MODEL_LATE = "[INDEX-MODEL-LATE]"
_GRAPH_DEADLINE = "[INDEX-GRAPH-DEADLINE]"
_GRAPH_LATE = "[INDEX-GRAPH-LATE]"

_BUILDER_THREAD_SUFFIXES = ("-build", "-deadline")
_THREAD_TOKENS = (_SKIPPED, _DONE, _FAILED)
_VOCABULARY = {
    _START,
    _MODEL_READY,
    _MODEL_FAILED,
    _GRAPH_READY,
    _GRAPH_FAILED,
    _MODEL_SKIPPED,
    _GRAPH_SKIPPED,
    _SKIPPED,
    _DONE,
    _FAILED,
}


@pytest.fixture
def make_state(tmp_path, monkeypatch):
    """Build a ``McpServerState`` over an empty workspace with the pre-warm switches set."""
    states: list[McpServerState] = []

    def _make(
        *, prewarm_model: bool = True, prewarm_graph: bool = True
    ) -> McpServerState:
        monkeypatch.setenv("IVY_LSP_PREWARM_MODEL", "1" if prewarm_model else "0")
        monkeypatch.setenv("IVY_LSP_PREWARM_GRAPH", "1" if prewarm_graph else "0")
        reset_config()
        state = McpServerState(root=str(tmp_path))
        states.append(state)
        return state

    yield _make

    for state in states:
        state._tool_executor.shutdown(wait=False)
    reset_config()


# Threads started while a test runs. A build leaked by another module in the same xdist worker
# is neither joined here nor allowed to add tokens to a sequence.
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


def _builder_threads() -> list[threading.Thread]:
    return [t for t in _STARTED if t.name.endswith(_BUILDER_THREAD_SUFFIXES)]


def _run_prewarm(
    state: McpServerState, caplog, after_thread=None
) -> list[tuple[str, str]]:
    """Run the pre-warm to completion; return ``(token, message)`` pairs, in log order.

    Reads the ``mcp-prewarm`` thread's records AND the builders' threads (``...-build``,
    ``...-deadline``), which log DEADLINE / LATE / READY / FAILED themselves. Only the calling
    thread is excluded: ``prewarm()`` logs one start line from it *after* starting the worker, so
    its position among the worker's lines is a race, not a property. ``after_thread`` runs once the
    pre-warm thread has ended (a test releases a still-running build there); the builder threads are
    then joined before anything is read.
    """
    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.server"):
        caplog.set_level(logging.INFO)
        state.prewarm()
        for thread in list(_STARTED):
            if thread.name == _PREWARM_THREAD:
                thread.join(timeout=120)
                assert not thread.is_alive(), "pre-warm thread did not finish"
        if after_thread is not None:
            after_thread()
        for thread in _builder_threads():
            thread.join(timeout=120)
            assert not thread.is_alive(), f"{thread.name} did not finish"
    own = {t.ident for t in _STARTED}
    pairs = []
    for record in caplog.records:
        if record.thread not in own:
            continue
        message = record.getMessage()
        match = _SENTINEL_RE.match(message)
        if match:
            pairs.append((match.group(0), message))
    return pairs


def _prewarm_sentinels(state: McpServerState, caplog, after_thread=None) -> list[str]:
    """Run the pre-warm to completion; return the sentinel tokens it and its builders logged."""
    return [token for token, _ in _run_prewarm(state, caplog, after_thread)]


def _assert_invariants(tokens: list[str]) -> None:
    thread_level = [t for t in tokens if t in _THREAD_TOKENS]
    assert (
        len(thread_level) == 1
    ), f"exactly one thread-level token per run, got: {tokens}"
    after = tokens[tokens.index(thread_level[0]) + 1 :]
    assert all(
        t in (_MODEL_LATE, _MODEL_READY, _GRAPH_LATE, _GRAPH_READY) for t in after
    ), f"only LATE and READY may follow the thread-level token: {tokens}"
    skipped = [t for t in tokens if t in (_MODEL_SKIPPED, _GRAPH_SKIPPED)]
    assert (
        tokens[: len(skipped)] == skipped
    ), f"a stage's SKIPPED comes before every other token: {tokens}"
    for family, ready, failed, deadline, late, skip in (
        (
            "model",
            _MODEL_READY,
            _MODEL_FAILED,
            _MODEL_DEADLINE,
            _MODEL_LATE,
            _MODEL_SKIPPED,
        ),
        (
            "graph",
            _GRAPH_READY,
            _GRAPH_FAILED,
            _GRAPH_DEADLINE,
            _GRAPH_LATE,
            _GRAPH_SKIPPED,
        ),
    ):
        stage = [t for t in tokens if t in (ready, failed, deadline, late, skip)]
        assert stage in (
            [],
            [skip],
            [ready],
            [failed],
            [deadline, late, ready],
            [deadline, failed],
        ), (
            f"the {family} stage must be unreached, be SKIPPED, or end in READY, FAILED, or"
            f" DEADLINE then LATE+READY or FAILED: {tokens}"
        )
    if _DONE in tokens:
        assert not any(
            t.endswith("-FAILED]") for t in tokens
        ), f"DONE beside a failure: {tokens}"


def test_both_stages_succeed(make_state, caplog):
    """Both stages produce a value: one READY each, then DONE."""
    state = make_state()
    state.get_model = AsyncMock(return_value=object())
    state.get_req_graph = AsyncMock(return_value=object())

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [_START, _MODEL_READY, _START, _GRAPH_READY, _DONE]
    _assert_invariants(tokens)


def test_a_failed_model_build_is_not_followed_by_done(make_state, caplog):
    """The reproduction: a failed model build must end in FAILED, never DONE.

    A model build failure reaches ``prewarm`` as ``None``, never as a raise:
    ``LazyAsyncBuilder.get`` catches every build exception and returns ``None``; the builder's own
    thread logs the FAILED line. Graph pre-warm is
    deliberately NOT stubbed -- it runs for real over the empty workspace, which is what shows it
    does not raise on a missing model and therefore that the old ``else: DONE`` was reachable.
    """
    state = make_state()

    def _boom():
        raise RuntimeError("model build failed")

    state._build_model = _boom

    tokens = _prewarm_sentinels(state, caplog)

    assert _MODEL_FAILED in tokens, f"sentinel sequence was: {tokens}"
    assert _MODEL_READY not in tokens, f"sentinel sequence was: {tokens}"
    assert _DONE not in tokens, f"sentinel sequence was: {tokens}"
    assert tokens[-1] == _FAILED, f"sentinel sequence was: {tokens}"
    _assert_invariants(tokens)


def test_graph_returns_none(make_state, caplog):
    """A graph stage that returns None fails the thread and leaves the model READY."""
    state = make_state()
    state.get_model = AsyncMock(return_value=object())
    # Drive the real builder: it, not the pre-warm, logs [INDEX-GRAPH-FAILED] for a None build.
    state._build_requirement_graph = lambda: None

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [_START, _MODEL_READY, _START, _GRAPH_FAILED, _FAILED]
    _assert_invariants(tokens)


def test_a_raise_in_the_model_stage_is_attributed_to_it(make_state, caplog):
    """A raise is attributed to the stage it happened in.

    Without a stage-level token a raising model stage leaves only ``[INDEX-PREWARM]`` behind,
    which a reader takes for "still building" -- forever.
    """
    state = make_state()
    state.get_model = AsyncMock(side_effect=RuntimeError("event loop trouble"))
    state.get_req_graph = AsyncMock(return_value=object())

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [_START, _MODEL_FAILED, _FAILED]
    _assert_invariants(tokens)
    state.get_req_graph.assert_not_called()


def test_a_raise_in_the_graph_stage_leaves_the_model_ready(make_state, caplog):
    """A raise in the graph stage is attributed to the graph, not to the model."""
    state = make_state()
    state.get_model = AsyncMock(return_value=object())
    state.get_req_graph = AsyncMock(side_effect=RuntimeError("graph trouble"))

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [_START, _MODEL_READY, _START, _GRAPH_FAILED, _FAILED]
    _assert_invariants(tokens)


def test_prewarm_disabled_is_skipped_not_done(make_state, caplog):
    """With nothing requested the thread logs SKIPPED -- never DONE, which would claim stages ran.

    Each stage logs its own SKIPPED first, so a reader of the model token never needs the thread's.
    """
    state = make_state(prewarm_model=False, prewarm_graph=False)

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [_MODEL_SKIPPED, _GRAPH_SKIPPED, _SKIPPED]
    _assert_invariants(tokens)


def test_graph_only_prewarm_is_done_without_a_model_token(make_state, caplog):
    """DONE means every REQUESTED stage produced a value.

    With model pre-warm switched off it says nothing about a model, which is why the hooks read
    the model's own tokens and never DONE: here ``[INDEX-MODEL-SKIPPED]``, logged before the graph
    stage starts, so the model reads "off" for the whole graph stage rather than "building".
    """
    state = make_state(prewarm_model=False, prewarm_graph=True)
    state.get_req_graph = AsyncMock(return_value=object())

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [_MODEL_SKIPPED, _START, _GRAPH_READY, _DONE]
    _assert_invariants(tokens)


def test_model_only_prewarm_skips_the_graph_stage(make_state, caplog):
    """The model twin: with graph pre-warm off the graph stage logs SKIPPED and is never started."""
    state = make_state(prewarm_model=True, prewarm_graph=False)
    state.get_model = AsyncMock(return_value=object())
    state.get_req_graph = AsyncMock(return_value=object())

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [_GRAPH_SKIPPED, _START, _MODEL_READY, _DONE]
    _assert_invariants(tokens)
    state.get_req_graph.assert_not_called()


def test_a_skipped_stage_is_logged_before_the_workspace_load(
    make_state, caplog, monkeypatch
):
    """The config decides a stage is off before anything is loaded, so its token comes first.

    The workspace load can take a while on a large tree; a reader that waited for it would show the
    model as "building" in the meantime.
    """
    from ivy_lsp.core.workspace.context import WorkspaceContext

    original = WorkspaceContext.load.__func__
    seen_at_load: list[str] = []

    def _load(cls, root):
        seen_at_load.extend(record.getMessage() for record in caplog.records)
        return original(cls, root)

    monkeypatch.setattr(WorkspaceContext, "load", classmethod(_load))
    state = make_state(prewarm_model=False, prewarm_graph=False)

    _prewarm_sentinels(state, caplog)

    assert any(m.startswith(_MODEL_SKIPPED) for m in seen_at_load), seen_at_load
    assert any(m.startswith(_GRAPH_SKIPPED) for m in seen_at_load), seen_at_load
    assert not any(m.startswith(_SKIPPED) for m in seen_at_load), seen_at_load


def test_every_sentinel_is_a_literal_from_the_vocabulary():
    """Every sentinel in ``prewarm`` is a string literal from the known vocabulary.

    Consumers grep for these tokens, so each must appear verbatim in the source -- a token
    composed at run time is invisible to that grep and to the plugin's parity test. Every token
    closes with ``]``: the hooks match by substring, and the bracket is what stops
    ``[INDEX-PREWARM]`` matching inside a longer tag.
    """
    found = set(_SENTINEL_RE.findall(inspect.getsource(McpServerState.prewarm)))

    assert found == _VOCABULARY


def test_a_model_stage_past_its_deadline_moves_on_and_lands_late(make_state, caplog):
    """The deadline is a reporting deadline: the pre-warm takes "not ready" and does the graph next.

    The thread line says the model is still running past its deadline; after the build is released
    LATE and READY follow the thread line.
    """
    state = make_state()
    state._model_builder._timeout = 0.2
    release = threading.Event()

    def _slow_build():
        assert release.wait(30), "the test never released the model build"
        return object()

    state._build_model = _slow_build
    state.get_req_graph = AsyncMock(return_value=object())

    pairs = _run_prewarm(state, caplog, after_thread=release.set)
    tokens = [token for token, _ in pairs]

    assert tokens == [
        _START,
        _MODEL_DEADLINE,
        _START,
        _GRAPH_READY,
        _FAILED,
        _MODEL_LATE,
        _MODEL_READY,
    ], f"sentinel sequence was: {tokens}"
    thread_line = next(message for token, message in pairs if token == _FAILED)
    assert "model (still running past its reporting deadline)" in thread_line
    assert thread_line.endswith(
        "Pre-warming finished without: model (still running past its reporting deadline)"
    )
    _assert_invariants(tokens)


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

    assert tokens == [_START, _MODEL_READY, _START, _GRAPH_READY, _DONE], tokens
    _assert_invariants(tokens)


def test_an_on_time_model_failure_is_logged_by_the_builder_before_the_thread_line(
    make_state, caplog
):
    """A build that raised in time: the builder's FAILED line, then the thread line naming ``model``."""
    state = make_state()

    def _boom():
        raise RuntimeError("model build failed")

    state._build_model = _boom
    state.get_req_graph = AsyncMock(return_value=object())

    pairs = _run_prewarm(state, caplog)
    tokens = [token for token, _ in pairs]

    assert tokens == [_START, _MODEL_FAILED, _START, _GRAPH_READY, _FAILED], tokens
    assert not any(
        "Model pre-warm returned None" in record.getMessage()
        for record in caplog.records
    ), "the removed 'Model pre-warm returned None' line must not be logged"
    assert (
        pairs[1][1]
        == "[INDEX-MODEL-FAILED] SemanticModel build raised: model build failed"
    )
    assert pairs[-1][1].endswith("Pre-warming finished without: model")
    _assert_invariants(tokens)


def _start_model_build_from_another_caller(state, budget: float):
    """Start the model build the way a tool call does, before the pre-warm reaches the stage."""
    state._model_builder._timeout = budget
    release = threading.Event()

    def _slow_build():
        assert release.wait(30), "the test never released the model build"
        return object()

    state._build_model = _slow_build
    assert asyncio.run(state._model_builder.get_or_wait(0.0)) is None
    # The build is queued until its thread acquires the build lock (68 Q2); wait for that.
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
    """``get()`` answers None at once for a running build; the pre-warm must still wait for it.

    The build has passed no deadline, so the stage ends in READY and the thread in DONE: no
    DEADLINE, and no "still running" text.
    """
    state = make_state()
    release = _start_model_build_from_another_caller(state, budget=30.0)
    state.get_req_graph = AsyncMock(return_value=object())
    threading.Timer(0.5, release.set).start()

    pairs = _run_prewarm(state, caplog)
    tokens = [token for token, _ in pairs]

    assert tokens == [_START, _MODEL_READY, _START, _GRAPH_READY, _DONE], tokens
    assert not any("still running" in message for _, message in pairs)
    _assert_invariants(tokens)


def test_a_build_another_caller_started_that_passes_its_deadline(make_state, caplog):
    """Past its deadline the pre-warm moves on; the thread line carries the "still running" part."""
    state = make_state()
    release = _start_model_build_from_another_caller(state, budget=0.2)
    state.get_req_graph = AsyncMock(return_value=object())

    pairs = _run_prewarm(state, caplog, after_thread=release.set)
    tokens = [token for token, _ in pairs]

    graph_start = len(tokens) - 1 - tokens[::-1].index(_START)
    assert tokens.count(_START) == 2, tokens
    assert tokens.index(_MODEL_DEADLINE) < graph_start, tokens
    assert tokens[graph_start:] == [
        _START,
        _GRAPH_READY,
        _FAILED,
        _MODEL_LATE,
        _MODEL_READY,
    ], tokens
    thread_line = next(message for token, message in pairs if token == _FAILED)
    assert thread_line.endswith(
        "Pre-warming finished without: model (still running past its reporting deadline)"
    )
    _assert_invariants(tokens)


def test_a_graph_stage_past_its_deadline_moves_on_and_lands_late(make_state, caplog):
    """The graph twin of the model case: DEADLINE, the thread line's graph part, then LATE + READY."""
    state = make_state(prewarm_model=False)
    state._graph_builder._timeout = 0.2
    release = threading.Event()

    def _slow_build():
        assert release.wait(30), "the test never released the graph build"
        return object()

    state._build_requirement_graph = _slow_build

    pairs = _run_prewarm(state, caplog, after_thread=release.set)
    tokens = [token for token, _ in pairs]

    assert tokens == [
        _MODEL_SKIPPED,
        _START,
        _GRAPH_DEADLINE,
        _FAILED,
        _GRAPH_LATE,
        _GRAPH_READY,
    ], f"sentinel sequence was: {tokens}"
    thread_line = next(message for token, message in pairs if token == _FAILED)
    assert thread_line.endswith(
        "Pre-warming finished without: graph (still running past its reporting deadline)"
    )
    _assert_invariants(tokens)
