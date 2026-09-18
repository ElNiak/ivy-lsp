"""Pin the readiness sentinels ``McpServerState.prewarm`` writes to the MCP log.

The panther-ivy-plugin hooks ``mcp/indexing-ready.py`` and ``mcp/indexing-wait.py`` poll the MCP
log for these tokens to decide whether a semantic model exists. A token that is logged on two
different outcomes cannot be read: ``[INDEX-MODEL-READY]`` was logged for a pre-warmed model *and*
for ``Model pre-warm returned None``, and ``[MCP-PREWARM-DONE]`` sat in the ``try``'s ``else`` and so
followed that failure line too. The hooks discriminated on message prose to cope, which is the
coupling these tests exist to keep out.

The vocabulary has three levels, and **one token asserts one outcome**:

* start  -- ``[INDEX-PREWARM]``: a stage, or the thread, is starting. Never an outcome.
* stage  -- ``[INDEX-MODEL-READY]`` / ``[INDEX-MODEL-FAILED]`` and the ``GRAPH`` pair: exactly one
  per requested stage that was reached.
* thread -- ``[MCP-PREWARM-SKIPPED]`` / ``[MCP-PREWARM-DONE]`` / ``[MCP-PREWARM-FAILED]``: exactly
  one per run.
"""

from __future__ import annotations

import inspect
import logging
import re
import threading
from unittest.mock import AsyncMock

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp.server import McpServerState

_PREWARM_THREAD = "mcp-prewarm"
_SENTINEL_RE = re.compile(r"\[(?:INDEX-[A-Z-]+|MCP-PREWARM-[A-Z]+)\]")

_START = "[INDEX-PREWARM]"
_MODEL_READY = "[INDEX-MODEL-READY]"
_MODEL_FAILED = "[INDEX-MODEL-FAILED]"
_GRAPH_READY = "[INDEX-GRAPH-READY]"
_GRAPH_FAILED = "[INDEX-GRAPH-FAILED]"
_SKIPPED = "[MCP-PREWARM-SKIPPED]"
_DONE = "[MCP-PREWARM-DONE]"
_FAILED = "[MCP-PREWARM-FAILED]"

_THREAD_TOKENS = (_SKIPPED, _DONE, _FAILED)
_VOCABULARY = {
    _START,
    _MODEL_READY,
    _MODEL_FAILED,
    _GRAPH_READY,
    _GRAPH_FAILED,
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


def _prewarm_sentinels(state: McpServerState, caplog) -> list[str]:
    """Run the pre-warm to completion; return the sentinel tokens its thread logged, in order.

    Only the ``mcp-prewarm`` thread's records are read: ``prewarm()`` also logs one start line from
    the calling thread *after* starting the worker, so its position among the worker's lines is a
    race, not a property.
    """
    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.server"):
        state.prewarm()
        for thread in threading.enumerate():
            if thread.name == _PREWARM_THREAD:
                thread.join(timeout=120)
                assert not thread.is_alive(), "pre-warm thread did not finish"
    tokens = []
    for record in caplog.records:
        if record.threadName != _PREWARM_THREAD:
            continue
        match = _SENTINEL_RE.match(record.getMessage())
        if match:
            tokens.append(match.group(0))
    return tokens


def _assert_invariants(tokens: list[str]) -> None:
    thread_level = [t for t in tokens if t in _THREAD_TOKENS]
    assert (
        len(thread_level) == 1
    ), f"exactly one thread-level token per run, got: {tokens}"
    assert (
        tokens[-1] == thread_level[0]
    ), f"the thread-level token is the last word: {tokens}"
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
    ``LazyAsyncBuilder.get`` catches every build exception and returns ``None``. Graph pre-warm is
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
    state.get_req_graph = AsyncMock(return_value=None)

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
    """With nothing requested the thread logs SKIPPED -- never DONE, which would claim stages ran."""
    state = make_state(prewarm_model=False, prewarm_graph=False)

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [_SKIPPED]
    _assert_invariants(tokens)


def test_graph_only_prewarm_is_done_without_a_model_token(make_state, caplog):
    """DONE means every REQUESTED stage produced a value.

    With model pre-warm switched off it says nothing about a model, which is why the hooks read
    ``[INDEX-MODEL-READY]`` and never DONE.
    """
    state = make_state(prewarm_model=False, prewarm_graph=True)
    state.get_req_graph = AsyncMock(return_value=object())

    tokens = _prewarm_sentinels(state, caplog)

    assert tokens == [_START, _GRAPH_READY, _DONE]
    _assert_invariants(tokens)


def test_every_sentinel_is_a_literal_from_the_vocabulary():
    """Every sentinel in ``prewarm`` is a string literal from the known vocabulary.

    Consumers grep for these tokens, so each must appear verbatim in the source -- a token
    composed at run time is invisible to that grep and to the plugin's parity test. Every token
    closes with ``]``: the hooks match by substring, and the bracket is what stops
    ``[INDEX-PREWARM]`` matching inside a longer tag.
    """
    found = set(_SENTINEL_RE.findall(inspect.getsource(McpServerState.prewarm)))

    assert found == _VOCABULARY
