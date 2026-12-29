"""The MCP pre-warm run to its end, and the sentinel tokens that it logs.

``tests/conftest.py`` names this module in ``pytest_plugins``, so every test file sees
its fixture, ``make_prewarm_state``.
"""

from __future__ import annotations

import logging
import re
import threading

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp.server import McpServerState
from tests.helpers.lazy_builds import state_with_budget
from tests.helpers.started_threads import STARTED

PREWARM_THREAD = "mcp-prewarm"
SENTINEL_RE = re.compile(r"\[(?:INDEX-[A-Z-]+|MCP-PREWARM-[A-Z]+)\]")
START = "[INDEX-PREWARM]"
MODEL_READY = "[INDEX-MODEL-READY]"
MODEL_FAILED = "[INDEX-MODEL-FAILED]"
GRAPH_READY = "[INDEX-GRAPH-READY]"
GRAPH_FAILED = "[INDEX-GRAPH-FAILED]"
MODEL_SKIPPED = "[INDEX-MODEL-SKIPPED]"
GRAPH_SKIPPED = "[INDEX-GRAPH-SKIPPED]"
SKIPPED = "[MCP-PREWARM-SKIPPED]"
DONE = "[MCP-PREWARM-DONE]"
FAILED = "[MCP-PREWARM-FAILED]"
MODEL_DEADLINE = "[INDEX-MODEL-DEADLINE]"
MODEL_LATE = "[INDEX-MODEL-LATE]"
GRAPH_DEADLINE = "[INDEX-GRAPH-DEADLINE]"
GRAPH_LATE = "[INDEX-GRAPH-LATE]"
_BUILDER_THREAD_SUFFIXES = ("-build", "-deadline")
_THREAD_TOKENS = (SKIPPED, DONE, FAILED)


@pytest.fixture
def make_prewarm_state(tmp_path, monkeypatch):
    """Build a server state over an empty workspace with the pre-warm switches set.

    A test file that uses it needs an autouse fixture over ``track_started_threads``:
    the teardown joins no thread, and ``run_prewarm`` joins only those that it lists.
    """
    states: list[McpServerState] = []

    def _make(
        *,
        prewarm_model: bool = True,
        prewarm_graph: bool = True,
        budget: float | None = None,
    ) -> McpServerState:
        monkeypatch.setenv("IVY_LSP_PREWARM_MODEL", "1" if prewarm_model else "0")
        monkeypatch.setenv("IVY_LSP_PREWARM_GRAPH", "1" if prewarm_graph else "0")
        reset_config()
        state = state_with_budget(str(tmp_path), budget)
        states.append(state)
        return state

    yield _make

    for state in states:
        state._tool_executor.shutdown(wait=False)
    reset_config()


def _builder_threads() -> list[threading.Thread]:
    return [t for t in STARTED if t.name.endswith(_BUILDER_THREAD_SUFFIXES)]


def run_prewarm(
    state: McpServerState, caplog, after_thread=None
) -> list[tuple[str, str]]:
    """Run the pre-warm to completion; return ``(token, message)`` pairs, in log order.

    Reads the ``mcp-prewarm`` thread's records AND the builders' threads
    (``...-build``, ``...-deadline``), which log DEADLINE / LATE / READY / FAILED
    themselves. Only the calling thread is excluded: ``prewarm()`` logs one start line
    from it *after* starting the worker, so its position among the worker's lines is a
    race, not a property. The builder threads are joined before anything is read.

    Args:
        state: The server state. The test tracks its threads
            (``tests/helpers/started_threads.py``).
        caplog: The test's ``caplog``.
        after_thread: Runs once the pre-warm thread has ended (a test releases a
            still-running build there); None runs nothing.

    Returns:
        The pairs.
    """
    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.server"):
        caplog.set_level(logging.INFO)
        state.prewarm()
        for thread in list(STARTED):
            if thread.name == PREWARM_THREAD:
                thread.join(timeout=120)
                assert not thread.is_alive(), "pre-warm thread did not finish"
        if after_thread is not None:
            after_thread()
        for thread in _builder_threads():
            thread.join(timeout=120)
            assert not thread.is_alive(), f"{thread.name} did not finish"
    own = {t.ident for t in STARTED}
    pairs = []
    for record in caplog.records:
        if record.thread not in own:
            continue
        message = record.getMessage()
        match = SENTINEL_RE.match(message)
        if match:
            pairs.append((match.group(0), message))
    return pairs


def assert_invariants(tokens: list[str]) -> None:
    """Assert what holds of every run: one thread-level token, and each stage's order.

    Args:
        tokens: The run's tokens, in log order.
    """
    thread_level = [t for t in tokens if t in _THREAD_TOKENS]
    assert (
        len(thread_level) == 1
    ), f"exactly one thread-level token per run, got: {tokens}"
    after = tokens[tokens.index(thread_level[0]) + 1 :]
    assert all(
        t in (MODEL_LATE, MODEL_READY, GRAPH_LATE, GRAPH_READY) for t in after
    ), f"only LATE and READY may follow the thread-level token: {tokens}"
    skipped = [t for t in tokens if t in (MODEL_SKIPPED, GRAPH_SKIPPED)]
    assert (
        tokens[: len(skipped)] == skipped
    ), f"a stage's SKIPPED comes before every other token: {tokens}"
    for family, ready, failed, deadline, late, skip in (
        (
            "model",
            MODEL_READY,
            MODEL_FAILED,
            MODEL_DEADLINE,
            MODEL_LATE,
            MODEL_SKIPPED,
        ),
        (
            "graph",
            GRAPH_READY,
            GRAPH_FAILED,
            GRAPH_DEADLINE,
            GRAPH_LATE,
            GRAPH_SKIPPED,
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
            f"the {family} stage must be unreached, be SKIPPED, or end in READY, "
            f"FAILED, or DEADLINE then LATE+READY or FAILED: {tokens}"
        )
    if DONE in tokens:
        assert not any(
            t.endswith("-FAILED]") for t in tokens
        ), f"DONE beside a failure: {tokens}"
