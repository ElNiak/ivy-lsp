"""Builds a test holds open, and a server state whose builders run them.

``tests/conftest.py`` names this module in ``pytest_plugins``, so every test file sees
its fixture, ``make_budgeted_state``.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from unittest.mock import patch

import pytest

from ivy_lsp.infra.config import get_config, reset_config
from ivy_lsp.mcp.server import McpServerState
from tests.helpers.started_threads import join_builder_threads

BUDGET = 0.2
_SERVER_LOGGER = "ivy_lsp.mcp.server"


class GatedBuild:
    """A synchronous build stub that blocks until ``release`` is set.

    The first call blocks and then returns ``result`` / raises ``exc``; a later call
    returns a fresh object at once, so a test can tell a second build from the first.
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


def state_with_budget(root: str, budget: float | None) -> McpServerState:
    """Build a server state whose two builders have *budget* as reporting deadline.

    The settings file and the variable stop at a floor of 30 s, too long for a test,
    so the state reads a configuration that holds the budget itself.

    Args:
        root: The workspace.
        budget: The deadline in seconds; None keeps the configured one.

    Returns:
        The state.
    """
    cfg = get_config()
    if budget is not None:
        cfg = dataclasses.replace(cfg, model_build_timeout=budget)
    with patch("ivy_lsp.mcp.server.get_config", lambda: cfg):
        return McpServerState(root=root)


@pytest.fixture
def make_budgeted_state(tmp_path, monkeypatch):
    """Build a server state, the pre-warm off and both budgets set to ``BUDGET``.

    A test file that uses it needs an autouse fixture over ``track_started_threads``:
    the teardown joins only the builder threads that it lists.
    """
    states: list[McpServerState] = []

    def _make(budget: float | None = BUDGET) -> McpServerState:
        monkeypatch.setenv("IVY_LSP_PREWARM_MODEL", "0")
        monkeypatch.setenv("IVY_LSP_PREWARM_GRAPH", "0")
        reset_config()
        state = state_with_budget(str(tmp_path), budget)
        states.append(state)
        return state

    yield _make

    join_builder_threads()
    for state in states:
        state._tool_executor.shutdown(wait=False)
    reset_config()


def capture_server_log(caplog) -> None:
    """Capture INFO records, the server's own logger among them."""
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.INFO, logger=_SERVER_LOGGER)
