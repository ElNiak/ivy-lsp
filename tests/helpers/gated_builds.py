"""Model and graph builds of a server state that a test holds open.

``tests/conftest.py`` names this module in ``pytest_plugins``, so every test file sees
its fixture, ``gated``.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from ivy_lsp.mcp import server
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState
from tests.helpers.stored_index_load import join_the_load, loading_state


class GatedBuilds:
    """Model and graph builds that block until the test releases them."""

    def __init__(self) -> None:
        self.release = {"model": threading.Event(), "graph": threading.Event()}
        self.started = {"model": threading.Event(), "graph": threading.Event()}
        self.calls = {"model": 0, "graph": 0}
        self.results = {"model": object(), "graph": object()}

    def build(self, kind: str):
        def _build(**_kwargs):
            self.calls[kind] += 1
            self.started[kind].set()
            released = self.release[kind].wait(30)
            assert released, f"the test never released the {kind} build"
            return self.results[kind]

        return _build

    def release_after(self, kind: str, seconds: float) -> None:
        timer = threading.Timer(seconds, self.release[kind].set)
        timer.daemon = True
        timer.start()


@pytest.fixture
def gated(monkeypatch):
    """Gate both builds, released at teardown before the state's threads are joined."""
    fake = GatedBuilds()
    monkeypatch.setattr("ivy_lsp.mcp.server.build_mcp_model", fake.build("model"))
    monkeypatch.setattr(
        "ivy_lsp.mcp.server.build_requirement_graph", fake.build("graph")
    )
    yield fake
    for event in fake.release.values():
        event.set()


def loaded_state(make_state, slow_load) -> tuple[McpServerState, ToolContext]:
    """Build a state and let its stored-index load end.

    Args:
        make_state: The factory that ``make_deferring_state`` gives.
        slow_load: The ``slow_load`` fixture's load.

    Returns:
        ``(state, its tool context)``.
    """
    state, ctx = loading_state(make_state)
    slow_load.release.set()
    join_the_load()
    assert state.stored_index_load.snapshot()["state"] == server.StoredIndexLoad.LOADED
    return state, ctx


def assert_lands(state: McpServerState, gated: GatedBuilds, kind: str) -> None:
    """Release *kind*'s build, wait for it to land, and check it ran once.

    Args:
        state: The server state.
        gated: The ``gated`` fixture's builds.
        kind: ``model`` or ``graph``.
    """
    builder = state._model_builder if kind == "model" else state._graph_builder
    gated.release[kind].set()
    asyncio.run(builder.wait_for_active())
    assert builder.value is gated.results[kind]
    assert gated.calls[kind] == 1
