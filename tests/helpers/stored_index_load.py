"""The MCP process's stored-index load, held open, and the calls made meanwhile.

``tests/conftest.py`` names this module in ``pytest_plugins``, so every test file sees
its fixtures, ``slow_load`` and ``make_deferring_state``.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Coroutine
from typing import Any

import pytest

from ivy_lsp.core.parsing import parser_session
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp import server
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState, create_mcp_app
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.started_threads import wait_for

_OWN_THREADS = ("mcp-prewarm", "-build", "-deadline", "-first-use-load")
_LOAD_THREADS = ("mcp-first-use-load", "mcp-prewarm")


class LoadedContext:
    """A loaded workspace context holding one protocol's stored index."""

    protocol_indexes = {"quic": object()}
    index_refusals: dict[str, str] = {}

    def has_index(self) -> bool:
        return True

    def list_protocols(self) -> list[str]:
        return ["quic"]


# Threads alive when the test started. A build another module leaked into this worker is
# neither joined here nor blamed on the test.
_PRESENT: set[threading.Thread] = set()


def note_present_threads():
    """The body of an autouse fixture that notes the threads alive at a test's start.

    Yields:
        None. The fixture and the functions here join none of those threads.
    """
    _PRESENT.clear()
    _PRESENT.update(threading.enumerate())
    yield
    _PRESENT.clear()


def join_own_threads(names: tuple[str, ...] = _OWN_THREADS) -> None:
    """Join the test's own threads that bear *names*, and fail if one runs on.

    Args:
        names: The first is a thread's whole name; the others are endings of one.
    """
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
        self.context = LoadedContext()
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
    """Swap in a ``WorkspaceContext.load`` the test releases; release it at teardown."""
    fake = _SlowLoad()
    monkeypatch.setattr(
        WorkspaceContext, "load", classmethod(lambda cls, root: fake.load(cls, root))
    )
    yield fake
    fake.release.set()


@pytest.fixture
def make_deferring_state(tmp_path, monkeypatch, slow_load):
    """Build a state whose start defers the load and runs no build of its own.

    A test file that uses it needs an autouse fixture over ``note_present_threads``:
    without it the teardown also joins another test's build, pre-warm and load threads.
    """
    wait_for(lambda: parser_session.build_lock_holder() is None, timeout=10.0)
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
    join_own_threads()
    for state in states:
        state._tool_executor.shutdown(wait=False)
    reset_config()
    assert (
        parser_session.build_lock_holder() is None
    ), "a build was left holding the build lock"


def join_the_load() -> None:
    """Join the threads that load the stored indexes."""
    join_own_threads(names=_LOAD_THREADS)


def start_the_load(
    state: McpServerState, tool_context: ToolContext | None = None
) -> None:
    """Start the stored-index load as a process with both pre-warm options off does.

    Its start reads the manifests and defers the load; the first call that needs the
    stored indexes then starts it. A start that finds
    a protocol with sources but no stored index pre-warms instead, and the load has
    already started. A load the test released beforehand may have ended already.

    Args:
        state: The server state.
        tool_context: What the load fills, besides the state; None fills no other.
    """
    state.prewarm(tool_context=tool_context)
    state.start_load_if_deferred()
    started = state.stored_index_load.snapshot()["state"]
    assert started in ("loading", "loaded", "failed"), started


BOUND = 0.5  # the shortened wait; a call that waits it out returns within LATE
LATE = 2 * BOUND
ROOMY_BOUND = 3.0  # for a load the test ends inside the window
TOOLS_LOGGER = "ivy_lsp.mcp.tools"


def set_bound(monkeypatch, seconds: float) -> None:
    """Shorten a tool call's wait for the load to *seconds*."""
    # raising=False: the red run sets it on code that does not define it yet.
    monkeypatch.setattr(
        server, "STORED_INDEX_LOAD_WAIT_SECONDS", seconds, raising=False
    )


def loading_state(make_state) -> tuple[McpServerState, ToolContext]:
    """Start the stored-index load of a new state.

    Args:
        make_state: The factory that :func:`make_deferring_state` gives.

    Returns:
        ``(state, its tool context)``, the load in progress.
    """
    state = make_state()
    ctx = state.build_tool_context()
    start_the_load(state, ctx)
    assert state.stored_index_load.is_loading()
    return state, ctx


def timed(coro, limit: float = 4 * BOUND):
    """Run *coro* on a fresh loop; return its result and the seconds it took.

    A call that does not return within *limit* fails the test: before the bounded wait,
    a reader during the load blocked until the build landed.

    Args:
        coro: The call.
        limit: Seconds.

    Returns:
        ``(result, seconds)``.
    """

    async def _bounded():
        return await asyncio.wait_for(coro, limit)

    started = time.monotonic()
    try:
        result = asyncio.run(_bounded())
    except asyncio.TimeoutError:
        pytest.fail(f"the call was still waiting after {limit} s")
    return result, time.monotonic() - started


def coverage_diff(ctx: ToolContext) -> Coroutine[Any, Any, dict]:
    """Return a call of ``ivy_coverage``'s diff mode on *ctx*, for the caller to await.

    The app is built here, before the call runs: on a busy machine building it takes
    seconds, which :func:`timed` would count as the call's own.

    Args:
        ctx: The tool context the app serves.

    Returns:
        The call. Awaited, it gives the tool's raw JSON result.
    """
    app = create_mcp_app(ctx)

    async def _call() -> dict:
        result = await app.call_tool("ivy_coverage", {"mode": "diff"})
        return json.loads(extract_text(result))

    return _call()


def _routes(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == TOOLS_LOGGER and "[TOOL-ROUTE]" in r.getMessage()
    ]


def assert_ran_locally(caplog) -> None:
    """Assert that the one coverage call logged a local route, not the sidecar's."""
    routes = _routes(caplog)
    assert len(routes) == 1, routes
    assert routes[0].startswith("[TOOL-ROUTE] ivy_coverage -> local "), routes
