"""A tool call waits at most a bound for a model or graph build, then answers not ready.

After the stored-index load, as during it, a tool call that needs the semantic model or the
requirement graph and finds it not built requests the build, waits for it at most
``server.STORED_INDEX_LOAD_WAIT_SECONDS``, then answers not ready while the build runs on: the
model through ``model_unavailable_response`` (INCOMPLETE ``still_computing``), the graph through
each reader's own not-ready answer. A model reader that finds the build running is answered at
once; a graph reader that finds one running waits on it up to the bound. The pre-warm is not
bounded (``test_mcp_prewarm_sentinels.py``). A Language Server's sidecar answers at once with the
server's own model and graph.

The tests shorten the bound and gate the builds, so nothing waits real minutes. The graph
helper is imported inside each test that calls it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from unittest.mock import MagicMock

import pytest

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp import server
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState
from ivy_lsp.mcp.tools._helpers import (
    get_model_if_ready,
    get_model_or_error,
    model_unavailable_response,
)
from tests.helpers.mcp_helpers import extract_text
from tests.test_coverage_scope_reading import FRAME, _app_with_graph, quic_workspace
from tests.test_mcp_stored_index_load import (
    _BOUND,
    _LATE,
    _ROOMY_BOUND,
    _TOOLS_LOGGER,
    _assert_ran_locally,
    _coverage_diff,
    _join_prewarm,
    _loading,
    _note_present_threads,
    _set_bound,
    _timed,
    make_state,
    slow_load,
)

pytestmark = pytest.mark.unit

# Imported fixtures register under the names they are bound to here; listed so linters
# keep them.
_FIXTURES = (_note_present_threads, make_state, quic_workspace, slow_load)

_BUILDING = "Semantic model is currently building"


class _GatedBuilds:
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
    """Gate both builds; release them at teardown, before the state's threads are joined."""
    fake = _GatedBuilds()
    monkeypatch.setattr("ivy_lsp.mcp.server.build_mcp_model", fake.build("model"))
    monkeypatch.setattr(
        "ivy_lsp.mcp.server.build_requirement_graph", fake.build("graph")
    )
    yield fake
    for event in fake.release.values():
        event.set()


def _loaded(make_state, slow_load) -> tuple[McpServerState, ToolContext]:
    """Return a state whose stored-index load has ended, and its tool context."""
    state, ctx = _loading(make_state)
    slow_load.release.set()
    _join_prewarm()
    assert state.stored_index_load.snapshot()["state"] == server.StoredIndexLoad.LOADED
    return state, ctx


def _assert_building(payload: dict, tool: str = "ivy_coverage") -> None:
    assert payload["message"] == _BUILDING
    assert payload["outcome"]["status"] == oc.INCOMPLETE
    assert payload["outcome"]["reason"] == "still_computing"
    assert payload["outcome"]["tool"] == tool


def _lands(state: McpServerState, gated: _GatedBuilds, kind: str) -> None:
    """Release *kind*'s build, wait for it to land, and check it ran once."""
    builder = state._model_builder if kind == "model" else state._graph_builder
    gated.release[kind].set()
    asyncio.run(builder.wait_for_active())
    assert builder.value is gated.results[kind]
    assert gated.calls[kind] == 1


# --- the model ------------------------------------------------------------------------


def test_after_the_load_the_model_starter_is_told_it_is_building_within_the_bound(
    make_state, slow_load, gated, monkeypatch
):
    _set_bound(monkeypatch, _BOUND)
    state, ctx = _loaded(make_state, slow_load)

    (model, payload), took = _timed(get_model_or_error(ctx, "ivy_coverage"))

    assert model is None
    _assert_building(payload)
    assert _BOUND * 0.8 <= took < _LATE, took
    _lands(state, gated, "model")


def test_after_the_load_get_model_if_ready_answers_none_within_the_bound(
    make_state, slow_load, gated, monkeypatch
):
    _set_bound(monkeypatch, _BOUND)
    state, ctx = _loaded(make_state, slow_load)

    model, took = _timed(get_model_if_ready(ctx))

    assert model is None
    assert _BOUND * 0.8 <= took < _LATE, took
    _lands(state, gated, "model")


def test_after_the_load_a_coverage_diff_is_told_the_model_is_building_within_the_bound(
    make_state, slow_load, gated, monkeypatch, caplog
):
    _set_bound(monkeypatch, _BOUND)
    caplog.set_level(logging.DEBUG, logger=_TOOLS_LOGGER)
    state, ctx = _loaded(make_state, slow_load)

    payload, took = _timed(_coverage_diff(ctx))

    _assert_ran_locally(caplog)
    _assert_building(payload)
    assert _BOUND * 0.8 <= took < _LATE, took
    _lands(state, gated, "model")


def test_a_model_build_that_lands_inside_the_bound_answers_the_starter(
    make_state, slow_load, gated, monkeypatch
):
    _set_bound(monkeypatch, _ROOMY_BOUND)
    state, ctx = _loaded(make_state, slow_load)
    gated.release_after("model", 0.2)

    (model, payload), took = _timed(get_model_or_error(ctx, "ivy_coverage"), 10.0)

    assert payload is None
    assert model is gated.results["model"]
    assert took < _ROOMY_BOUND, took
    assert gated.calls["model"] == 1


def test_a_model_reader_that_finds_the_build_running_is_told_so_at_once(
    make_state, slow_load, gated, monkeypatch
):
    _set_bound(monkeypatch, _BOUND)
    state, ctx = _loaded(make_state, slow_load)
    assert asyncio.run(state.get_model_or_none(timeout=0)) is None
    assert gated.started["model"].wait(5)

    (model, payload), took = _timed(get_model_or_error(ctx, "ivy_coverage"))

    assert model is None
    _assert_building(payload)
    assert took < 0.2, took
    _lands(state, gated, "model")


def test_the_methods_the_pre_warm_calls_wait_past_the_bound(
    make_state, slow_load, gated, monkeypatch
):
    """The pre-warm's own reads wait for their builds to land: the bound is the tool calls'."""
    _set_bound(monkeypatch, _BOUND)
    state, _ = _loaded(make_state, slow_load)
    gated.release_after("model", 3 * _BOUND)
    model, model_took = _timed(state.get_model(), 10.0)
    gated.release_after("graph", 3 * _BOUND)
    graph, graph_took = _timed(state.get_req_graph(), 10.0)

    assert model is gated.results["model"]
    assert model_took >= 2 * _BOUND, model_took
    assert graph is gated.results["graph"]
    assert graph_took >= 2 * _BOUND, graph_took
    assert gated.calls == {"model": 1, "graph": 1}


def test_the_building_note_names_no_fixed_duration(tmp_path):
    ctx = ToolContext(root=str(tmp_path))
    ctx.get_model_status = lambda: {"state": "building"}

    payload = model_unavailable_response(ctx, tool="ivy_coverage")

    assert payload["note"] == (
        "The model is being built. A protocol without a usable stored index is rebuilt "
        "from its source files, which takes seconds for a small protocol and can take "
        "more than ten minutes for the largest. Try again shortly."
    )


# --- the graph ------------------------------------------------------------------------


def test_after_the_load_the_graph_starter_gets_none_within_the_bound(
    make_state, slow_load, gated, monkeypatch
):
    from ivy_lsp.mcp.tools._helpers import get_req_graph_within_build_wait

    _set_bound(monkeypatch, _BOUND)
    state, ctx = _loaded(make_state, slow_load)

    graph, took = _timed(get_req_graph_within_build_wait(ctx))

    assert graph is None
    assert _BOUND * 0.8 <= took < _LATE, took
    _lands(state, gated, "graph")


def test_a_graph_reader_that_finds_the_build_running_waits_at_most_the_bound(
    make_state, slow_load, gated, monkeypatch
):
    from ivy_lsp.mcp.tools._helpers import get_req_graph_within_build_wait

    _set_bound(monkeypatch, _BOUND)
    state, ctx = _loaded(make_state, slow_load)
    assert asyncio.run(state._graph_builder.get_or_wait(0)) is None
    assert gated.started["graph"].wait(5)

    graph, took = _timed(get_req_graph_within_build_wait(ctx))

    assert graph is None
    assert _BOUND * 0.8 <= took < _LATE, took
    _lands(state, gated, "graph")


def test_a_graph_build_queued_behind_the_model_build_answers_none_within_the_bound(
    make_state, slow_load, gated, monkeypatch
):
    from ivy_lsp.mcp.tools._helpers import get_req_graph_within_build_wait

    _set_bound(monkeypatch, _BOUND)
    state, ctx = _loaded(make_state, slow_load)
    assert asyncio.run(state.get_model_or_none(timeout=0)) is None
    assert gated.started["model"].wait(5)

    graph, took = _timed(get_req_graph_within_build_wait(ctx))

    assert graph is None
    assert _BOUND * 0.8 <= took < _LATE, took
    assert gated.calls["graph"] == 0, "the graph build ran beside the model build"
    _lands(state, gated, "model")
    _lands(state, gated, "graph")


def test_the_viz_proxy_answers_no_graph_within_the_bound_for_a_longer_build(
    make_state, slow_load, gated, monkeypatch
):
    _set_bound(monkeypatch, _BOUND)
    state, _ = _loaded(make_state, slow_load)

    proxy, took = _timed(state.make_viz_server_proxy())

    assert proxy.indexer.requirement_graph is None
    assert _BOUND * 0.8 <= took < _LATE, took
    _lands(state, gated, "graph")


@pytest.mark.asyncio
async def test_the_diagnostics_coverage_layer_reads_the_bounded_graph(
    quic_workspace, monkeypatch
):
    graph = object()
    seen: list = []

    def _hints(read_graph, abs_path):
        seen.append(read_graph)
        return []

    monkeypatch.setattr("ivy_lsp.core.coverage_hints.compute_coverage_hints", _hints)
    app, _ = _app_with_graph(quic_workspace, graph)

    result = await app.call_tool(
        "ivy_diagnostics", {"relative_path": FRAME, "layers": ["coverage"]}
    )
    reply = json.loads(extract_text(result))

    assert seen == [graph]
    assert not [e for e in reply["layer_errors"] if e["layer"] == "coverage"], reply


@pytest.mark.asyncio
async def test_gaps_reads_the_bounded_graph_when_no_manifest_or_model_names_a_requirement(
    tmp_path,
):
    from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
    from ivy_lsp.core.semantic.nodes import RfcRequirement
    from tests.test_coverage_scope_reading import _gaps_app

    graph = RequirementGraph()
    graph.add_rfc_requirement(
        RfcRequirement(
            id="rfc9000:4.1",
            rfc="RFC9000",
            section="4.1",
            text="A receiver MUST NOT renege on an advertisement.",
            level="MUST NOT",
        )
    )
    app, _ = _gaps_app(tmp_path.resolve(), graph)

    result = await app.call_tool("ivy_coverage", {"mode": "gaps"})
    data = json.loads(extract_text(result))

    assert [r["id"] for r in data["uncoveredRfcRequirements"]] == ["rfc9000:4.1"], data


# --- a Language Server's sidecar --------------------------------------------------------


def test_a_sidecar_context_answers_at_once_with_the_servers_model_and_graph(tmp_path):
    from ivy_lsp.mcp.tools._helpers import get_req_graph_within_build_wait

    model, graph = object(), object()
    lsp_server = MagicMock()
    lsp_server._workspace_context = None
    lsp_server._semantic_model = model
    lsp_server._indexer._workspace_root = str(tmp_path)
    lsp_server._indexer.requirement_graph = graph
    ctx = ToolContext.from_lsp_server(lsp_server)

    async def _reads():
        return (
            await ctx.get_model_or_none(5.0),
            await ctx.get_req_graph_or_none(5.0),
            await get_model_or_error(ctx, "ivy_coverage"),
            await get_req_graph_within_build_wait(ctx),
        )

    started = time.monotonic()
    answers = asyncio.run(_reads())

    assert answers == (model, graph, (model, None), graph)
    assert time.monotonic() - started < 0.2
