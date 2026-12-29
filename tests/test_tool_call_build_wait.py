"""A tool call waits at most a bound for a model or graph build, then answers not ready.

After the stored-index load, as during it, a tool call that needs the semantic model or
the requirement graph and finds it not built requests the build, waits for it at most
``server.STORED_INDEX_LOAD_WAIT_SECONDS``, then answers not ready while the build runs
on: the model through ``model_unavailable_response`` (INCOMPLETE ``still_computing``),
the graph through each reader's own not-ready answer. A model or graph reader that finds
the build running is answered at once. The pre-warm is not bounded
(``test_mcp_prewarm_sentinels.py``). A Language Server's sidecar, once the server has
initialised, answers at once with the server's own model and graph.

The tests shorten the bound and gate the builds, so nothing waits real minutes. The
graph helper is imported inside each test that calls it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from unittest.mock import MagicMock

import pytest

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools._helpers import (
    get_model_if_ready,
    get_model_or_error,
    model_unavailable_response,
)
from tests.helpers.gated_builds import assert_lands, loaded_state
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.quic_coverage import FRAME, app_with_graph
from tests.helpers.stored_index_load import (
    BOUND,
    LATE,
    ROOMY_BOUND,
    TOOLS_LOGGER,
    assert_ran_locally,
    coverage_diff,
    note_present_threads,
    set_bound,
    timed,
)

pytestmark = pytest.mark.unit

_BUILDING = "Semantic model is currently building"


@pytest.fixture
def quic_workspace(quic_coverage_workspace):
    """The quic folder of ``tests/helpers/quic_coverage.py``."""
    return quic_coverage_workspace


@pytest.fixture(autouse=True)
def _note_present_threads():
    yield from note_present_threads()


@pytest.fixture
def make_state(make_deferring_state):
    """The state factory of ``tests/helpers/stored_index_load.py``."""
    return make_deferring_state


def _assert_building(payload: dict, tool: str = "ivy_coverage") -> None:
    assert payload["message"] == _BUILDING
    assert payload["outcome"]["status"] == oc.INCOMPLETE
    assert payload["outcome"]["reason"] == "still_computing"
    assert payload["outcome"]["tool"] == tool


# --- the model ------------------------------------------------------------------------


def test_after_the_load_the_model_starter_is_told_it_is_building_within_the_bound(
    make_state, slow_load, gated, monkeypatch
):
    set_bound(monkeypatch, BOUND)
    state, ctx = loaded_state(make_state, slow_load)

    (model, payload), took = timed(get_model_or_error(ctx, "ivy_coverage"))

    assert model is None
    _assert_building(payload)
    assert BOUND * 0.8 <= took < LATE, took
    assert_lands(state, gated, "model")


def test_after_the_load_get_model_if_ready_answers_none_within_the_bound(
    make_state, slow_load, gated, monkeypatch
):
    set_bound(monkeypatch, BOUND)
    state, ctx = loaded_state(make_state, slow_load)

    model, took = timed(get_model_if_ready(ctx))

    assert model is None
    assert BOUND * 0.8 <= took < LATE, took
    assert_lands(state, gated, "model")


def test_after_the_load_a_coverage_diff_is_told_the_model_is_building_within_the_bound(
    make_state, slow_load, gated, monkeypatch, caplog
):
    set_bound(monkeypatch, BOUND)
    caplog.set_level(logging.DEBUG, logger=TOOLS_LOGGER)
    state, ctx = loaded_state(make_state, slow_load)

    payload, took = timed(coverage_diff(ctx))

    assert_ran_locally(caplog)
    _assert_building(payload)
    assert BOUND * 0.8 <= took < LATE, took
    assert_lands(state, gated, "model")


def test_a_model_build_that_lands_inside_the_bound_answers_the_starter(
    make_state, slow_load, gated, monkeypatch
):
    set_bound(monkeypatch, ROOMY_BOUND)
    state, ctx = loaded_state(make_state, slow_load)
    gated.release_after("model", 0.2)

    (model, payload), took = timed(get_model_or_error(ctx, "ivy_coverage"), 10.0)

    assert payload is None
    assert model is gated.results["model"]
    assert took < ROOMY_BOUND, took
    assert gated.calls["model"] == 1


def test_a_model_reader_that_finds_the_build_running_is_told_so_at_once(
    make_state, slow_load, gated, monkeypatch
):
    set_bound(monkeypatch, BOUND)
    state, ctx = loaded_state(make_state, slow_load)
    assert asyncio.run(state.get_model_or_none(timeout=0)) is None
    assert gated.started["model"].wait(5)

    (model, payload), took = timed(get_model_or_error(ctx, "ivy_coverage"))

    assert model is None
    _assert_building(payload)
    assert took < 0.2, took
    assert_lands(state, gated, "model")


def test_the_methods_the_pre_warm_calls_wait_past_the_bound(
    make_state, slow_load, gated, monkeypatch
):
    """The pre-warm's own reads wait for their builds: the bound is the tool calls'."""
    set_bound(monkeypatch, BOUND)
    state, _ = loaded_state(make_state, slow_load)
    gated.release_after("model", 3 * BOUND)
    model, model_took = timed(state.get_model(), 10.0)
    gated.release_after("graph", 3 * BOUND)
    graph, graph_took = timed(state.get_req_graph(), 10.0)

    assert model is gated.results["model"]
    assert model_took >= 2 * BOUND, model_took
    assert graph is gated.results["graph"]
    assert graph_took >= 2 * BOUND, graph_took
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

    set_bound(monkeypatch, BOUND)
    state, ctx = loaded_state(make_state, slow_load)

    graph, took = timed(get_req_graph_within_build_wait(ctx))

    assert graph is None
    assert BOUND * 0.8 <= took < LATE, took
    assert_lands(state, gated, "graph")


def test_a_graph_reader_that_finds_the_build_running_is_told_so_at_once(
    make_state, slow_load, gated, monkeypatch
):
    from ivy_lsp.mcp.tools._helpers import get_req_graph_within_build_wait

    set_bound(monkeypatch, BOUND)
    state, ctx = loaded_state(make_state, slow_load)
    assert asyncio.run(state._graph_builder.get_or_wait(0)) is None
    assert gated.started["graph"].wait(5)

    graph, took = timed(get_req_graph_within_build_wait(ctx))

    assert graph is None
    assert took < 0.2, took
    assert_lands(state, gated, "graph")


def test_a_graph_build_queued_behind_the_model_build_answers_none_within_the_bound(
    make_state, slow_load, gated, monkeypatch
):
    from ivy_lsp.mcp.tools._helpers import get_req_graph_within_build_wait

    set_bound(monkeypatch, BOUND)
    state, ctx = loaded_state(make_state, slow_load)
    assert asyncio.run(state.get_model_or_none(timeout=0)) is None
    assert gated.started["model"].wait(5)

    graph, took = timed(get_req_graph_within_build_wait(ctx))

    assert graph is None
    assert BOUND * 0.8 <= took < LATE, took
    assert gated.calls["graph"] == 0, "the graph build ran beside the model build"
    assert_lands(state, gated, "model")
    assert_lands(state, gated, "graph")


def test_the_viz_proxy_answers_no_graph_within_the_bound_for_a_longer_build(
    make_state, slow_load, gated, monkeypatch
):
    set_bound(monkeypatch, BOUND)
    state, _ = loaded_state(make_state, slow_load)

    proxy, took = timed(state.make_viz_server_proxy())

    assert proxy.indexer.requirement_graph is None
    assert BOUND * 0.8 <= took < LATE, took
    assert_lands(state, gated, "graph")


# --- ivy_visualize --------------------------------------------------------------------

#: Each view of ``ivy_visualize`` and the empty reply of a graph that is not ready.
_EMPTY_VIEWS = {
    "dependencies": {"nodes": [], "edges": []},
    "state_machine": {"nodes": [], "transitions": []},
    "layers": {"layers": []},
    "summary": {
        "rows": [],
        "totals": {
            "actions": 0,
            "requirements": 0,
            "stateVars": 0,
            "rfcTagsCovered": 0,
            "rfcTagsTotal": 0,
        },
    },
    "requirements": {"actions": [], "modelReady": False},
}

_NOT_EMPTY = "No view was made -- this is not an empty model."

_every_view = pytest.mark.parametrize("mode", sorted(_EMPTY_VIEWS))


def _visualize(ctx, mode: str, **arguments) -> dict:
    """The raw answer of ``ivy_visualize(mode=mode)`` on *ctx*."""
    call = {"mode": mode, **arguments}
    app = create_mcp_app(ctx)
    return json.loads(extract_text(asyncio.run(app.call_tool("ivy_visualize", call))))


def _assert_no_view(reply: dict, mode: str, status: str, reason: str, why: str):
    assert reply.get("success") is False, reply
    assert reply["outcome"]["status"] == status, reply["outcome"]
    assert reply["outcome"]["reason"] == reason
    assert reply["outcome"]["tool"] == "ivy_visualize"
    assert reply["outcome"]["detail"] == reply["message"]
    assert reply["message"].startswith(why), reply["message"]
    assert _NOT_EMPTY in reply["message"]
    assert {key: reply[key] for key in _EMPTY_VIEWS[mode]} == _EMPTY_VIEWS[mode]
    if "hint" in reply:
        assert status == oc.INCOMPLETE, "it says that repeating the call is enough"
        assert "Repeating the same call is enough" in reply["hint"]


@_every_view
def test_a_view_of_a_graph_still_building_says_so(
    make_state, slow_load, gated, monkeypatch, mode
):
    set_bound(monkeypatch, BOUND)
    state, ctx = loaded_state(make_state, slow_load)

    first = _visualize(ctx, mode)
    second = _visualize(ctx, mode)

    for reply in (first, second):
        _assert_no_view(
            reply,
            mode,
            oc.INCOMPLETE,
            "still_computing",
            "The requirement graph is still building.",
        )
    assert_lands(state, gated, "graph")


@_every_view
def test_a_view_of_a_graph_whose_build_failed_says_so(
    make_state, slow_load, gated, monkeypatch, mode
):
    set_bound(monkeypatch, ROOMY_BOUND)
    _, ctx = loaded_state(make_state, slow_load)
    gated.results["graph"] = None
    gated.release["graph"].set()

    _assert_no_view(
        _visualize(ctx, mode),
        mode,
        oc.ERROR,
        "model_not_ready",
        "The requirement graph's build failed: ",
    )


@_every_view
def test_the_same_view_asked_again_shows_the_graph(
    make_state, slow_load, gated, monkeypatch, mode
):
    from ivy_lsp.core.analysis.requirement_graph import RequirementGraph

    set_bound(monkeypatch, BOUND)
    state, ctx = loaded_state(make_state, slow_load)
    gated.results["graph"] = RequirementGraph()

    assert _visualize(ctx, mode)["outcome"]["status"] == oc.INCOMPLETE
    assert_lands(state, gated, "graph")

    again = _visualize(ctx, mode)
    assert "outcome" not in again, again
    assert "message" not in again


@_every_view
def test_a_view_says_so_while_a_language_server_fills_its_graph(tmp_path, mode):
    """Its indexer holds an empty graph from the start of its initialisation."""
    from ivy_lsp.core.analysis.requirement_graph import RequirementGraph

    lsp_server = MagicMock()
    lsp_server.workspace_context = None
    lsp_server.initializing = True
    lsp_server.indexer.workspace_root = str(tmp_path)
    lsp_server.indexer.requirement_graph = RequirementGraph()

    _assert_no_view(
        _visualize(ToolContext.from_lsp_server(lsp_server), mode),
        mode,
        oc.INCOMPLETE,
        "still_computing",
        "The requirement graph is still building.",
    )


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize(
    ("mode", "argument"),
    [(mode, "relative_path") for mode in sorted(_EMPTY_VIEWS)]
    + [("requirements", "action_file")],
)
def test_a_view_of_one_file_waits_for_a_language_servers_deep_index(
    tmp_path, mode, argument, closed
):
    """The test scopes are built once it ends; until then the file scopes nothing.

    A view that names no file takes no scope, so it is given meanwhile.
    """
    from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
    from ivy_lsp.core.indexer.workspace_indexer import DeepIndexWindow

    (tmp_path / "a_test.ivy").write_text("#lang ivy1.7\n")
    lsp_server = MagicMock()
    lsp_server.workspace_context = None
    lsp_server.initializing = False
    lsp_server.indexer.workspace_root = str(tmp_path)
    lsp_server.indexer.requirement_graph = RequirementGraph()
    lsp_server.indexer.deep_index_window = lambda: DeepIndexWindow(
        run=1,
        open=not closed,
        files=frozenset(),
        attempted=frozenset(),
        reread=4 if closed else 1,
        of=4,
    )
    ctx = ToolContext.from_lsp_server(lsp_server)

    assert "outcome" not in _visualize(ctx, mode)
    reply = _visualize(ctx, mode, **{argument: "a_test.ivy"})
    if closed:
        assert "outcome" not in reply, reply
    else:
        _assert_no_view(
            reply, mode, oc.INCOMPLETE, "still_computing", "The deep index is still"
        )


@pytest.mark.asyncio
async def test_the_diagnostics_coverage_layer_reads_the_bounded_graph(
    quic_workspace, monkeypatch
):
    graph = object()
    seen: list = []

    def _hints(read_graph, abs_path, **_basis):
        seen.append(read_graph)
        return []

    monkeypatch.setattr("ivy_lsp.core.coverage_hints.compute_coverage_hints", _hints)
    app, _ = app_with_graph(quic_workspace, graph)

    result = await app.call_tool(
        "ivy_diagnostics", {"relative_path": FRAME, "layers": ["coverage"]}
    )
    reply = json.loads(extract_text(result))

    assert seen == [graph]
    assert not [e for e in reply["layer_errors"] if e["layer"] == "coverage"], reply


@pytest.mark.asyncio
async def test_gaps_lists_no_requirement_that_only_the_graph_holds(tmp_path):
    """As after the one manifest was deleted: what it listed is nothing to cover."""
    from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
    from tests.helpers.indexed_graphs import probe_requirement
    from tests.helpers.quic_coverage import gaps_app

    graph = RequirementGraph()
    graph.add_rfc_requirement(probe_requirement("probe:9.9"))
    app, _ = gaps_app(tmp_path.resolve(), graph)

    result = await app.call_tool("ivy_coverage", {"mode": "gaps"})
    data = json.loads(extract_text(result))

    assert data["uncoveredRfcRequirements"] == [], data
    assert data["summary"]["totalRfcReqs"] == 0


# --- a Language Server's sidecar ------------------------------------------------------


def test_a_sidecar_context_answers_at_once_with_the_servers_model_and_graph(tmp_path):
    from ivy_lsp.mcp.tools._helpers import get_req_graph_within_build_wait

    model, graph = object(), object()
    lsp_server = MagicMock()
    lsp_server.workspace_context = None
    lsp_server.semantic_model = model
    lsp_server.initializing = False
    lsp_server.indexer.workspace_root = str(tmp_path)
    lsp_server.indexer.requirement_graph = graph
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
