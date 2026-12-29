"""Graph readers read the graph build's status; a failure past its cooldown is retried.

The tool context reads the requirement graph's build status as it reads the model's. On
the stdio MCP process a graph reader that finds a build running, or queued behind
another build, answers at once; only the call that starts the build, or finds it queued
behind the stored-index load, waits up to ``server.STORED_INDEX_LOAD_WAIT_SECONDS``.
Each graph reader's not-ready answer says whether the build runs (INCOMPLETE
``still_computing``) or failed (ERROR ``model_not_ready``), and none advises
``ivy_index``. A Language Server's graph status reads ``building`` while it initialises,
``ready`` once it has, and a permanent failure when it ended with no workspace indexer.
Its model status reads ``ready`` too when initialisation left a pipeline and no model.
A transient failure whose cooldown has passed is retried by the next reader, on the
model path as on the graph's; the builder reports a cooldown's remaining seconds rounded
up, so ``retry_in_seconds`` reads 0 only once it has passed.

The helpers under test are imported inside each test that calls them, so a run on code
that lacks them fails test by test.
"""

from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp import server
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState
from ivy_lsp.mcp.tools._helpers import (
    get_model_if_ready,
    get_model_or_error,
    get_req_graph_within_build_wait,
)
from tests.helpers.gated_builds import assert_lands, loaded_state
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.quic_coverage import FRAME, UNHELD, app_with_graph, coverage_mode
from tests.helpers.stored_index_load import (
    BOUND,
    ROOMY_BOUND,
    loading_state,
    note_present_threads,
    set_bound,
    timed,
)

pytestmark = pytest.mark.unit

_AT_ONCE = 0.2  # a reader that does not wait answers well inside this
_COOLDOWN = 0.3  # a transient failure's shortened cooldown
_PAST = 0.5  # how far past the cooldown a retrying reader is called

_BUILDING = {"state": "building"}
_QUEUED = {"state": "queued", "behind": "semantic_model", "waited_s": 1.2}
_FAILED = {"state": "failed", "error": "boom", "retry_in_seconds": 12}
_PERMANENT = {"state": "failed", "error": "Permanent: no ivy", "permanent": True}

# (status, outcome status, reason, the state's sentence, the advice that ends the
# answer)
_NOT_READY = [
    pytest.param(
        _BUILDING,
        oc.INCOMPLETE,
        "still_computing",
        "The requirement graph is still building.",
        "Try again shortly.",
        id="building",
    ),
    pytest.param(
        _QUEUED,
        oc.INCOMPLETE,
        "still_computing",
        "The requirement graph's build is queued, "
        "waiting for the semantic_model build.",
        "Try again shortly.",
        id="queued",
    ),
    pytest.param(
        _FAILED,
        oc.ERROR,
        "model_not_ready",
        "The requirement graph's build failed: boom.",
        "Retry in 12s.",
        id="failed",
    ),
    pytest.param(
        _PERMANENT,
        oc.ERROR,
        "model_not_ready",
        "The requirement graph's build failed: Permanent: no ivy.",
        "The failure is permanent.",
        id="permanent",
    ),
]

# (status, what the reader's short form of it reads)
_PHRASES = [
    pytest.param(_BUILDING, "still building", id="building"),
    pytest.param(_QUEUED, "queued, waiting for the semantic_model build", id="queued"),
    pytest.param(_FAILED, "build failed: boom", id="failed"),
    pytest.param(_PERMANENT, "build failed: Permanent: no ivy", id="permanent"),
]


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


def _reading(ctx: ToolContext, status: dict) -> list:
    """Give *ctx* the graph status *status*; return the list of graph reads made."""
    reads: list = []

    async def _graph(timeout: float = 0.0):
        reads.append(timeout)
        return None

    ctx.get_req_graph_or_none = _graph
    ctx.get_req_graph_status = lambda: dict(status)
    return reads


def _assert_typed(payload: dict, tool: str, status: str, reason: str) -> None:
    assert payload.get("success") is False, payload
    assert payload["outcome"]["tool"] == tool
    assert payload["outcome"]["status"] == status
    assert payload["outcome"]["reason"] == reason
    oc.validate(payload["outcome"])


# --- each reader's answer, typed from the graph's status ------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "kind", "reason", "sentence", "advice"), _NOT_READY)
async def test_ivy_search_answers_from_the_graph_status(
    tmp_path, status, kind, reason, sentence, advice
):
    from tests.helpers.search_tool import registered_search

    ctx = McpServerState(root=str(tmp_path)).build_tool_context()
    reads = _reading(ctx, status)

    result = await registered_search(ctx)(q="hold timer")

    _assert_typed(result, "ivy_search", kind, reason)
    assert "results" not in result
    assert result["message"].startswith(sentence), result["message"]
    assert "No search was performed" in result["message"]
    assert result["message"].endswith(advice), result["message"]
    assert "ivy_index" not in result["message"]
    assert reads == [], "the graph was read though its status said it was not ready"


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "kind", "reason", "sentence", "advice"), _NOT_READY)
async def test_ivy_analysis_answers_from_the_graph_status(
    tmp_path, status, kind, reason, sentence, advice
):
    from tests.helpers.scope_analysis import (
        analysed_scope,
        demo_path,
        demo_workspace,
        graph_context,
    )

    root, _ = demo_workspace(tmp_path)
    ctx = graph_context(root, None)
    reads = _reading(ctx, status)

    data = await analysed_scope(ctx, demo_path("stack_two"))

    _assert_typed(data, "ivy_analysis", kind, reason)
    assert "endpoint_mirrors" not in data
    assert data["message"].startswith(sentence), data["message"]
    assert "No test scope was looked up" in data["message"]
    assert data["message"].endswith(advice), data["message"]
    assert "ivy_index" not in data["message"]
    assert reads == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "phrase"), _PHRASES)
async def test_the_diagnostics_coverage_layer_names_the_graph_state(
    quic_workspace, status, phrase
):
    app, ctx = app_with_graph(quic_workspace, None)
    _reading(ctx, status)

    result = await app.call_tool(
        "ivy_diagnostics", {"relative_path": FRAME, "layers": ["coverage"]}
    )
    reply = json.loads(extract_text(result))

    errors = [e["error"] for e in reply["layer_errors"] if e["layer"] == "coverage"]
    assert len(errors) == 1, reply["layer_errors"]
    assert errors[0].startswith(f"Requirement graph {phrase}"), errors[0]
    assert "coverage hints were not computed" in errors[0]
    assert reply["partial"] is True


@pytest.mark.parametrize(
    ("status", "redirect"),
    [
        pytest.param(
            _BUILDING, "pending (requirement graph still building)", id="building"
        ),
        pytest.param(
            _QUEUED,
            "pending (requirement graph queued, waiting for the semantic_model build)",
            id="queued",
        ),
        pytest.param(
            _FAILED, "failed (requirement graph build failed: boom)", id="failed"
        ),
        pytest.param(
            _PERMANENT,
            "failed (requirement graph build failed: Permanent: no ivy)",
            id="permanent",
        ),
    ],
)
async def test_the_model_info_redirect_note_names_the_graph_state(
    tmp_path, status, redirect
):
    from tests.helpers.model_info_tool import (
        registered_model_info,
        show_stub,
        shown_model,
    )

    ivy_model_info, ctx = registered_model_info(tmp_path, AsyncMock(return_value=None))
    ctx.get_req_graph_status = lambda: dict(status)

    data = await shown_model(ivy_model_info, show_stub())

    assert data["redirect"] == redirect
    assert "redirected_to" not in data
    assert data["success"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "kind", "reason", "sentence", "advice"), _NOT_READY)
async def test_a_placed_test_is_answered_from_the_graph_status_not_refused(
    quic_workspace, status, kind, reason, sentence, advice
):
    app, ctx = app_with_graph(quic_workspace, None)
    reads = _reading(ctx, status)

    data = await coverage_mode(app, "stats", UNHELD)

    _assert_typed(data, "ivy_coverage", kind, reason)
    assert "scope_reading" not in data
    assert data["message"].startswith(sentence), data["message"]
    assert UNHELD in data["message"]
    assert data["message"].endswith(advice), data["message"]
    assert reads == []


@pytest.mark.asyncio
async def test_a_ready_status_with_no_graph_is_model_not_ready(tmp_path):
    from tests.helpers.search_tool import registered_search

    ctx = McpServerState(root=str(tmp_path)).build_tool_context()
    reads = _reading(ctx, {"state": "ready"})

    result = await registered_search(ctx)(q="hold timer")

    _assert_typed(result, "ivy_search", oc.ERROR, "model_not_ready")
    assert result["message"].startswith("The requirement graph is unavailable.")
    assert len(reads) == 2, "a ready status reads the graph through the two-step"


# --- the stdio MCP process ------------------------------------------------------------


def test_the_stdio_graph_status_reads_queued_for_the_stored_index_load(make_state):
    _, ctx = loading_state(make_state)

    status = ctx.get_req_graph_status()

    assert status["state"] == "queued"
    assert status["waiting_for"] == server.WAITING_FOR_STORED_INDEX_LOAD


def test_a_graph_reader_whose_build_is_queued_behind_another_is_told_so_at_once(
    make_state, slow_load, gated, monkeypatch
):
    set_bound(monkeypatch, BOUND)
    state, ctx = loaded_state(make_state, slow_load)
    assert asyncio.run(state.get_model_or_none(timeout=0)) is None
    assert gated.started["model"].wait(5)
    assert asyncio.run(state._graph_builder.get_or_wait(0)) is None

    graph, took = timed(get_req_graph_within_build_wait(ctx))

    assert graph is None
    assert took < _AT_ONCE, took
    status = ctx.get_req_graph_status()
    assert status["state"] == "queued"
    assert status["behind"] == "semantic_model"
    assert_lands(state, gated, "model")
    assert_lands(state, gated, "graph")


# --- a failure, inside and past its cooldown ------------------------------------------


class _FailingOnce:
    """Model and graph builds whose first run raises and later runs succeed at once."""

    def __init__(self, failure: type[Exception]) -> None:
        self.failure = failure
        self.calls = {"model": 0, "graph": 0}
        self.results = {"model": object(), "graph": object()}

    def build(self, kind: str):
        def _build(**_kwargs):
            self.calls[kind] += 1
            if self.calls[kind] == 1:
                raise self.failure(f"the first {kind} build fails on purpose")
            return self.results[kind]

        return _build


def _failing(
    monkeypatch,
    failure: type[Exception] = RuntimeError,
    cooldown: float | None = _COOLDOWN,
) -> _FailingOnce:
    """Make both builds fail once; a state made afterwards has *cooldown* on both.

    The configured cooldowns are floored at 5 s, so a shorter one is handed to the
    state through the configuration it reads when it is made. ``None`` keeps the
    configured cooldowns.
    """
    import dataclasses

    from ivy_lsp.infra.config import get_config

    fake = _FailingOnce(failure)
    monkeypatch.setattr("ivy_lsp.mcp.server.build_mcp_model", fake.build("model"))
    monkeypatch.setattr(
        "ivy_lsp.mcp.server.build_requirement_graph", fake.build("graph")
    )
    if cooldown is not None:
        config = dataclasses.replace(
            get_config(), model_retry_cooldown=cooldown, req_graph_cooldown=cooldown
        )
        monkeypatch.setattr("ivy_lsp.mcp.server.get_config", lambda: config)
    return fake


@pytest.fixture
def failing_once(make_state, monkeypatch):
    # After make_state, whose configuration (no pre-warm builds) the short one copies.
    return _failing(monkeypatch)


def _fail_first(state: McpServerState, kind: str) -> None:
    """Run *kind*'s first build to its failure."""
    builder = state._model_builder if kind == "model" else state._graph_builder
    assert asyncio.run(builder.get_or_wait(0)) is None
    asyncio.run(builder.wait_for_active())
    assert builder.get_status()["state"] == "failed"


def test_a_model_failure_past_its_cooldown_is_retried_by_get_model_or_error(
    make_state, slow_load, failing_once, monkeypatch
):
    set_bound(monkeypatch, ROOMY_BOUND)
    state, ctx = loaded_state(make_state, slow_load)
    _fail_first(state, "model")
    time.sleep(_COOLDOWN + _PAST)
    assert ctx.get_model_status()["retry_in_seconds"] == 0

    (model, payload), took = timed(get_model_or_error(ctx, "ivy_coverage"), 10.0)

    assert payload is None, payload
    assert model is failing_once.results["model"]
    assert failing_once.calls["model"] == 2
    assert took < ROOMY_BOUND, took


def test_a_model_failure_past_its_cooldown_is_retried_by_get_model_if_ready(
    make_state, slow_load, failing_once, monkeypatch
):
    set_bound(monkeypatch, ROOMY_BOUND)
    state, ctx = loaded_state(make_state, slow_load)
    _fail_first(state, "model")
    time.sleep(_COOLDOWN + _PAST)

    model, took = timed(get_model_if_ready(ctx), 10.0)

    assert model is failing_once.results["model"]
    assert failing_once.calls["model"] == 2
    assert took < ROOMY_BOUND, took


def test_a_graph_failure_past_its_cooldown_is_retried_by_the_next_reader(
    make_state, slow_load, failing_once, monkeypatch
):
    set_bound(monkeypatch, ROOMY_BOUND)
    state, ctx = loaded_state(make_state, slow_load)
    _fail_first(state, "graph")
    time.sleep(_COOLDOWN + _PAST)

    graph, took = timed(get_req_graph_within_build_wait(ctx), 10.0)

    assert graph is failing_once.results["graph"]
    assert failing_once.calls["graph"] == 2
    assert took < ROOMY_BOUND, took


@pytest.mark.parametrize("kind", ["model", "graph"])
def test_a_failure_inside_its_cooldown_is_answered_at_once_without_a_retry(
    make_state, slow_load, monkeypatch, kind
):
    fake = _failing(monkeypatch, cooldown=None)  # the configured 30 s
    set_bound(monkeypatch, BOUND)
    state, ctx = loaded_state(make_state, slow_load)
    _fail_first(state, kind)

    if kind == "model":
        (answer, payload), took = timed(get_model_or_error(ctx, "ivy_coverage"))
        assert payload["outcome"]["reason"] == "model_not_ready"
    else:
        answer, took = timed(get_req_graph_within_build_wait(ctx))

    assert answer is None
    assert took < _AT_ONCE, took
    assert fake.calls[kind] == 1


def test_a_permanent_graph_failure_is_answered_at_once_without_a_retry(
    make_state, slow_load, monkeypatch
):
    fake = _failing(monkeypatch, ImportError)
    set_bound(monkeypatch, BOUND)
    state, ctx = loaded_state(make_state, slow_load)
    _fail_first(state, "graph")
    time.sleep(_COOLDOWN + _PAST)

    graph, took = timed(get_req_graph_within_build_wait(ctx))

    assert graph is None
    assert took < _AT_ONCE, took
    assert fake.calls["graph"] == 1


def test_the_stdio_graph_status_reads_a_permanent_failure(
    make_state, slow_load, monkeypatch
):
    _failing(monkeypatch, ImportError)
    state, ctx = loaded_state(make_state, slow_load)
    _fail_first(state, "graph")

    status = ctx.get_req_graph_status()

    assert status["state"] == "failed"
    assert status["permanent"] is True


# --- the cooldown's remaining seconds -------------------------------------------------


class _Clock:
    """The builder's ``time``, moved by hand."""

    def __init__(self) -> None:
        self.now = 100.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    moved = _Clock()
    monkeypatch.setattr("ivy_lsp.infra.utils.lazy_builder.time", moved)
    return moved


def _failed_builder(cooldown: float):
    from ivy_lsp.infra.utils.lazy_builder import LazyAsyncBuilder

    def _boom():
        raise RuntimeError("boom")

    builder = LazyAsyncBuilder(_boom, retry_cooldown=cooldown, name="probe")
    assert asyncio.run(builder.get_or_wait(0)) is None
    asyncio.run(builder.wait_for_active())
    return builder


def test_the_cooldown_left_is_reported_rounded_up(clock):
    builder = _failed_builder(1.0)
    clock.now += 0.7  # 0.3 s of the cooldown left

    status = builder.get_status()

    assert status["state"] == "failed"
    assert status["retry_in_seconds"] == 1


def test_a_passed_cooldown_is_reported_as_zero(clock):
    builder = _failed_builder(1.0)
    clock.now += 1.5

    assert builder.get_status()["retry_in_seconds"] == 0


@pytest.mark.asyncio
async def test_a_failure_with_cooldown_left_is_refused_without_a_build_request(
    tmp_path,
):
    ctx = ToolContext(root=str(tmp_path))
    ctx.get_model_status = lambda: {
        "state": "failed",
        "error": "boom",
        "retry_in_seconds": 1,
    }
    reads: list = []

    async def _model(timeout: float = 0.0):
        reads.append(timeout)
        return None

    ctx.get_model_or_none = _model

    model, payload = await get_model_or_error(ctx, "ivy_coverage")

    assert model is None
    assert payload["outcome"]["reason"] == "model_not_ready"
    assert reads == []


# --- a Language Server's sidecar ------------------------------------------------------


def _lsp_server(tmp_path, *, initializing: bool, graph=None, indexer: bool = True):
    lsp_server = MagicMock()
    lsp_server.workspace_context = None
    lsp_server.semantic_model = object()
    lsp_server.initializing = initializing
    if indexer:
        lsp_server.indexer.workspace_root = str(tmp_path)
        lsp_server.indexer.requirement_graph = (
            graph if graph is not None else ScopedRequirementModel()
        )
    else:
        lsp_server.indexer = None
    return lsp_server


def test_a_sidecar_graph_status_reads_building_while_the_server_initialises(tmp_path):
    ctx = ToolContext.from_lsp_server(_lsp_server(tmp_path, initializing=True))

    assert ctx.get_req_graph_status() == {"state": "building"}


@pytest.mark.parametrize(
    "model, initializing, pipeline, state",
    [
        pytest.param(object(), True, None, "ready", id="model"),
        pytest.param(None, True, None, "building", id="initialising"),
        pytest.param(None, False, object(), "ready", id="pipeline-without-model"),
        pytest.param(None, False, None, "not_built", id="neither"),
    ],
)
def test_a_sidecar_model_status_follows_the_servers_initialisation(
    tmp_path, model, initializing, pipeline, state
):
    lsp_server = _lsp_server(tmp_path, initializing=initializing)
    lsp_server.semantic_model = model
    lsp_server.analysis_pipeline = pipeline

    ctx = ToolContext.from_lsp_server(lsp_server)

    assert ctx.get_model_status() == {"state": state}


def test_a_sidecar_graph_status_reads_ready_once_initialisation_ended(tmp_path):
    graph = ScopedRequirementModel()
    ctx = ToolContext.from_lsp_server(
        _lsp_server(tmp_path, initializing=False, graph=graph)
    )

    assert ctx.get_req_graph_status() == {"state": "ready"}
    assert asyncio.run(get_req_graph_within_build_wait(ctx)) is graph


def test_a_sidecar_with_no_indexer_once_initialised_reads_a_permanent_failure(tmp_path):
    ctx = ToolContext.from_lsp_server(
        _lsp_server(tmp_path, initializing=False, indexer=False)
    )

    status = ctx.get_req_graph_status()

    assert status["state"] == "failed"
    assert status["permanent"] is True
    assert "no workspace indexer" in status["error"]


@pytest.mark.asyncio
async def test_a_sidecar_search_while_the_server_initialises_is_still_computing_at_once(
    tmp_path,
):
    from tests.helpers.search_tool import registered_search

    ctx = ToolContext.from_lsp_server(_lsp_server(tmp_path, initializing=True))
    search = registered_search(ctx)

    started = time.monotonic()
    result = await search(q="hold timer")
    took = time.monotonic() - started

    _assert_typed(result, "ivy_search", oc.INCOMPLETE, "still_computing")
    assert "results" not in result
    assert result["message"].startswith("The requirement graph is still building.")
    assert took < _AT_ONCE, took
