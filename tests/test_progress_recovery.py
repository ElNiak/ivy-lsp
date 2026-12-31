"""Recovery: a read-only tool's repeat call answered from an earlier or concurrent run.

A call of one of the 14 covered tools whose same call -- its arguments with the
tool's defaults filled in, ``timeout`` dropped; for ``ivy_verify`` the cache key
-- finished cacheable within ``progress_retention``, with its inputs unchanged,
is answered from that run's record with ``recovered_from`` (its call id) and
``completed_at`` (its finish),
whatever ``use_cache`` says. A retry whose same call is still running waits on
that record, before any concurrency slot, and recovers when it finishes
cacheable, or runs. A reply lost in flight says whether a retry recovers.

The ``safe_tool`` wrapper, the registry and the verify tool are real; tool
bodies are fakes named after real tools, and the checker and the sidecar
transport are fakes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp.types import CallToolResult

import ivy_lsp.mcp.tools as tools_mod
from ivy_lsp.core.analysis.requirement_graph import EdgeType, RequirementGraph
from ivy_lsp.core.indexer.workspace_indexer import DeepIndexWindow
from ivy_lsp.core.ivy_run import IvyRunner, ServerInterpreter
from ivy_lsp.infra.config import get_config, reset_config
from ivy_lsp.infra.observability import reset_session_logger, reset_session_pin
from ivy_lsp.infra.observability.core import get_call_id
from ivy_lsp.infra.progress import progress
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.client import LostInFlight
from ivy_lsp.mcp.context import BuildGenerations, ToolContext, version_of
from ivy_lsp.mcp.server import McpServerState
from ivy_lsp.mcp.tools import (
    caller_meta,
    get_tool_metadata,
    recovery,
    safe_tool,
    verification,
    verify_journal,
)
from tests.helpers.mcp_helpers import CapturingMcp
from tests.helpers.reply import http_ctx
from tests.helpers.session_rows import enable_session_rows, read_rows, rows_of

pytestmark = pytest.mark.unit

_PORT = 19853

#: The read-only tools, spelled out.
_READ_ONLY_TOOLS = {
    "ivy_analysis",
    "ivy_assumptions",
    "ivy_coverage",
    "ivy_diagnostics",
    "ivy_extract_requirements",
    "ivy_manifest",
    "ivy_model_info",
    "ivy_patterns",
    "ivy_propagation",
    "ivy_quality",
    "ivy_rfc",
    "ivy_search",
    "ivy_status",
    "ivy_visualize",
}

#: The covered set, 14 tools: the read-only ones but ivy_status, plus ivy_verify.
_COVERED = {
    "ivy_analysis",
    "ivy_assumptions",
    "ivy_coverage",
    "ivy_diagnostics",
    "ivy_extract_requirements",
    "ivy_manifest",
    "ivy_model_info",
    "ivy_patterns",
    "ivy_propagation",
    "ivy_quality",
    "ivy_rfc",
    "ivy_search",
    "ivy_visualize",
    "ivy_verify",
}

#: The retry clause, at the default 900 s retention.
_CLAUSE = (
    " — retrying the same call within 900 s returns its result if it does, while "
    "the engine keeps running and no Ivy file changes."
)


@pytest.fixture
def local(monkeypatch, tmp_path):
    """Rows on, no sidecar host; a workspace holding ``a.ivy``.

    Yields ``(root, events_file)``.
    """
    events = enable_session_rows(monkeypatch, tmp_path)
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.ivy").write_text("#lang ivy1.7\n")
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(root))
    old_route = sidecar_client.get_sidecar_route()
    sidecar_client.set_sidecar_route(None)
    sidecar_client.set_sidecar_host_session(None, None)
    sidecar_client.set_sidecar_host_selection(None, None)
    reset_config()
    yield root, events
    sidecar_client.set_sidecar_route(old_route)
    sidecar_client.set_sidecar_host_session(None, None)
    sidecar_client.set_sidecar_host_selection(None, None)
    reset_session_logger()
    reset_session_pin()


def _ctx(root: Path, generations=BuildGenerations(counters=(0, 1))):
    """A context over *root* whose files and build generations the test controls."""
    ctx = ToolContext(root=str(root), staging_dir=None)
    state = {"generations": generations}
    ctx.find_ivy_files = lambda _root=None: sorted(
        str(path.relative_to(root)) for path in root.rglob("*.ivy")
    )
    ctx.build_generations = lambda: state["generations"]
    return ctx, state


def _counting(name: str, ctx, *, results=None, gate: asyncio.Event | None = None):
    """A ``safe_tool``-wrapped body named *name* that records each run.

    Each run returns the next of *results* (the last one repeats), else a PASS.
    """
    runs: list[str] = []

    async def body(
        relative_path: str = "a.ivy", mode: str = "x", timeout: float = 120.0
    ):
        runs.append(relative_path)
        if gate is not None:
            await gate.wait()
        if results:
            return dict(results[min(len(runs), len(results)) - 1])
        return {"success": True, "hits": [relative_path], "mode": mode}

    body.__name__ = name
    body.__qualname__ = name
    return safe_tool(body, ctx=ctx), runs


def _ids_of(name: str) -> list[str]:
    return [view["id"] for view in progress.records() if view["name"] == name]


def _kept(name: str, relative_path: str = "a.ivy", mode: str = "x") -> dict | None:
    """The run a repeat :func:`_counting` call of *name* reads back, or None.

    The registry's one path to a kept result: the call's fingerprint is
    its arguments with the body's defaults, ``timeout`` dropped.
    """
    call = {"relative_path": relative_path, "mode": mode}
    return progress.stored_run(name, json.dumps(call, sort_keys=True))


async def _until(predicate, timeout: float = 5.0) -> None:
    """Yield to the loop until *predicate* holds, or fail after *timeout*."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("the condition never held")
        await asyncio.sleep(0.005)


def _waiting_on(record_id: str) -> bool:
    return any(
        view["phase"] == "queued" and view["detail"] == f"waiting on {record_id}"
        for view in progress.records()
    )


# --- one record per call -----------------------------------------------------------


async def test_two_calls_in_one_task_and_one_millisecond_keep_two_records(
    local, monkeypatch
):
    """A record keeps a call's answer, so the next call must never replace it.

    A call id made of the millisecond and the task's id would repeat for two
    calls a task makes within one millisecond: the second call's record would
    replace the first's, and its kept answer with it.
    """
    root, _events = local
    ctx, _ = _ctx(root)
    handler, runs = _counting("ivy_search", ctx)
    monkeypatch.setattr(tools_mod.time, "time", lambda: 1_700_000_000.0)

    await handler()
    second = await handler()

    assert len(set(_ids_of("ivy_search"))) == 2
    assert runs == ["a.ivy"]
    assert second["recovered_from"] == _ids_of("ivy_search")[0]


# --- the covered set --------------------------------------------------------------


def test_the_covered_set_is_the_read_only_list_minus_ivy_status_plus_ivy_verify():
    covered = {
        name for name, meta in get_tool_metadata().items() if meta.get("recovers")
    }
    assert covered == (_READ_ONLY_TOOLS - {"ivy_status"}) | {"ivy_verify"}
    assert covered == _COVERED
    for meta in get_tool_metadata().values():
        assert meta.get("recovers") in (None, True)


# --- a repeat call is answered from the record ------------------------------------


async def test_a_repeat_call_is_answered_from_the_first_runs_result(local):
    root, _events = local
    ctx, _ = _ctx(root)
    handler, runs = _counting("ivy_search", ctx)

    first = await handler(relative_path="a.ivy")
    [first_id] = _ids_of("ivy_search")
    # timeout is not part of the same call.
    second = await handler(relative_path="a.ivy", timeout=60.0)

    assert runs == ["a.ivy"]
    assert "recovered_from" not in first
    assert second["recovered_from"] == first_id
    assert second["hits"] == ["a.ivy"]
    started = datetime.fromisoformat(progress.get(first_id)["started_at"])
    completed = datetime.fromisoformat(second["completed_at"])
    assert completed.tzinfo is not None
    assert started <= completed <= datetime.now(timezone.utc)
    [_, second_id] = _ids_of("ivy_search")
    view = progress.get(second_id)
    assert view["phase"] == "done"
    assert view["extra"]["recovered_from"] == first_id
    # The first run's record keeps its result; a recovery's record keeps none,
    # so the run a third call reads back is still the first.
    kept = _kept("ivy_search")
    assert (kept["id"], kept["result"]["hits"]) == (first_id, ["a.ivy"])


async def test_a_recovered_reply_states_its_run_and_completed_at_in_its_header(
    local, monkeypatch
):
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    reset_config()
    root, _events = local
    ctx, _ = _ctx(root)
    handler, runs = _counting("ivy_search", ctx)

    first = await handler()
    second = await handler()

    assert runs == ["a.ivy"]
    assert "recovered_from" not in oc.parse_reply_header(first.content[0].text)
    header = oc.parse_reply_header(second.content[0].text)
    assert header["recovered_from"] == _ids_of("ivy_search")[0]
    assert datetime.fromisoformat(header["completed_at"]).tzinfo is not None
    assert header["outcome"]["status"] == oc.PASS


async def test_another_argument_is_another_call(local):
    root, _events = local
    (root / "b.ivy").write_text("#lang ivy1.7\n")
    ctx, _ = _ctx(root)
    handler, runs = _counting("ivy_search", ctx)

    await handler(relative_path="a.ivy")
    second = await handler(relative_path="b.ivy")
    # A default filled in is the same call as the value passed.
    await handler(relative_path="a.ivy", mode="x")
    third = await handler()

    assert runs == ["a.ivy", "b.ivy"]
    assert "recovered_from" not in second
    assert third["recovered_from"] == _ids_of("ivy_search")[0]


# --- freshness: the run's inputs unchanged ----------------------------------------


@pytest.mark.parametrize("change", ["edit", "add", "remove"])
async def test_a_change_to_an_ivy_file_voids_recovery(local, change):
    root, _events = local
    (root / "sub").mkdir()
    (root / "sub" / "c.ivy").write_text("#lang ivy1.7\n")
    ctx, _ = _ctx(root)
    handler, runs = _counting("ivy_search", ctx)

    await handler()
    target = root / "sub" / "c.ivy"
    if change == "edit":
        stat = target.stat()
        target.write_text("#lang ivy1.7\n# edited\n")
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    elif change == "add":
        (root / "sub" / "d.ivy").write_text("#lang ivy1.7\n")
    else:
        target.unlink()
    second = await handler()

    assert runs == ["a.ivy", "a.ivy"]
    assert "recovered_from" not in second


async def test_a_requirement_manifest_edit_voids_recovery(local):
    """A ``*_requirements.yaml`` dates a kept answer too."""
    root, _events = local
    manifest = root / "bgp_requirements.yaml"
    manifest.write_text("requirements: []\n")
    ctx, _ = _ctx(root)
    handler, runs = _counting("ivy_search", ctx)

    await handler()
    untouched = await handler()
    stat = manifest.stat()
    manifest.write_text("requirements: [r1]\n")
    os.utime(manifest, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    edited = await handler()

    assert runs == ["a.ivy", "a.ivy"]
    assert "recovered_from" in untouched
    assert "recovered_from" not in edited


@pytest.mark.parametrize(
    "place",
    [
        "bgp_requirements.yaml",
        "sub/bgp_requirements.yaml",
        "sub/new",
        ".panther-ivy/bgp_requirements.yaml",
        ".panther-ivy/new",
    ],
)
async def test_a_requirement_manifest_added_voids_recovery(local, place):
    """No ``.ivy`` file comes, goes or changes: the call is the one that said none."""
    root, _events = local
    (root / place).parent.mkdir(exist_ok=True)
    ctx, _ = _ctx(root)
    handler, runs = _counting("ivy_manifest", ctx)

    await handler()
    untouched = await handler()
    manifest = root / place
    if manifest.name == "new":
        manifest.mkdir()
        manifest /= "bgp_requirements.yaml"
    manifest.write_text("requirements: []\n")
    added = await handler()

    assert "recovered_from" in untouched
    assert "recovered_from" not in added
    assert runs == ["a.ivy", "a.ivy"]


async def test_another_file_added_to_a_searched_folder_voids_nothing(local):
    """The search is made anew and finds the same manifests."""
    root, _events = local
    (root / "bgp_requirements.yaml").write_text("requirements: []\n")
    ctx, _ = _ctx(root)
    handler, runs = _counting("ivy_manifest", ctx)

    await handler()
    (root / "notes.txt").write_text("a note\n")

    assert "recovered_from" in await handler()
    assert runs == ["a.ivy"]


@pytest.mark.parametrize("made", [".panther-ivy/preserved/tool_output", ".ivy-index"])
async def test_a_folder_that_the_engine_makes_for_its_output_voids_nothing(local, made):
    """The first call of a protocol makes it, or the model build that it starts."""
    root, _events = local
    ctx, _ = _ctx(root)
    runs: list[str] = []

    async def ivy_coverage() -> dict:
        runs.append("run")
        kept = root / made
        kept.mkdir(parents=True, exist_ok=True)
        (kept / f"output-{len(runs)}").write_text("whole\n")
        return {"success": True}

    handler = safe_tool(ivy_coverage, ctx=ctx)
    await handler()

    assert "recovered_from" in await handler()
    assert runs == ["run"]


async def test_an_output_folder_closed_since_voids_recovery(local):
    """The search for requirement manifests names a folder that it cannot list."""
    root, _events = local
    folder = root / ".panther-ivy"
    folder.mkdir()
    ctx, _ = _ctx(root)
    handler, runs = _counting("ivy_manifest", ctx)

    await handler()
    folder.chmod(0)
    try:
        closed = await handler()
    finally:
        folder.chmod(0o755)

    assert "recovered_from" not in closed
    assert runs == ["a.ivy", "a.ivy"]


async def test_a_build_generation_change_voids_recovery(local):
    root, _events = local
    ctx, state = _ctx(root)
    handler, runs = _counting("ivy_search", ctx)

    await handler()
    state["generations"] = BuildGenerations(counters=(1, 1))
    second = await handler()

    assert runs == ["a.ivy", "a.ivy"]
    assert "recovered_from" not in second


async def test_a_deep_index_run_voids_recovery(local):
    """A Language Server's deep index is the build of its requirement graph."""
    root, _events = local
    ctx, _ = _ctx(root)
    handler, runs = _counting("ivy_search", ctx)

    await handler()
    ctx.get_deep_index_window = lambda: DeepIndexWindow(
        run=1, open=True, files=frozenset(), attempted=frozenset(), reread=0, of=3
    )
    second = await handler()

    assert runs == ["a.ivy", "a.ivy"]
    assert "recovered_from" not in second


async def _change_during_a_run(ctx, change) -> list:
    """Run ``ivy_search`` once, applying *change* while its body is held, then again.

    Returns:
        The runs: two when the first run kept nothing.
    """
    gate = asyncio.Event()
    handler, runs = _counting("ivy_search", ctx, gate=gate)
    first = asyncio.create_task(handler())
    await _until(lambda: runs == ["a.ivy"])
    change()
    gate.set()
    await first
    await handler()
    return runs


async def test_a_generation_change_during_a_run_keeps_nothing(local):
    """The run may have read the model the change replaced."""
    root, _events = local
    ctx, state = _ctx(root)

    def bump():
        state["generations"] = BuildGenerations(counters=(1, 2))

    assert await _change_during_a_run(ctx, bump) == ["a.ivy", "a.ivy"]


async def test_a_cold_runs_own_first_build_still_keeps_but_a_counter_never(local):
    """The standalone route's held flags flip on the run's own build; counters don't."""
    root, _events = local
    ctx, state = _ctx(root, generations=BuildGenerations((0, 0), (False, False)))

    def first_build():
        state["generations"] = BuildGenerations((0, 0), (True, True))

    assert await _change_during_a_run(ctx, first_build) == ["a.ivy"]

    def invalidate():
        state["generations"] = BuildGenerations((1, 1), (True, True))

    progress.clear()
    assert await _change_during_a_run(ctx, invalidate) == ["a.ivy", "a.ivy"]


async def test_a_deep_index_change_during_a_run_keeps_nothing(local):
    """A deep-index run that opens mid-run moves the graph read."""
    root, _events = local
    ctx, _ = _ctx(root)

    def open_a_run():
        ctx.get_deep_index_window = lambda: DeepIndexWindow(
            run=1, open=True, files=frozenset(), attempted=frozenset(), reread=0, of=3
        )

    assert await _change_during_a_run(ctx, open_a_run) == ["a.ivy", "a.ivy"]


async def test_an_ivy_edit_during_a_run_keeps_nothing(local):
    """A file moved while the run read it."""
    root, _events = local
    ctx, _ = _ctx(root)
    target = root / "a.ivy"

    def edit():
        stat = target.stat()
        target.write_text("#lang ivy1.7\n# edited mid-run\n")
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    assert await _change_during_a_run(ctx, edit) == ["a.ivy", "a.ivy"]


async def test_a_join_that_leaves_no_budget_times_out(local, monkeypatch):
    """Never a zero or negative budget for the run after a wait."""
    root, _events = local
    ctx, _ = _ctx(root)
    clock = SimpleNamespace(t=0.0)
    monkeypatch.setattr(
        recovery,
        "time",
        SimpleNamespace(monotonic=lambda: clock.t, time_ns=time.time_ns),
    )
    call = {"relative_path": "a.ivy"}
    fingerprint = json.dumps(call, sort_keys=True)
    progress.begin("ivy_search-first", "call", "ivy_search")
    assert progress.claim("ivy_search-first", fingerprint) is None
    progress.begin("ivy_search-retry", "call", "ivy_search", phase="queued")

    async def first_ends_past_the_retrys_deadline():
        await asyncio.sleep(0.02)
        clock.t = 11.0
        progress.finish("ivy_search-first", "failed")

    ending = asyncio.create_task(first_ends_past_the_retrys_deadline())
    try:
        with pytest.raises(recovery.JoinTimeout):
            await recovery.answer_or_claim(
                "ivy_search",
                "ivy_search-retry",
                _counting("ivy_search", ctx)[0].__wrapped__,
                call,
                ctx,
                covered=True,
                budget=10.0,
            )
    finally:
        await ending
    _assert_unclaimed(fingerprint)


def _assert_unclaimed(fingerprint: str) -> None:
    """No unfinished record holds *fingerprint*, so the raise came first.

    A record that had claimed it would be the run a new identical call waits on.
    """
    progress.begin("ivy_search-third", "call", "ivy_search")
    assert progress.claim("ivy_search-third", fingerprint) is None


async def test_a_join_whose_stamp_spends_the_last_of_its_budget_times_out(
    local, monkeypatch
):
    """The budget is checked again after the stamp, before any claim."""
    root, _events = local
    ctx, _ = _ctx(root)
    clock = SimpleNamespace(t=0.0)
    monkeypatch.setattr(
        recovery,
        "time",
        SimpleNamespace(monotonic=lambda: clock.t, time_ns=time.time_ns),
    )

    def slow_generations():
        # Each stamp reads the generations, and each read takes 2 s here.
        clock.t += 2.0
        return BuildGenerations(counters=(0, 1))

    ctx.build_generations = slow_generations
    call = {"relative_path": "a.ivy"}
    fingerprint = json.dumps(call, sort_keys=True)
    progress.begin("ivy_search-first", "call", "ivy_search")
    assert progress.claim("ivy_search-first", fingerprint) is None
    progress.begin("ivy_search-retry", "call", "ivy_search", phase="queued")

    async def first_ends_inside_the_retrys_deadline():
        await asyncio.sleep(0.02)
        clock.t = 9.0
        progress.finish("ivy_search-first", "failed")

    ending = asyncio.create_task(first_ends_inside_the_retrys_deadline())
    try:
        with pytest.raises(recovery.JoinTimeout):
            await recovery.answer_or_claim(
                "ivy_search",
                "ivy_search-retry",
                _counting("ivy_search", ctx)[0].__wrapped__,
                call,
                ctx,
                covered=True,
                budget=10.0,
            )
    finally:
        await ending
    _assert_unclaimed(fingerprint)


async def test_a_call_that_cannot_be_dated_claims_nothing(local):
    """It never makes a twin wait on a run that keeps nothing."""
    root, _events = local
    ctx = ToolContext(root=str(root), staging_dir=None)
    gate = asyncio.Event()
    handler, runs = _counting("ivy_search", ctx, gate=gate)

    first = asyncio.create_task(handler())
    second = asyncio.create_task(handler())
    try:
        await _until(lambda: len(runs) == 2)
    finally:
        gate.set()
        await asyncio.gather(first, second)

    assert runs == ["a.ivy", "a.ivy"]


async def test_a_context_that_cannot_tell_its_generations_never_recovers(local):
    """No generations is no evidence the model is unchanged, never evidence it is."""
    root, _events = local
    ctx = ToolContext(root=str(root), staging_dir=None)
    handler, runs = _counting("ivy_search", ctx)

    await handler()
    await handler()

    assert runs == ["a.ivy", "a.ivy"]


def test_the_standalone_context_dates_by_its_builders_generations(tmp_path):
    state = McpServerState(root=str(tmp_path))
    try:
        ctx = state.build_tool_context()
        before = ctx.build_generations()
        assert before is not None
        state.invalidate_caches()
        assert ctx.build_generations() != before
    finally:
        state._tool_executor.shutdown(wait=False)


def test_the_sidecar_context_dates_by_the_servers_model_and_graph(tmp_path):
    server = MagicMock()
    server.workspace_context = None
    server.indexer.workspace_root = str(tmp_path)
    server.semantic_model = SimpleNamespace(version=3)
    server.indexer.requirement_graph = SimpleNamespace(version=7)

    ctx = ToolContext.from_lsp_server(server)
    before = ctx.build_generations()
    server.semantic_model = SimpleNamespace(version=4)
    after_model = ctx.build_generations()
    server.indexer.requirement_graph = SimpleNamespace(version=8)

    assert before is not None
    assert after_model != before
    assert ctx.build_generations() != after_model


def test_a_value_that_keeps_no_version_has_none():
    """No evidence is never evidence that nothing changed: never a constant."""
    assert version_of(SimpleNamespace()) is None
    assert version_of(None) is None
    assert version_of(SimpleNamespace(version=0)) == 0


@pytest.mark.parametrize(
    ("model", "graph"),
    [
        pytest.param(
            SimpleNamespace(), SimpleNamespace(version=7), id="no model version"
        ),
        pytest.param(
            SimpleNamespace(version=3), SimpleNamespace(), id="no graph version"
        ),
        pytest.param(None, SimpleNamespace(version=7), id="no model held"),
        pytest.param(SimpleNamespace(version=3), None, id="no graph held"),
    ],
)
def test_a_sidecar_that_cannot_date_its_model_or_graph_tells_no_generations(
    tmp_path, model, graph
):
    """None as a whole, never a tuple holding a None the stamp would read as a value."""
    server = MagicMock()
    server.workspace_context = None
    server.indexer.workspace_root = str(tmp_path)
    server.semantic_model = model
    server.indexer.requirement_graph = graph

    ctx = ToolContext.from_lsp_server(server)

    assert ctx.build_generations() is None


def test_the_requirement_graph_counts_its_mutations():
    graph = RequirementGraph()
    before = graph.version
    graph.add_edge("a", EdgeType.READS, "b")
    assert graph.version == before + 1


# --- the sidecar route's real counters ------------------------------------------------

_QUIC = "protocol-testing/quic"
_FRAME = f"{_QUIC}/quic_stack/quic_frame.ivy"

#: A small protocol directory: a manifest, a types file and a requirement.
_SIDECAR_FILES = {
    f"{_QUIC}/quic_requirements.yaml": (
        "rfc: RFC9000\n"
        "requirements:\n"
        "  rfc9000:4.1:\n"
        "    text: Sender MUST open connection before sending.\n"
        "    section: '4.1'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
    ),
    f"{_QUIC}/quic_stack/quic_types.ivy": (
        "#lang ivy1.7\n"
        "\n"
        "type cid\n"
        "\n"
        "object ping_frame = {\n"
        "    type this = struct {\n"
        "        src : cid\n"
        "    }\n"
        "}\n"
    ),
    _FRAME: (
        "#lang ivy1.7\n"
        "\n"
        "include quic_types\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        "    require src ~= dst; # [rfc9000:4.1]\n"
        "}\n"
    ),
}

#: Each covered tool's one call: cheap, offline arguments a body answers.
_COVERED_CALLS = {
    "ivy_analysis": {"mode": "includes"},
    "ivy_assumptions": {"relative_path": _FRAME, "mode": "list"},
    "ivy_coverage": {"mode": "stats"},
    "ivy_diagnostics": {"relative_path": _FRAME, "mode": "structural"},
    "ivy_extract_requirements": {
        "rfc_text": "The sender MUST open a connection before sending.",
        "rfc_name": "RFC9000",
    },
    "ivy_manifest": {"mode": "info", "protocol": "quic"},
    "ivy_model_info": {"relative_path": _FRAME},
    "ivy_patterns": {"protocol": "quic", "mode": "analyze"},
    "ivy_propagation": {
        "type_name": "ping_frame",
        "mode": "variants",
        "protocol": "quic",
    },
    "ivy_quality": {"mode": "suggestions", "relative_path": _FRAME},
    "ivy_rfc": {"mode": "get", "number": "9000"},
    "ivy_search": {"q": "open"},
    "ivy_verify": {"relative_path": _FRAME},
    "ivy_visualize": {"mode": "summary"},
}


@pytest.fixture
def sidecar(local, monkeypatch):
    """A Language Server's sidecar app over a real model and a real graph.

    The model is a ``SemanticModel`` Tier 1 filled from the files, the graph
    the ``RequirementGraph`` the graph builder reads from them; the deep index
    has finished. Yields ``(app, ctx)``.
    """
    from ivy_lsp.core.adapters.null_adapter import (
        NullAstEnrichmentAdapter,
        NullCompilerAdapter,
    )
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
    from ivy_lsp.core.semantic.model import SemanticModel
    from ivy_lsp.infra.utils.folder_exclusion import DEFAULT_EXCLUDE_DIRS
    from ivy_lsp.mcp.model_builder import build_requirement_graph
    from ivy_lsp.mcp.server import create_mcp_app
    from tests.helpers.null_parser import NullParserAdapter

    root, _events = local
    for rel, text in _SIDECAR_FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    monkeypatch.setenv("IVY_LSP_RFC_OFFLINE", "1")
    reset_config()
    model = SemanticModel()
    pipeline = AnalysisPipeline(
        model=model,
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )
    ivy_files = sorted(str(p.relative_to(root)) for p in root.rglob("*.ivy"))
    for rel in ivy_files:
        pipeline.run_tier1((root / rel).read_text(), str(root / rel))
    resolver = IncludeResolver(str(root))
    graph = build_requirement_graph(
        str(root), ivy_files, resolver, [], DEFAULT_EXCLUDE_DIRS
    )
    finished = DeepIndexWindow(
        run=1, open=False, files=frozenset(), attempted=frozenset(), reread=1, of=1
    )
    server = MagicMock()
    server.indexer = SimpleNamespace(
        resolver=resolver,
        workspace_root=str(root),
        requirement_graph=graph,
        deep_index_window=lambda: finished,
    )
    server.initializing = False
    server.workspace_context = None
    server.semantic_model = model
    server.analysis_pipeline = pipeline
    ctx = ToolContext.from_lsp_server(server)
    assert ctx.build_generations() == BuildGenerations(
        counters=(model.version, graph.version)
    )
    with (
        patch.object(
            IvyRunner,
            "check",
            AsyncMock(side_effect=lambda **_: _check_run()),
        ),
        patch.object(ServerInterpreter, "importable", return_value=True),
        patch.object(verify_journal, "journal_verify_result", return_value=[]),
    ):
        yield create_mcp_app(ctx), ctx


async def _answer(app, name: str, args: dict) -> dict:
    """A tool's raw answer through the registered app."""
    from tests.helpers.mcp_helpers import extract_text

    return json.loads(extract_text(await app.call_tool(name, args)))


@pytest.mark.parametrize("name", sorted(_COVERED_CALLS))
async def test_a_covered_tools_own_reads_never_move_the_sidecars_counters(
    sidecar, name
):
    """A covered run on the sidecar keeps its result in a quiet period.

    Its counters are the Language Server's own model and graph versions, and
    the run keeps nothing when they move between its start and its finish; a
    body whose own reads moved them would never keep anything there. Each
    answer's outcome is pinned too, so a body that starts refusing on the
    fixture cannot keep its case green while it reads nothing.
    """
    app, ctx = sidecar
    before = (ctx.build_generations(), ctx.get_deep_index_window())

    answer = await _answer(app, name, _COVERED_CALLS[name])

    assert (ctx.build_generations(), ctx.get_deep_index_window()) == before, answer.get(
        "outcome"
    )
    # A raw answer may carry no outcome; the floor every reply gets, and the
    # one keep() judges a run by, is then its outcome.
    outcome = answer.get("outcome") or oc.default_outcome(name, answer)
    if name == "ivy_rfc":
        # RFC offline mode is on, so the test never reaches the network: the
        # body answers with its offline refusal, read before any model read.
        assert (outcome["status"], outcome["reason"]) == (
            oc.ERROR,
            "environment_missing",
        )
    else:
        assert outcome["status"] != oc.ERROR, outcome


async def test_a_repeat_search_on_the_sidecar_is_answered_from_the_first(sidecar):
    app, _ctx = sidecar

    first = await _answer(app, "ivy_search", {"q": "open"})
    second = await _answer(app, "ivy_search", {"q": "open"})

    assert "recovered_from" not in first
    assert second["recovered_from"] == _ids_of("ivy_search")[0]


async def test_an_uncacheable_first_result_is_never_recovered(local):
    root, _events = local
    ctx, _ = _ctx(root)
    handler, runs = _counting(
        "ivy_search", ctx, results=[{"success": False, "message": "boom"}]
    )

    await handler()
    second = await handler()

    assert runs == ["a.ivy", "a.ivy"]
    assert "recovered_from" not in second
    assert _kept("ivy_search") is None


async def test_a_coverage_diffs_own_recovered_list_survives_its_recovery(local):
    """A coverage diff's own ``recovered`` stays beside ``recovered_from``."""
    root, _events = local
    ctx, _ = _ctx(root)
    diff = {"success": True, "new_gaps": [], "recovered": ["rfc9000:4.1"]}
    handler, runs = _counting("ivy_coverage", ctx, results=[diff])

    await handler(mode="diff")
    second = await handler(mode="diff")

    assert runs == ["a.ivy"]
    assert second["recovered"] == ["rfc9000:4.1"]
    assert second["recovered_from"] == _ids_of("ivy_coverage")[0]


@pytest.mark.parametrize(
    "name", ["ivy_compile", "ivy_index", "ivy_status", "ivy_workflow_state"]
)
async def test_a_tool_outside_the_covered_set_never_recovers(local, name):
    root, _events = local
    ctx, _ = _ctx(root)
    handler, runs = _counting(name, ctx)

    await handler()
    second = await handler()

    assert runs == ["a.ivy", "a.ivy"]
    assert "recovered_from" not in second
    assert _kept(name) is None


async def test_a_result_is_gone_after_the_retention(local, monkeypatch):
    monkeypatch.setenv("IVY_LSP_PROGRESS_RETENTION", "0.2")
    reset_config()
    # The registry's clock, moved by hand: a loaded machine cannot move it.
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(
        "ivy_lsp.infra.progress.time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    root, _events = local
    ctx, _ = _ctx(root)
    handler, runs = _counting("ivy_search", ctx)

    await handler()
    [first_id] = _ids_of("ivy_search")
    assert _kept("ivy_search")["id"] == first_id
    clock.now += 0.4
    assert _kept("ivy_search") is None
    second = await handler()

    assert runs == ["a.ivy", "a.ivy"]
    assert "recovered_from" not in second


async def test_the_recovered_calls_rows_name_the_run_it_came_from(local):
    root, events = local
    ctx, _ = _ctx(root)
    handler, _runs = _counting("ivy_search", ctx)

    await handler()
    await handler()
    [first_id, second_id] = _ids_of("ivy_search")

    rows = read_rows(events)
    starts = rows_of(rows, "call_start", "ivy_search")
    ends = rows_of(rows, "call_end", "ivy_search")
    assert [row["call_id"] for row in starts] == [first_id, second_id]
    assert [row["call_id"] for row in ends] == [first_id, second_id]
    assert ends[1]["status"] == "ok"
    assert ends[1]["payload"]["recovered_from"] == first_id
    assert "recovered_from" not in (ends[0]["payload"] or {})


async def test_each_store_logs_the_stores_total_bytes(local, caplog):
    root, _events = local
    ctx, _ = _ctx(root)
    handler, _runs = _counting("ivy_search", ctx)

    with caplog.at_level(logging.DEBUG, logger="ivy_lsp.mcp.tools.recovery"):
        await handler(relative_path="a.ivy")
    lines = [r.getMessage() for r in caplog.records if "[RECOVERY]" in r.getMessage()]
    assert any("bytes" in line and "ivy_search" in line for line in lines), lines


# --- the join: a retry waits on the running call's record -------------------------


async def test_a_retry_joins_a_running_identical_call_and_recovers(local):
    root, _events = local
    ctx, _ = _ctx(root)
    gate = asyncio.Event()
    handler, runs = _counting("ivy_search", ctx, gate=gate)

    first = asyncio.create_task(handler())
    await _until(lambda: runs == ["a.ivy"])
    [first_id] = _ids_of("ivy_search")
    second = asyncio.create_task(handler(timeout=60.0))
    await _until(lambda: _waiting_on(first_id))
    gate.set()
    first_result, second_result = await asyncio.gather(first, second)

    assert runs == ["a.ivy"]
    assert "recovered_from" not in first_result
    assert second_result["recovered_from"] == first_id
    [_, second_id] = _ids_of("ivy_search")
    assert progress.get(second_id)["extra"]["recovered_from"] == first_id


async def test_a_retry_runs_when_the_joined_call_ends_uncacheable(local):
    root, _events = local
    ctx, _ = _ctx(root)
    gate = asyncio.Event()
    handler, runs = _counting(
        "ivy_search",
        ctx,
        results=[{"success": False, "message": "boom"}, {"success": True}],
        gate=gate,
    )

    first = asyncio.create_task(handler())
    await _until(lambda: runs == ["a.ivy"])
    [first_id] = _ids_of("ivy_search")
    second = asyncio.create_task(handler())
    await _until(lambda: _waiting_on(first_id))
    gate.set()
    _first, second_result = await asyncio.gather(first, second)

    assert runs == ["a.ivy", "a.ivy"]
    assert "recovered_from" not in second_result
    assert second_result["success"] is True


def _spied_semaphore(monkeypatch, slots: int) -> list:
    """Give this loop *slots* slots, and record the call ids that acquire one."""
    monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", str(slots))
    reset_config()
    sem = tools_mod.get_call_semaphore()
    acquirers: list = []
    original = sem.acquire

    async def acquire():
        acquirers.append(get_call_id())
        return await original()

    sem.acquire = acquire  # type: ignore[method-assign]
    return acquirers


async def test_a_waiting_retry_holds_no_slot_and_never_blocks_an_unrelated_call(
    local, monkeypatch
):
    """One slot: the retry waits on the record, never on the semaphore."""
    acquirers = _spied_semaphore(monkeypatch, 1)
    root, _events = local
    ctx, _ = _ctx(root)
    gate = asyncio.Event()
    handler, runs = _counting("ivy_search", ctx, gate=gate)
    other, other_runs = _counting("ivy_probe_unrelated", ctx)

    first = asyncio.create_task(handler())
    await _until(lambda: runs == ["a.ivy"])
    [first_id] = _ids_of("ivy_search")
    retry = asyncio.create_task(handler())
    await _until(lambda: _waiting_on(first_id))
    [_, retry_id] = _ids_of("ivy_search")
    unrelated = asyncio.create_task(other())
    # The record says "waiting" one step before the call asks for the slot.
    await _until(lambda: len(acquirers) > 1)
    [unrelated_id] = _ids_of("ivy_probe_unrelated")
    # Only the unrelated call waits for the one slot the first run holds.
    assert acquirers == [first_id, unrelated_id]
    assert progress.get(unrelated_id)["detail"] == "waiting for a concurrency slot"
    assert other_runs == []
    gate.set()
    await asyncio.gather(first, retry, unrelated)

    assert acquirers == [first_id, unrelated_id]
    assert other_runs == ["a.ivy"]
    assert progress.get(retry_id)["extra"]["recovered_from"] == first_id


async def test_an_unrelated_call_finishes_while_a_retry_still_waits(local, monkeypatch):
    """Two slots: the first run holds one, and the retry takes none."""
    _spied_semaphore(monkeypatch, 2)
    root, _events = local
    ctx, _ = _ctx(root)
    gate = asyncio.Event()
    handler, runs = _counting("ivy_search", ctx, gate=gate)
    other, other_runs = _counting("ivy_probe_unrelated", ctx)

    first = asyncio.create_task(handler())
    await _until(lambda: runs == ["a.ivy"])
    [first_id] = _ids_of("ivy_search")
    retry = asyncio.create_task(handler())
    await _until(lambda: _waiting_on(first_id))
    try:
        answer = await asyncio.wait_for(other(), timeout=5)
        still_waiting = _waiting_on(first_id)
    finally:
        gate.set()
        await asyncio.gather(first, retry)

    assert answer["success"] is True
    assert other_runs == ["a.ivy"]
    assert still_waiting


async def test_a_retry_whose_deadline_passes_while_waiting_times_out(
    local, monkeypatch
):
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_SEARCH", "1")
    reset_config()
    root, _events = local
    ctx, _ = _ctx(root)
    gate = asyncio.Event()
    handler, runs = _counting("ivy_search", ctx, gate=gate)

    # A caller timeout adds 30 s to the runner deadline: the first call's is
    # 31 s, the retry's the 1 s budget.
    first = asyncio.create_task(handler(timeout=1.0))
    await _until(lambda: runs == ["a.ivy"])
    [first_id] = _ids_of("ivy_search")
    try:
        retry = await asyncio.wait_for(handler(), timeout=10)
    finally:
        gate.set()
        await first

    assert runs == ["a.ivy"]
    assert isinstance(retry, CallToolResult)
    assert retry.isError is True
    [_, retry_id] = _ids_of("ivy_search")
    assert progress.get(retry_id)["phase"] == "failed"
    assert first_id in progress.get(retry_id)["detail"]
    # The client is told it waited on another run and never ran.
    assert (
        f"Tool timed out after 1s waiting on {first_id}, another run of the same "
        "call; this call never ran."
    ) in retry.content[0].text


# --- ivy_verify: the cache key, the closure check, its own shaping ----------------


def _check_run():
    """A completed check's result for isolate ``c``, with some output."""
    summary = [{"name": "c", "passed": 1, "failed": 0, "by_type": {}}]
    return {
        "success": True,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": "",
        "check_results": {
            "total": 1,
            "passed": 1,
            "failed": 0,
            "isolate_summary": summary,
            "failed_checks": [],
        },
        "raw_output": "Isolate c:\n    the checker's whole output\nOK\n",
        "duration_seconds": 0.01,
        "timed_out": False,
        "cannot_run": False,
    }


@pytest.fixture
def verify(local):
    """``ivy_verify`` registered over ``entry.ivy`` in the workspace."""
    root, _events = local
    (root / "entry.ivy").write_text("#lang ivy1.7\n")
    mcp = CapturingMcp()
    verification.register_verification_tools(mcp, ToolContext(root=str(root)))
    stub = AsyncMock(side_effect=lambda **_: _check_run())
    with (
        patch.object(IvyRunner, "check", stub),
        patch.object(ServerInterpreter, "importable", return_value=True),
        patch.object(
            verify_journal, "journal_verify_result", return_value=[]
        ) as journal,
        patch.object(
            verification,
            "_record_fingerprint",
            side_effect=verification._record_fingerprint,
        ) as ledger,
    ):
        yield SimpleNamespace(
            tool=mcp.tools["ivy_verify"],
            stub=stub,
            journal=journal,
            ledger=ledger,
            entry=root / "entry.ivy",
        )


async def test_the_verify_fingerprint_ignores_use_cache_compact_and_timeout(verify):
    first = await verify.tool(relative_path="entry.ivy", isolate="c", use_cache=False)
    second = await verify.tool(
        relative_path="entry.ivy",
        isolate="c",
        use_cache=False,
        compact=False,
        timeout=60.0,
        protocol="bgp",
    )

    assert verify.stub.await_count == 1
    assert "recovered_from" not in first
    assert second["recovered_from"].startswith("ivy_verify-")
    # Written once, by the run: a recovery writes no journal row and no ledger row.
    assert verify.journal.call_count == 1
    assert verify.ledger.call_count == 1


async def test_a_recovered_verify_is_shaped_for_its_own_compact(verify):
    first = await verify.tool(relative_path="entry.ivy", isolate="c", compact=True)
    second = await verify.tool(relative_path="entry.ivy", isolate="c", compact=False)
    third = await verify.tool(relative_path="entry.ivy", isolate="c", compact=True)

    assert verify.stub.await_count == 1
    assert "raw_output" not in first
    assert second["recovered_from"].startswith("ivy_verify-")
    assert second["raw_output"].startswith("Isolate c:")
    assert third["recovered_from"] == second["recovered_from"]
    assert "raw_output" not in third


async def test_an_edit_to_the_verified_file_voids_a_verify_recovery(verify):
    await verify.tool(relative_path="entry.ivy", isolate="c")
    verify.entry.write_text("#lang ivy1.7\n# edited\n")
    second = await verify.tool(relative_path="entry.ivy", isolate="c")

    assert verify.stub.await_count == 2
    assert "recovered_from" not in second


async def test_another_isolate_is_another_verify(verify):
    await verify.tool(relative_path="entry.ivy", isolate="c")
    second = await verify.tool(relative_path="entry.ivy", isolate="d")

    assert verify.stub.await_count == 2
    assert "recovered_from" not in second


# --- a recovered verify's journal rows are its caller's ---------------------------

#: What a verify's journal writer says when it wrote nothing for a unit.
_NOT_JOURNALLED = "verify_result not journalled: "


def _journals(ctx, relative_path, isolate, result, protocol, **_):
    """A journal writer that files one row under *protocol* and warns about another."""
    result.setdefault("journal_event_ids", []).append("event-1")
    result["journal_protocol_dir"] = f"/journal/{protocol}"
    return [f"{_NOT_JOURNALLED}isolate d holds nothing to prove"]


def _from(session: str | None):
    """The ``mcp_ctx`` of a call a delegator of *session* sent this host."""
    meta = SimpleNamespace(
        model_extra={
            caller_meta.META_KEY: {
                "call_id": f"delegator-{session}",
                "session_id": session,
            }
        }
    )
    return http_ctx(meta)


async def _verify_twice(
    verify, first: dict, second: dict, *, journal=_journals
) -> tuple[dict, dict]:
    """Two identical verify checks, with *first*'s and *second*'s own arguments.

    *journal* is the run's journal writer. Returns the two answers as their
    callers read them.
    """
    verify.journal.side_effect = journal
    answers = []
    for own in (first, second):
        reply = await verify.tool(relative_path="entry.ivy", isolate="c", **own)
        answers.append(getattr(reply, "structuredContent", reply))
    assert verify.stub.await_count == 1
    assert answers[1]["recovered_from"].startswith("ivy_verify-")
    return answers[0], answers[1]


def _run_fields(answer: dict) -> tuple:
    """A verify answer's journal ids, journal home and not-journalled warnings."""
    return (
        answer.get("journal_event_ids"),
        answer.get("journal_protocol_dir"),
        [w for w in answer.get("warnings") or [] if w.startswith(_NOT_JOURNALLED)],
    )


@pytest.mark.parametrize(
    "caller",
    [
        pytest.param({"mcp_ctx": "A"}, id="a host's caller"),
        pytest.param({}, id="a local stdio run"),
    ],
)
async def test_a_recovery_by_the_same_session_and_protocol_keeps_the_runs_rows(
    verify, caller
):
    """Case (a): the session retries its own call, whose reply it never read."""
    own = {"protocol": "bgp"}
    if caller:
        own["mcp_ctx"] = _from(caller["mcp_ctx"])
    first, second = await _verify_twice(verify, dict(own), dict(own))

    assert _run_fields(first) == (
        ["event-1"],
        "/journal/bgp",
        [f"{_NOT_JOURNALLED}isolate d holds nothing to prove"],
    )
    assert _run_fields(second) == _run_fields(first)


async def test_a_recovery_by_another_session_drops_the_runs_rows(verify):
    """Case (b): another session's identical check names none of the run's rows."""
    first, second = await _verify_twice(
        verify,
        {"protocol": "bgp", "mcp_ctx": _from("A")},
        {"protocol": "bgp", "mcp_ctx": _from("B")},
    )

    assert _run_fields(first)[0] == ["event-1"]
    assert _run_fields(second) == (None, None, [])
    assert second["recovered_from"].startswith("ivy_verify-")


async def test_a_recovery_naming_another_protocol_drops_the_runs_rows(verify):
    """The rows are in the run's home, and its warnings answer the run's protocol."""
    first, second = await _verify_twice(
        verify,
        {"protocol": "bgp", "mcp_ctx": _from("A")},
        {"protocol": "quic", "mcp_ctx": _from("A")},
    )

    assert _run_fields(first)[1] == "/journal/bgp"
    assert _run_fields(second) == (None, None, [])


@pytest.mark.parametrize(
    "sessions",
    [
        pytest.param((None, None), id="neither named"),
        pytest.param(("A", None), id="the retry names none"),
        pytest.param((None, "A"), id="the run names none"),
    ],
)
async def test_a_recovery_where_a_session_is_unknown_drops_the_runs_rows(
    verify, sessions
):
    """An unstamped row already reads "not mine" to every reader."""
    first, second = await _verify_twice(
        verify,
        {"protocol": "bgp", "mcp_ctx": _from(sessions[0])},
        {"protocol": "bgp", "mcp_ctx": _from(sessions[1])},
    )

    assert _run_fields(first)[0] == ["event-1"]
    assert _run_fields(second) == (None, None, [])


@pytest.mark.parametrize(
    "warnings",
    [
        pytest.param([], id="none"),
        pytest.param(["an unrelated warning"], id="only an unrelated one"),
    ],
)
async def test_a_recovery_by_another_session_keeps_warnings_the_journal_never_wrote(
    verify, warnings
):
    """Only the run's journal ids and home differ; its unwritten warnings stay."""

    def journals_quietly(ctx, relative_path, isolate, result, protocol, **_):
        result.setdefault("journal_event_ids", []).append("event-1")
        result["journal_protocol_dir"] = f"/journal/{protocol}"
        result["warnings"] = list(warnings)
        return []

    first, second = await _verify_twice(
        verify,
        {"protocol": "bgp", "mcp_ctx": _from("A")},
        {"protocol": "bgp", "mcp_ctx": _from("B")},
        journal=journals_quietly,
    )

    assert first["warnings"] == warnings
    assert _run_fields(second) == (None, None, [])
    assert second["warnings"] == warnings


def test_a_runs_journal_warning_goes_and_an_unrelated_one_stays():
    """The mixed case: the run's own journal warning goes, the key and the rest stay."""
    result = {
        "journal_event_ids": ["event-1"],
        "journal_protocol_dir": "/journal/bgp",
        "warnings": [
            f"{_NOT_JOURNALLED}isolate d holds nothing to prove",
            "an unrelated warning",
        ],
        "success": True,
    }

    verify_journal.drop_run_journal(result)

    assert result == {"warnings": ["an unrelated warning"], "success": True}


# --- a reply lost in flight -------------------------------------------------------


@pytest.fixture
def held_port(local):
    """A sidecar host on ``_PORT`` holding no workspace, as the caller holds none."""
    old_port = sidecar_client.get_sidecar_port()
    sidecar_client.set_sidecar_port(_PORT)
    sidecar_client.set_sidecar_host_selection(_PORT, {"group": None, "layers": []})
    yield
    sidecar_client.set_sidecar_port(old_port)
    sidecar_client.set_sidecar_host_selection(None, None)


async def _lost(name: str, **kwargs) -> dict:
    """The delegated-hop dict of a *name* call whose reply was lost 612 s in."""
    runs: list = []

    async def body(timeout: float = 120.0, mode: str = ""):
        runs.append(timeout)
        return {"success": True}

    body.__name__ = name
    body.__qualname__ = name
    lost = LostInFlight(tool=name, elapsed_s=612.4, cause="no reply")
    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value=lost,
    ):
        result = await safe_tool(body)(mcp_ctx=http_ctx(), **kwargs)
    assert runs == []
    assert result.isError is True
    return result.structuredContent


@pytest.mark.usefixtures("held_port")
async def test_a_lost_verify_is_recoverable_and_says_how():
    data = await _lost("ivy_verify")

    assert data["recoverable"] is True
    assert data["message"] == (
        "Connection to the Ivy engine was lost 612 s into ivy_verify; the call may "
        "still complete on the engine" + _CLAUSE
    )
    assert data["outcome"]["reason"] == "still_computing"


@pytest.mark.usefixtures("held_port")
async def test_a_lost_index_is_not_recoverable_and_has_no_clause():
    data = await _lost("ivy_index")

    assert data["recoverable"] is False
    assert data["message"] == (
        "Connection to the Ivy engine was lost 612 s into ivy_index; the call may "
        "still complete on the engine."
    )


@pytest.mark.usefixtures("held_port")
@pytest.mark.parametrize("mode", ["full", "dashboard"])
async def test_a_lost_dashboard_alone_of_the_diagnostics_is_not_recoverable(mode):
    data = await _lost("ivy_diagnostics", mode=mode)

    assert data["recoverable"] is (mode == "full")
    assert ("retrying the same call" in data["message"]) is (mode == "full")


@pytest.mark.usefixtures("held_port")
async def test_the_clause_names_the_configured_retention(monkeypatch):
    monkeypatch.setenv("IVY_LSP_PROGRESS_RETENTION", "1800")
    reset_config()
    data = await _lost("ivy_verify")

    assert get_config().progress_retention == 1800
    assert "retrying the same call within 1800 s returns its result" in data["message"]


@pytest.mark.usefixtures("held_port")
async def test_with_no_retention_a_lost_reply_is_not_recoverable(monkeypatch):
    """A retention of 0 turns recovery off.

    A true flag with no clause would mislead, and a clause of "within 0 s"
    promises nothing.
    """
    monkeypatch.setenv("IVY_LSP_PROGRESS_RETENTION", "0")
    reset_config()
    data = await _lost("ivy_verify")

    assert data["recoverable"] is False
    assert data["message"] == (
        "Connection to the Ivy engine was lost 612 s into ivy_verify; the call may "
        "still complete on the engine."
    )


async def test_with_no_retention_nothing_is_kept_or_recovered(local, monkeypatch):
    """A retention of 0 means recovery is off: nothing is claimed, kept or joined."""
    monkeypatch.setenv("IVY_LSP_PROGRESS_RETENTION", "0")
    reset_config()
    # The registry's clock stands still, so no age decides it.
    monkeypatch.setattr(
        "ivy_lsp.infra.progress.time", SimpleNamespace(monotonic=lambda: 1000.0)
    )
    root, _events = local
    ctx, _ = _ctx(root)
    handler, runs = _counting("ivy_search", ctx)

    await handler()
    second = await handler()

    assert runs == ["a.ivy", "a.ivy"]
    assert "recovered_from" not in second
    assert _kept("ivy_search") is None


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _host_records() -> list[dict]:
    """The records of the calls the in-process host ran for a delegator."""
    return [v for v in progress.records() if v["extra"].get("caller_call_id")]


async def test_a_retry_after_a_lost_reply_is_answered_from_the_hosts_run(
    local, monkeypatch
):
    """Lost in flight, delegated again, answered from the record.

    A real FastMCP host over HTTP runs a covered body held by a gate; the
    delegator's deadline is shorter than the gate, so its first call returns
    lost in flight. The gate opens, the host's run finishes, and the same call
    delegated again inside the window carries ``recovered_from``.
    """
    import uvicorn
    from mcp.server.fastmcp import FastMCP

    root, _events = local
    host_ctx, _ = _ctx(root)
    gate = threading.Event()
    host_runs: list[str] = []

    async def ivy_search(relative_path: str = "a.ivy", timeout: float = 120.0):
        host_runs.append(relative_path)
        await asyncio.to_thread(gate.wait, 10)
        return {"success": True, "hits": [relative_path]}

    host = FastMCP("host")
    host.tool()(safe_tool(ivy_search, ctx=host_ctx))
    port = _free_port()
    main = threading.main_thread()
    # The host runs in the server's thread and never delegates to itself.
    monkeypatch.setattr(
        tools_mod,
        "get_sidecar_port",
        lambda: port if threading.current_thread() is main else None,
    )
    sidecar_client.set_sidecar_host_selection(port, {"group": None, "layers": []})
    # The delegator's own deadline is shorter than the gate; the host's, taken
    # when its wrapper was built above, is the tool's whole budget.
    monkeypatch.setenv("IVY_LSP_DELEGATION_MARGIN", "0")
    reset_config()
    monkeypatch.setattr(tools_mod, "_runner_deadline", lambda _tool, _kwargs: 0.5)
    delegator, delegator_runs = _counting(
        "ivy_search", ToolContext(root=str(root), staging_dir=None)
    )

    server = uvicorn.Server(
        uvicorn.Config(
            host.streamable_http_app(),
            host="127.0.0.1",
            port=port,
            log_level="error",
            # Without it, Config runs logging.config.dictConfig, which closes
            # every logging handler in this test process.
            log_config=None,
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        await _until(lambda: server.started)
        first = (await delegator(mcp_ctx=http_ctx())).structuredContent
        after_the_loss = [(v["phase"], v["detail"]) for v in _host_records()]
        gate.set()
        await _until(lambda: len(host_runs) == 1 and _host_records_finished())
        retry = await delegator(mcp_ctx=http_ctx())
    finally:
        gate.set()
        server.should_exit = True
        thread.join(timeout=5)

    # A server that did not stop would hold its port in a leaked daemon thread.
    assert not thread.is_alive(), "the host's server did not stop"
    text = retry.content[0].text
    seen = (after_the_loss, _host_records(), text[:600])
    assert delegator_runs == []
    assert first["outcome"]["reason"] == "still_computing"
    assert first["recoverable"] is True
    # The delegator giving up cancelled nothing on the host: its run went on.
    assert after_the_loss == [("running", None)], seen
    assert host_runs == ["a.ivy"], seen
    run, answer = _host_records()
    assert run["phase"] == "done", seen
    assert answer["extra"]["recovered_from"] == run["id"], seen
    # Under raw JSON the host's reply is text alone, which the delegator
    # passes on: the answer is read from it.
    second = json.loads(text[text.index("{") :])
    assert second["recovered_from"] == run["id"]
    assert second["hits"] == ["a.ivy"]


def _host_records_finished() -> bool:
    records = _host_records()
    return bool(records) and all(
        v["phase"] in ("done", "failed", "cancelled") for v in records
    )


# --- the header rows (ADR 0009) ----------------------------------------------------


def test_the_header_carries_recovered_from_completed_at_and_recoverable():
    result = {
        "outcome": oc.make("ivy_search", oc.PASS),
        "recovered_from": "ivy_search-1794233165669-4591926528",
        "completed_at": "2026-11-09T13:42:30+00:00",
        "recoverable": False,
    }
    parsed = oc.parse_reply_header(oc.format_reply_header(result))

    assert parsed["recovered_from"] == "ivy_search-1794233165669-4591926528"
    assert parsed["completed_at"] == "2026-11-09T13:42:30+00:00"
    assert parsed["recoverable"] is False


def test_a_coverage_diffs_own_recovered_list_is_not_a_header_row():
    result = {
        "outcome": oc.make("ivy_coverage", oc.PASS),
        "recovered": ["rfc9000:4.1"],
        "new_gaps": [],
    }
    header = oc.format_reply_header(result)

    # The diff's own list is no header row: no "Recovered" line is written
    # for it, and none reads back under its key.
    assert "**Recovered" not in header
    assert "recovered" not in oc.parse_reply_header(header)
