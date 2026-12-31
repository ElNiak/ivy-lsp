"""The index build takes the build lock; ``ivy_index`` invalidates before and inside it.

Engine-landing ticket 26, slice C (map #9's 32 rulings 3 and 4, read through 68 Q3, Q5
and Q11). An ``IndexBuilder`` build holds the process-wide build lock, holder ``index``,
from its outermost entry to its end -- ``build_all`` once for every protocol,
``build_protocol`` called directly for its own -- so it never overlaps a semantic-model
or requirement-graph build. The caller's ``on_complete`` runs inside that lock after the
build returns: ``ivy_index`` passes its ``WorkspaceContext`` reload and its cache
invalidation there (reading R3), so a build queued behind the index build reads the
fresh index and is not discarded by the invalidation (68's "Q3 + Q11 window, closed").
``ivy_index`` also invalidates before the build (68 Q3).

``ivy_analysis(mode="includes")`` and ``ivy_quality``'s include check read include lists
from the lexer tier and never take the parser lock (32 r4, 68 Q5).

Every test uses the real process-wide build lock. The autouse ``_build_lock_is_free``
fixture fails a test fast -- instead of hanging it -- when an earlier test leaked the
lock, and fails (and frees it for the next test) a test that leaks it.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any

# Without a tier-1 parser the zero-acquisition tests would pass vacuously.
import ivy.ivy_parser  # noqa: F401
import pytest

from ivy_lsp.core.parsing import parser_session
from ivy_lsp.core.parsing.parser_session import ParserSession, build_lock_holder
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.infra.progress import progress
from ivy_lsp.lsp.index_builder import IndexBuilder, IndexJob
from tests.helpers.build_lock import (
    assert_fixture_asks_for_the_lock,
    build_lock_is_free,
)
from tests.helpers.lazy_builds import GatedBuild, capture_server_log
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.parser_sessions import count_parser_sessions
from tests.helpers.started_threads import (
    STARTED,
    join_builder_threads,
    track_started_threads,
    wait_for,
)
from tests.helpers.stored_index_load import LoadedContext

pytestmark = pytest.mark.unit

_SERVER_LOGGER = "ivy_lsp.mcp.server"
_INDEX_LOGGER = "ivy_lsp.lsp.index_builder"

_ACQUIRED_RE = (
    r"(?P<subject>\w+) build acquired the build lock after waiting (?P<wait>\d+\.\d) s "
    r"(?:behind (?P<behind>\S+)|\(no other build held it\)); "
    r"(?:its (?P<budget>[\d.]+) s reporting deadline starts now"
    r"|it has no reporting deadline)"
)


@pytest.fixture(autouse=True)
def _track_started_threads(monkeypatch):
    yield from track_started_threads(monkeypatch)


@pytest.fixture
def make_state(make_budgeted_state):
    """The state factory of ``tests/helpers/lazy_builds.py``."""
    return make_budgeted_state


@pytest.fixture(autouse=True)
def _capture_info(caplog):
    capture_server_log(caplog)


# Release events of every build a test holds; set at teardown so a failing test cannot
# leave a build -- and with it the process-wide build lock -- held for the next one.
_HELD: list[threading.Event] = []


def _held(event: threading.Event) -> threading.Event:
    _HELD.append(event)
    return event


def _gated(result) -> GatedBuild:
    build = GatedBuild(result=result)
    _held(build.release)
    return build


@pytest.fixture(autouse=True)
def _build_lock_is_free(_track_started_threads):
    """Start with the process-wide build lock free, and leave it free.

    Depends on the thread tracker so it is torn down first, while the tracker still
    lists the threads its join must wait for. A test using ``make_state`` releases
    its held builds in the test body: ``make_state`` tears down (and joins) before
    this fixture does.
    """
    try:
        wait_for(lambda: build_lock_holder() is None, timeout=10.0)
        # A lock leaked with its holder's name cleared reads as free above. This also
        # fails when releasing the lock does not free it.
        assert build_lock_is_free()
    except AssertionError:
        pytest.fail(
            "the build lock was still held when this test started "
            f"(holder: {build_lock_holder()}); a build leaked by an earlier test"
        )
    _HELD.clear()
    yield
    for event in _HELD:
        event.set()
    _HELD.clear()
    join_builder_threads()
    holder = build_lock_holder()
    if holder is not None or not build_lock_is_free():
        # Freed here so one leak fails one test, not every later test in
        # this xdist worker.
        parser_session.release_build_lock()
        pytest.fail(f"this test left the build lock held by {holder}")


def test_the_fixture_fails_a_test_that_meets_or_leaves_a_held_lock(request):
    assert_fixture_asks_for_the_lock(request, _build_lock_is_free, None)


def _workspace(root: Path, protocols: tuple[str, ...] = ("quic",)) -> Path:
    """A workspace whose protocols each hold one ``.ivy`` source."""
    for protocol in protocols:
        proto = root / "protocol-testing" / protocol
        proto.mkdir(parents=True)
        (proto / f"{protocol}_types.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
    return root


def _index_builder(ws: Path) -> IndexBuilder:
    config = WorkspaceConfig(workspace_root=str(ws), detected_by="test")
    return IndexBuilder(str(ws), config, workers=1)


def _observe_body(monkeypatch, record) -> None:
    """Make the per-protocol body call *record(protocol_dir)* at entry, then stop.

    ``_create_protocol_resolver`` is the body's first step past its source count;
    returning ``None`` from it ends the protocol's build as ``empty`` without
    staging or parsing.
    """

    def _entry(self, protocol_dir):
        return record(protocol_dir)

    monkeypatch.setattr(IndexBuilder, "_create_protocol_resolver", _entry)


@pytest.fixture
def index_pool():
    """One thread for an index build; its future carries the result or the raise.

    At teardown every held build is released before the thread is joined, so a failing
    test's index build -- queued behind a held model build -- cannot hang the join.
    """
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="index-build"
    )
    yield pool
    for event in _HELD:
        event.set()
    pool.shutdown(wait=True)


def _own_records(caplog) -> list[logging.LogRecord]:
    own = {t.ident for t in STARTED} | {threading.get_ident()}
    return [r for r in caplog.records if r.thread in own]


# --- an index build and a model build never overlap (68 Q3, Q11) ----------------------


def test_an_index_build_waits_for_a_running_model_build(
    make_state, index_pool, tmp_path, monkeypatch
):
    state = make_state(budget=30.0)
    model = _gated(object())
    state._build_model = model
    ws = _workspace(tmp_path / "ws")
    entries: list[bool] = []
    _observe_body(
        monkeypatch, lambda _d: entries.append(state._model_builder.value is not None)
    )

    try:
        assert asyncio.run(state.get_model_or_none(0.0)) is None
        assert model.started.wait(5), "the model build never started"
        future = index_pool.submit(
            _index_builder(ws).build_protocol, str(ws / "protocol-testing" / "quic")
        )
        time.sleep(0.3)
        assert (
            entries == []
        ), "the index build entered its body while the model build ran"
        assert not future.done()
        assert build_lock_holder()[0] == "semantic_model"
    finally:
        model.release.set()

    assert future.result(timeout=10)["protocol"] == "quic"
    assert entries == [True], "the index body ran before the model build landed"


def test_an_index_build_waits_for_a_superseded_model_build_to_exit(
    make_state, index_pool, tmp_path, monkeypatch, caplog
):
    """An index build waits for a model build that was superseded (68 Q3).

    ``ivy_index``'s invalidate-before supersedes a running model build (51 r4), and the
    index build waits for that build's thread rather than overlapping it.
    """
    state = make_state(budget=30.0)
    model = _gated(object())
    state._build_model = model
    ws = _workspace(tmp_path / "ws")
    entries: list[tuple[bool, int]] = []

    def _record(_protocol_dir):
        superseded = [
            r
            for r in _own_records(caplog)
            if "superseded by invalidate()" in r.getMessage()
        ]
        entries.append((state._model_builder.value is None, len(superseded)))

    _observe_body(monkeypatch, _record)

    try:
        assert asyncio.run(state.get_model_or_none(0.0)) is None
        assert model.started.wait(5), "the model build never started"
        state.invalidate_caches()
        assert state._model_builder.is_current_build() is False
        future = index_pool.submit(
            _index_builder(ws).build_protocol, str(ws / "protocol-testing" / "quic")
        )
        time.sleep(0.3)
        assert entries == [], "the index build overlapped a superseded model build"
    finally:
        model.release.set()

    assert future.result(timeout=10)["protocol"] == "quic"
    assert entries == [(True, 1)], "the index body ran before the model build exited"


def test_a_queued_model_build_acquires_only_after_the_in_lock_invalidation(
    make_state, index_pool, tmp_path, monkeypatch, caplog
):
    """The Q3 + Q11 window, closed, for a model build queued behind an index build.

    ``on_complete``'s invalidation precedes the queued build's acquisition, so the
    queued build adopts the new generation and is not discarded (68 Q8).

    This asserts the ordering only. That the build then reads the fresh workspace
    context is asserted in ``test_index_build_job.py``.
    """
    state = make_state(budget=30.0)
    ws = _workspace(tmp_path / "ws")
    order: list[str] = []
    seen: dict[str, Any] = {}
    entered = threading.Event()
    release_index = _held(threading.Event())

    def _hold_index(_protocol_dir):
        entered.set()
        assert release_index.wait(30), "the test never released the index build"
        order.append("index body")

    def _model():
        order.append("model build")
        seen["current"] = state._model_builder.is_current_build()
        return object()

    def _on_complete():
        seen["holder_in_callback"] = build_lock_holder()
        state.invalidate_caches()
        order.append("on_complete invalidated")

    state._build_model = _model
    _observe_body(monkeypatch, _hold_index)

    future = index_pool.submit(
        lambda: _index_builder(ws).build_protocol(
            str(ws / "protocol-testing" / "quic"), on_complete=_on_complete
        )
    )
    try:
        assert entered.wait(5), "the index build never entered its body"
        assert asyncio.run(state.get_model_or_none(0.0)) is None
        wait_for(lambda: state.get_model_status().get("state") == "queued")
        assert state.get_model_status()["behind"] == "index"
    finally:
        release_index.set()
    assert future.result(timeout=10)["protocol"] == "quic"
    wait_for(lambda: state.semantic_model is not None)
    join_builder_threads()

    assert order == ["index body", "on_complete invalidated", "model build"], order
    assert seen["holder_in_callback"][0] == "index"
    assert seen["current"] is True, "the queued build was superseded by on_complete"
    server_messages = [
        r.getMessage() for r in _own_records(caplog) if r.name == _SERVER_LOGGER
    ]
    acquired = [
        m
        for m in server_messages
        if m.startswith("SemanticModel build acquired the build lock")
    ]
    assert len(acquired) == 1, server_messages
    assert re.fullmatch(_ACQUIRED_RE, acquired[0])["behind"] == "index"


# --- build_all and build_protocol take the lock once, at their outermost entry (68 Q11)


def test_build_all_takes_the_build_lock_once_for_every_protocol(
    index_pool, tmp_path, monkeypatch
):
    ws = _workspace(tmp_path / "ws", ("bgp", "quic"))
    holders: list[Any] = []
    acquisitions: list[str] = []
    real_acquire = parser_session.acquire_build_lock

    def _counting_acquire(holder: str) -> None:
        acquisitions.append(holder)
        real_acquire(holder)

    monkeypatch.setattr(parser_session, "acquire_build_lock", _counting_acquire)
    _observe_body(monkeypatch, lambda _d: holders.append(build_lock_holder()))

    # A re-entrant acquire would deadlock the build's thread; the timeout
    # bounds the wait.
    future = index_pool.submit(_index_builder(ws).build_all)
    try:
        summaries = future.result(timeout=10)
    except concurrent.futures.TimeoutError:
        parser_session.release_build_lock()
        pytest.fail("build_all deadlocked: it re-acquired the non-reentrant build lock")

    assert [s["protocol"] for s in summaries] == ["bgp", "quic"]
    assert [h[0] if h else None for h in holders] == ["index", "index"]
    assert acquisitions == [
        "index"
    ], "build_all must take the lock once, not per protocol"
    assert build_lock_holder() is None


def test_build_protocol_holds_the_build_lock_as_index_and_frees_it(
    tmp_path, monkeypatch
):
    ws = _workspace(tmp_path / "ws")
    holders: list[Any] = []
    _observe_body(monkeypatch, lambda _d: holders.append(build_lock_holder()))

    summary = _index_builder(ws).build_protocol(str(ws / "protocol-testing" / "quic"))

    assert summary["protocol"] == "quic"
    assert [h[0] if h else None for h in holders] == ["index"]
    assert build_lock_holder() is None


def _call_entry(entry: str, ws: Path, **kwargs):
    builder = _index_builder(ws)
    if entry == "build_all":
        return builder.build_all(**kwargs)
    return builder.build_protocol(str(ws / "protocol-testing" / "quic"), **kwargs)


def test_a_raising_body_still_releases_the_build_lock_and_skips_on_complete(
    tmp_path, monkeypatch
):
    ws = _workspace(tmp_path / "ws")
    calls: list[str] = []

    def _boom(_protocol_dir):
        raise RuntimeError("body failed")

    _observe_body(monkeypatch, _boom)

    with pytest.raises(RuntimeError, match="body failed"):
        _call_entry(
            "build_protocol", ws, on_complete=lambda: calls.append("on_complete")
        )

    assert build_lock_holder() is None
    # Only a build that returns completes: as before, a raise skips the
    # reload and invalidation.
    assert calls == []


def test_a_build_of_every_protocol_returns_what_raised_and_releases_the_lock(
    tmp_path, monkeypatch
):
    ws = _workspace(tmp_path / "ws")

    def _boom(_protocol_dir):
        raise RuntimeError("body failed")

    _observe_body(monkeypatch, _boom)

    [summary] = _call_entry("build_all", ws)

    assert (summary["protocol"], summary["status"]) == ("quic", "failed")
    assert summary["errors"] == ["The build failed. RuntimeError: body failed"]
    assert build_lock_holder() is None


def test_a_job_counts_the_protocol_whose_build_raised_as_failed(tmp_path, monkeypatch):
    ws = _workspace(tmp_path / "ws", ("bgp", "quic"))
    job = IndexJob(str(ws), ["bgp", "quic"], every=True)

    def _boom(protocol_dir):
        if protocol_dir.endswith("bgp"):
            raise RuntimeError("body failed")

    _observe_body(monkeypatch, _boom)
    config = WorkspaceConfig(workspace_root=str(ws), detected_by="test")

    summaries = IndexBuilder(str(ws), config, workers=1, job=job).build_all()
    assert [s["status"] for s in job.summaries()] == ["failed", "empty"]
    job.end(summaries)

    assert progress.get("index:all")["phase"] == "failed"
    assert job.how_far() == (
        "1 of 2 protocols done; bgp failed: The build failed. RuntimeError: body failed"
    )


@pytest.mark.parametrize("entry", ["build_all", "build_protocol"])
def test_on_complete_runs_inside_the_build_lock_after_the_body(
    entry, tmp_path, monkeypatch
):
    ws = _workspace(tmp_path / "ws")
    order: list[tuple[str, Any]] = []
    _observe_body(monkeypatch, lambda _d: order.append(("body", build_lock_holder())))

    _call_entry(
        entry,
        ws,
        on_complete=lambda: order.append(("on_complete", build_lock_holder())),
    )

    assert [step for step, _ in order] == ["body", "on_complete"]
    assert [holder[0] for _, holder in order] == ["index", "index"]
    assert build_lock_holder() is None


@pytest.mark.parametrize("entry", ["build_all", "build_protocol"])
def test_a_raising_on_complete_is_a_warning_and_the_lock_is_released(
    entry, tmp_path, monkeypatch, caplog
):
    ws = _workspace(tmp_path / "ws")
    _observe_body(monkeypatch, lambda _d: None)

    def _boom():
        raise RuntimeError("callback failed")

    result = _call_entry(entry, ws, on_complete=_boom)

    summaries = result if entry == "build_all" else [result]
    assert [s["protocol"] for s in summaries] == ["quic"]
    assert build_lock_holder() is None
    warnings = [
        r
        for r in caplog.records
        if r.name == _INDEX_LOGGER
        and r.levelno == logging.WARNING
        and "on_complete callback raised" in r.getMessage()
    ]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
    assert warnings[0].exc_info is not None
    assert "callback failed" in str(warnings[0].exc_info[1])


# --- ivy_index: invalidate first, reload then invalidate inside the build (68 Q3, R3)


def _tool_context(ws: Path):
    from ivy_lsp.mcp.context import ToolContext

    return ToolContext(root=str(ws), staging_dir=None)


async def _call(ctx, tool: str, **args: Any) -> dict[str, Any]:
    from ivy_lsp.mcp.server import create_mcp_app

    result = await create_mcp_app(ctx).call_tool(tool, args)
    return json.loads(extract_text(result))


@pytest.mark.parametrize("protocol", ["quic", "all"])
async def test_ivy_index_invalidates_before_the_build_and_after_the_reload_inside_it(
    protocol, tmp_path, monkeypatch, caplog
):
    ws = _workspace(tmp_path / "ws")
    ctx = _tool_context(ws)
    order: list[str] = []
    passed: dict[str, Any] = {}
    reloaded = LoadedContext()

    ctx.invalidate_caches = lambda: order.append("invalidate")
    ctx.workspace_context = LoadedContext()

    def _load(cls, root):
        order.append("reload")
        return reloaded

    monkeypatch.setattr(WorkspaceContext, "load", classmethod(_load))
    summary = {"protocol": "quic", "status": "empty", "files": 0, "files_available": 0}

    def _build_protocol(self, protocol_dir, *, on_complete=None):
        order.append("build")
        passed["on_complete"] = on_complete
        if on_complete is not None:
            on_complete()
        return dict(summary)

    def _build_all(self, *, on_complete=None):
        return [_build_protocol(self, None, on_complete=on_complete)]

    monkeypatch.setattr(IndexBuilder, "build_protocol", _build_protocol)
    monkeypatch.setattr(IndexBuilder, "build_all", _build_all)

    data = await _call(ctx, "ivy_index", protocol=protocol)

    assert data["summaries"][0]["protocol"] == "quic", data
    assert order == ["invalidate", "build", "reload", "invalidate"], order
    assert passed["on_complete"] is not None
    assert ctx.workspace_context is reloaded
    before = [
        r
        for r in caplog.records
        if r.levelno == logging.INFO
        and "Invalidated model caches before" in r.getMessage()
    ]
    assert len(before) == 1


async def test_ivy_index_invalidates_outside_then_inside_the_real_build_lock(tmp_path):
    """``ivy_index`` invalidates outside, then inside the lock.

    This runs end to end through the real ``IndexBuilder``. The invalidate-before
    runs with the build lock free, the reload and the invalidate-after while the
    index build holds it.
    """
    ws = _workspace(tmp_path / "ws")
    ctx = _tool_context(ws)
    holders: list[Any] = []
    ctx.invalidate_caches = lambda: holders.append(build_lock_holder())
    ctx.workspace_context = LoadedContext()

    data = await _call(ctx, "ivy_index", protocol="quic")

    assert data["summaries"][0]["status"] == "ok", data
    assert [h[0] if h else None for h in holders] == [None, "index"]
    assert isinstance(ctx.workspace_context, WorkspaceContext)
    assert "quic" in ctx.workspace_context.protocol_indexes
    assert build_lock_holder() is None


# --- read-only tools never take the parser lock (32 r4, 68 Q5) ------------------------


@pytest.fixture
def counting_parser_lock(monkeypatch) -> list[str]:
    return count_parser_sessions(monkeypatch)


def _include_workspace(root: Path) -> Path:
    """``types`` <- ``conn`` <- ``top``, each include resolvable from its own folder."""
    root.mkdir(parents=True)
    (root / "types.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
    (root / "conn.ivy").write_text("#lang ivy1.7\n\ninclude types\n\ntype pkt\n")
    (root / "top.ivy").write_text("#lang ivy1.7\n\ninclude conn\n\ntype top_t\n")
    return root


def test_the_counting_proxy_sees_a_parser_session_and_a_tier_1_extraction(
    counting_parser_lock, tmp_path
):
    """The control: a parse taking the lock is counted, so the zero counts can fail."""
    with ParserSession(holder="control"):
        pass
    assert len(counting_parser_lock) == 1

    ws = _include_workspace(tmp_path / "ws")
    source = (ws / "conn.ivy").read_text()
    result = TieredExtractor().extract(source, str(ws / "conn.ivy"))

    assert result.tier_used == 1
    assert len(counting_parser_lock) == 2


async def test_ivy_analysis_includes_takes_the_parser_lock_zero_times(
    counting_parser_lock, tmp_path
):
    from ivy_lsp.mcp.server import McpServerState

    ws = _include_workspace(tmp_path / "ws")
    state = McpServerState(root=str(ws))
    try:
        data = await _call(
            state.build_tool_context(), "ivy_analysis", mode="includes", detail="full"
        )
    finally:
        state._tool_executor.shutdown(wait=True)

    assert counting_parser_lock == []
    files = data["files"]
    assert sorted(files) == ["conn.ivy", "top.ivy", "types.ivy"], data
    assert files["conn.ivy"]["includes"] == ["types"]
    assert "conn" in files["top.ivy"]["includes"]
    assert files["types.ivy"]["includes"] == []


async def test_ivy_quality_include_check_takes_the_parser_lock_zero_times(
    counting_parser_lock, tmp_path
):
    from ivy_lsp.mcp.server import McpServerState

    stack = tmp_path / "ws" / "protocol-testing" / "minip" / "minip_stack"
    stack.mkdir(parents=True)
    (stack / "minip_types.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
    (stack / "minip_conn.ivy").write_text(
        "#lang ivy1.7\n\ninclude minip_types\n\ntype pkt\n"
    )
    (stack / "minip_test_basic.ivy").write_text(
        "#lang ivy1.7\n\ninclude minip_types\ninclude minip_conn\n\ntype t\n"
    )
    (stack / "bad_inc.ivy").write_text(
        "#lang ivy1.7\n\ninclude nonexistent_module\n\ntype x\n"
    )
    state = McpServerState(root=str(tmp_path / "ws"))
    try:
        data = await _call(
            state.build_tool_context(),
            "ivy_quality",
            mode="gate",
            protocol="minip",
            gate_level="minimal",
        )
    finally:
        state._tool_executor.shutdown(wait=True)

    assert counting_parser_lock == []
    check = next(c for c in data["checks"] if c["check"] == "includes_resolve")
    assert check["passed"] is False
    assert [u["include"] for u in check["unresolved"]] == ["nonexistent_module"]


async def test_ivy_status_probes_the_same_tiers_through_the_lexer_only_extractor(
    tmp_path,
):
    """``probe_tiers`` reads no tier flag: ``parsing_tiers`` is unchanged."""
    from ivy_lsp.mcp.context import ToolContext

    ctx = ToolContext(root=str(tmp_path))
    data = await _call(ctx, "ivy_status", mode="capabilities")

    assert data["parsing_tiers"] == TieredExtractor().probe_tiers()
