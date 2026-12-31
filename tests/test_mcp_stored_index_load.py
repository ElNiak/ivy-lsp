"""A build the MCP process starts waits for the process's stored-index load.

The standalone MCP process registers its tools, then a thread loads, at the start's
pre-warm or at the first call after a start that deferred the load, the stored indexes.
A model or graph build started meanwhile used to read ``workspace_context`` as ``None``
and rebuild every protocol from source. ``McpServerState.stored_index_load`` records the
load: it reads loading before the thread starts, the thread ends it, and the two build
functions wait while it reads loading. A state built without ``prewarm()`` reads not
started and builds at once, as before. These tests start the load as a process with both
pre-warm options off does: the start defers it, and the first use starts it
(``start_the_load``).

Builds are started through ``get_model_or_none(timeout=0)`` and the graph builder's
``get_or_wait(0)`` and waited on through ``wait_for_active()``.

A tool call during the load waits for it only briefly, polling on the event loop, then
is told the build is queued, waiting for the stored-index load; ``ivy_status`` and
``ivy_readback`` say the load is in progress rather than that nothing is loaded. Those
tests shorten ``server.STORED_INDEX_LOAD_WAIT_SECONDS``; one pins its value.

An ``ivy_index`` build that finishes during the load owes the record a reload: the
pre-warm reads the stored indexes again before the load ends, hands only the final
context to both holders, and drops the file caches but never the builders. Outside the
load, ``ivy_index``'s callback reloads what both read. So does the look before each
tool call when the disk holds another index. Either keeps the index in use of a protocol
whose manifest is gone or cannot be read just then, and compares it with the sources: a
copy that then reads ``stale_major`` gives no model. While none of the protocol's files
in the index can be looked at, and a closed folder is why for at least one, nothing says
whether they changed: the copy goes on answering, whatever it reads. Its status is the
one it had, unless the excluded folders are known to have changed or a file to be gone.
It is compared once the folder can be entered.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ivy_lsp.core.parsing import parser_session
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig, detect_ivy_workspace
from ivy_lsp.infra.progress import progress
from ivy_lsp.lsp import index_writer
from ivy_lsp.lsp.index_builder import IndexBuilder
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp import server, startup
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState, create_mcp_app
from ivy_lsp.mcp.tools import queued_waiting_for
from ivy_lsp.mcp.tools._helpers import get_model_or_error
from ivy_lsp.mcp.tools.readback import register_readback_tools
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.started_threads import wait_for
from tests.helpers.stored_index_load import (
    BOUND,
    LATE,
    ROOMY_BOUND,
    TOOLS_LOGGER,
    LoadedContext,
    assert_ran_locally,
    coverage_diff,
    join_the_load,
    loading_state,
    note_present_threads,
    set_bound,
    start_the_load,
    timed,
)

pytestmark = pytest.mark.unit

_SERVER_LOGGER = "ivy_lsp.mcp.server"
_WAIT_STARTS = "waits for the stored-index load"
_WAIT_ENDS = "for the stored-index load, which"


def _logged(caplog, text: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if text in r.getMessage()]


@pytest.fixture(autouse=True)
def _note_present_threads():
    yield from note_present_threads()


@pytest.fixture
def make_state(make_deferring_state):
    """The state factory of ``tests/helpers/stored_index_load.py``."""
    return make_deferring_state


@pytest.fixture
def builds(monkeypatch):
    """Record the ``workspace_context`` each model and graph build receives."""
    seen: dict[str, list] = {"model": [], "graph": []}
    results = {"model": object(), "graph": object()}

    def _model(**kwargs):
        seen["model"].append(kwargs["workspace_context"])
        return results["model"]

    def _graph(**kwargs):
        seen["graph"].append(kwargs["workspace_context"])
        return results["graph"]

    monkeypatch.setattr("ivy_lsp.mcp.server.build_mcp_model", _model)
    monkeypatch.setattr("ivy_lsp.mcp.server.build_requirement_graph", _graph)
    return seen, results


def test_a_model_build_waits_for_the_stored_index_load(
    make_state, slow_load, builds, caplog
):
    seen, results = builds
    state = make_state()
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        start_the_load(state)
        assert asyncio.run(state.get_model_or_none(timeout=0)) is None
        wait_for(lambda: seen["model"] or _logged(caplog, _WAIT_STARTS), timeout=10.0)
        assert seen["model"] == [], "the build ran before the stored-index load ended"
        slow_load.release.set()
        asyncio.run(state._model_builder.wait_for_active())

    assert seen["model"] == [slow_load.context]
    assert state.semantic_model is results["model"]
    ended = _logged(caplog, _WAIT_ENDS)
    assert len(ended) == 1 and ended[0].startswith("[MCP-INDEX] "), ended
    assert ended[0].endswith("which loaded"), ended


def test_a_graph_build_waits_for_the_stored_index_load(
    make_state, slow_load, builds, caplog
):
    seen, results = builds
    state = make_state()
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        start_the_load(state)
        assert asyncio.run(state._graph_builder.get_or_wait(0)) is None
        wait_for(lambda: seen["graph"] or _logged(caplog, _WAIT_STARTS), timeout=10.0)
        assert seen["graph"] == [], "the build ran before the stored-index load ended"
        slow_load.release.set()
        asyncio.run(state._graph_builder.wait_for_active())

    assert seen["graph"] == [slow_load.context]
    assert state._graph_builder.value is results["graph"]
    started = _logged(caplog, _WAIT_STARTS)
    assert len(started) == 1 and started[0].startswith("[MCP-INDEX] "), started


@pytest.mark.parametrize(
    "record_id, build_target",
    [
        ("semantic_model", "ivy_lsp.mcp.server.build_mcp_model"),
        ("requirement_graph", "ivy_lsp.mcp.server.build_requirement_graph"),
    ],
)
def test_a_build_waiting_for_the_stored_index_load_reads_queued_for_it(
    make_state, slow_load, monkeypatch, record_id, build_target
):
    progress.clear()
    at_build: list = []

    def _build(**kwargs):
        at_build.append(progress.get(record_id))
        return object()

    monkeypatch.setattr(build_target, _build)
    state = make_state()
    builder = (
        state._model_builder if record_id == "semantic_model" else state._graph_builder
    )
    state.prewarm()
    assert asyncio.run(builder.get_or_wait(0)) is None
    wait_for(
        lambda: (progress.get(record_id) or {}).get("detail")
        == "waiting for the stored-index load",
        timeout=10.0,
    )
    requeued = progress.get(record_id)
    assert requeued["phase"] == "queued"
    # Back to queued after acquisition, whose deadline clock already runs:
    # the countdown stays, and the gate wait before it is kept in queued_s.
    assert requeued["budget_remaining_s"] is not None
    assert "queued_s" in requeued["extra"]
    slow_load.release.set()
    asyncio.run(builder.wait_for_active())

    # Running again once the load ended, before the build function ran.
    ((phase, detail),) = [(view["phase"], view["detail"]) for view in at_build]
    assert (phase, detail) == ("running", None)
    assert progress.get(record_id)["phase"] == "done"
    progress.clear()


def test_a_failed_load_releases_the_waiting_build_with_no_context(
    make_state, slow_load, builds, caplog
):
    seen, _ = builds
    slow_load.error = RuntimeError("boom")
    state = make_state()
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        start_the_load(state)
        assert asyncio.run(state.get_model_or_none(timeout=0)) is None
        wait_for(lambda: seen["model"] or _logged(caplog, _WAIT_STARTS), timeout=10.0)
        assert seen["model"] == []
        slow_load.release.set()
        asyncio.run(state._model_builder.wait_for_active())

    assert seen["model"] == [None]
    assert state.stored_index_load.snapshot() == {
        "state": "failed",
        "error": "RuntimeError: boom",
    }
    ended = _logged(caplog, _WAIT_ENDS)
    assert len(ended) == 1 and ended[0].endswith("which failed"), ended


@pytest.fixture
def model_build_calls(tmp_path, monkeypatch):
    """Run the real model build on one indexed protocol; record its keywords.

    The protocol has a manifest on disk, so its rebuilt model is never written
    and lands in a "Rebuilt in memory only" line.
    """
    from ivy_lsp.core.semantic.model import SemanticModel
    from ivy_lsp.core.semantic.nodes import RfcRequirement
    from ivy_lsp.mcp import model_builder

    proto_dir = tmp_path / "protocol-testing" / "quic"
    (proto_dir / ".ivy-index").mkdir(parents=True)
    (proto_dir / "quic.ivy").write_text("#lang ivy1.7\n")
    (proto_dir / ".ivy-index" / "manifest.json").write_text('{"files": {}}')

    def _fake_build(root, find_files_fn, **kwargs):
        model = SemanticModel()
        model.add_node(
            RfcRequirement(
                id=root, rfc="RFC9000", section="4.1", text="...", level="MUST"
            )
        )
        return model

    monkeypatch.setattr(
        "ivy_lsp.core.semantic.model_builder.build_semantic_model", _fake_build
    )
    calls: list[dict] = []

    def _recording(**kwargs):
        calls.append(kwargs)
        return model_builder.build_mcp_model(**kwargs)

    monkeypatch.setattr("ivy_lsp.mcp.server.build_mcp_model", _recording)
    return calls


def test_a_failed_load_hands_its_error_to_the_model_build(
    make_state, slow_load, model_build_calls, caplog
):
    slow_load.error = RuntimeError("boom")
    state = make_state()
    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.model_builder"):
        start_the_load(state)
        assert asyncio.run(state.get_model_or_none(timeout=0)) is None
        slow_load.release.set()
        asyncio.run(state._model_builder.wait_for_active())

    assert [c["workspace_context"] for c in model_build_calls] == [None]
    assert model_build_calls[0]["stored_index_load_error"] == "RuntimeError: boom"
    rebuilt = _logged(caplog, "Loaded semantic model")
    assert len(rebuilt) == 1, rebuilt
    assert rebuilt[0].endswith(
        "(rebuilt quic(the stored-index load failed: RuntimeError: boom))"
    ), rebuilt
    memory_only = _logged(caplog, "Rebuilt in memory only")
    assert len(memory_only) == 1 and "RuntimeError: boom" in memory_only[0]
    assert "every start" not in memory_only[0]


def test_a_state_with_no_load_hands_the_model_build_no_error(
    make_state, model_build_calls, caplog
):
    state = make_state()
    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.model_builder"):
        asyncio.run(state.get_model_or_none(timeout=0))
        asyncio.run(state._model_builder.wait_for_active())

    assert model_build_calls[0]["stored_index_load_error"] is None
    rebuilt = _logged(caplog, "Loaded semantic model")
    assert rebuilt[0].endswith("(rebuilt quic(stored indexes not loaded))"), rebuilt


def test_a_load_thread_that_dies_mid_load_still_releases_the_build(
    make_state, slow_load, builds
):
    """What no ``except Exception`` catches ends the thread; the record still ends."""
    seen, _ = builds
    slow_load.error = SystemExit("stopped")
    state = make_state()
    start_the_load(state)
    assert asyncio.run(state.get_model_or_none(timeout=0)) is None
    slow_load.release.set()
    join_the_load()

    assert state.stored_index_load.snapshot() == {
        "state": "failed",
        "error": "the first-use load thread stopped before the stored-index load ended",
    }
    asyncio.run(state._model_builder.wait_for_active())
    assert seen["model"] == [None]


def test_a_state_with_no_prewarm_builds_at_once_without_a_context(
    make_state, builds, caplog
):
    seen, results = builds
    state = make_state()
    assert state.stored_index_load.snapshot() == {"state": "not_started"}
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        asyncio.run(state.get_model_or_none(timeout=0))
        asyncio.run(state._model_builder.wait_for_active())

    assert seen["model"] == [None]
    assert state.semantic_model is results["model"]
    assert not _logged(caplog, "stored-index load")


def test_the_record_reads_loading_as_soon_as_the_load_starts(make_state, slow_load):
    state = make_state()
    start_the_load(state)

    snapshot = state.stored_index_load.snapshot()
    assert snapshot["state"] == "loading"
    assert set(snapshot) == {"state", "seconds"}
    assert isinstance(snapshot["seconds"], float) and snapshot["seconds"] >= 0
    assert state.stored_index_load.is_loading()

    slow_load.release.set()
    join_the_load()
    assert state.stored_index_load.snapshot() == {"state": "loaded"}
    assert not state.stored_index_load.is_loading()


def test_the_default_tool_context_reads_not_started(tmp_path):
    ctx = ToolContext(root=str(tmp_path), staging_dir=None)

    assert ctx.get_stored_index_load() == {"state": "not_started"}


def test_a_built_tool_context_reads_the_states_record(make_state, slow_load):
    state = make_state()
    ctx = state.build_tool_context()
    assert ctx.get_stored_index_load() == {"state": "not_started"}

    start_the_load(state, ctx)
    assert ctx.get_stored_index_load()["state"] == "loading"

    slow_load.release.set()
    join_the_load()
    assert ctx.get_stored_index_load() == {"state": "loaded"}
    assert ctx.workspace_context is slow_load.context


@pytest.fixture
def recorded_states(monkeypatch):
    """Record every ``McpServerState`` that ``start_mcp`` builds."""
    built: list[McpServerState] = []

    class _Recording(McpServerState):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(startup, "McpServerState", _Recording)
    yield built
    for state in built:
        state._tool_executor.shutdown(wait=False)


@pytest.mark.parametrize(
    "error, outcome",
    [
        (None, {"state": "loaded"}),
        (RuntimeError("boom"), {"state": "failed", "error": "RuntimeError: boom"}),
    ],
    ids=["loaded", "failed"],
)
def test_the_synchronous_start_path_records_its_load(
    tmp_path, slow_load, recorded_states, error, outcome
):
    during_load: list[str] = []
    slow_load.error = error
    slow_load.release.set()
    slow_load.on_load = lambda: during_load.append(
        recorded_states[0].stored_index_load.snapshot()["state"]
    )

    startup.start_mcp(workspace_root=str(tmp_path), _return_app=True)

    assert len(recorded_states) == 1
    assert during_load == ["loading"]
    assert recorded_states[0].stored_index_load.snapshot() == outcome


# --- What a tool call sees while the stored indexes load ------------------------------

_QUEUED_FOR_LOAD = "Semantic model build is queued, waiting for the stored-index load"


def _release_after(slow_load, seconds: float) -> None:
    timer = threading.Timer(seconds, slow_load.release.set)
    timer.daemon = True
    timer.start()


def _assert_queued_for_the_load(payload: dict) -> None:
    assert payload["message"] == _QUEUED_FOR_LOAD
    assert payload["outcome"]["status"] == oc.INCOMPLETE
    assert payload["outcome"]["reason"] == "still_computing"
    assert "stored indexes" in payload["note"]
    assert "Only one build runs at a time" not in payload["note"]


def test_a_look_before_a_call_leaves_a_deferred_load_to_the_first_use(
    make_state, slow_load, tmp_path
):
    """Also when an index was built since the start: the load reads that one."""
    folder = tmp_path / "protocol-testing" / "quic"
    folder.mkdir(parents=True)
    (folder / "quic.ivy").write_text("#lang ivy1.7\n")
    builder = IndexBuilder(str(tmp_path), WorkspaceConfig(str(tmp_path)))
    builder.build_all()
    state = make_state()
    state.prewarm()
    builder.build_protocol(str(folder))

    state.follow_workspace_files()

    assert state.stored_index_load.snapshot() == {"state": "deferred"}
    assert slow_load.calls == 0


# --- The look before a call, and the load after this process's own build --------------


class _BareWorkspace:
    """Protocols with stored indexes, served as ``--workspace`` alone does it."""

    def __init__(self, root, *protocols: str) -> None:
        self.root = root
        for name in protocols:
            folder = root / "protocol-testing" / name
            folder.mkdir(parents=True)
            (folder / f"{name}.ivy").write_text(
                "#lang ivy1.7\naction go = {\n    require true;  # [rfc1:1]\n}\n"
            )
        self.build()

    def _config(self):
        root = str(self.root)
        return detect_ivy_workspace(start_dir=root, explicit_workspace=root)

    def build(self, protocol: str | None = None) -> None:
        """Build one index, or all, as another process does: no server is told."""
        builder = IndexBuilder(str(self.root), self._config())
        if protocol is None:
            builder.build_all()
        else:
            builder.build_protocol(str(self.root / "protocol-testing" / protocol))

    def edit(self, protocol: str) -> None:
        """Give a protocol's file one more action, at a later time than its index."""
        folder = self.root / "protocol-testing" / protocol
        (source,) = folder.rglob(f"{protocol}.ivy")
        source.write_text(
            source.read_text() + "action more = {\n    require true;  # [rfc1:2]\n}\n"
        )
        later = source.stat().st_mtime + 60
        os.utime(source, (later, later))

    def manifest(self, protocol: str):
        """Where the manifest of a protocol's stored index lies."""
        return self.root / "protocol-testing" / protocol / ".ivy-index/manifest.json"

    def serve(self):
        """An MCP process of the workspace, with its stored indexes loaded."""
        config = self._config()
        return startup.start_mcp(
            workspace_root=config.workspace_root, ws_config=config, _return_app=True
        )


async def _ask(app, tool: str, **arguments) -> dict:
    return json.loads(extract_text(await app.call_tool(tool, arguments)))


async def _staleness(app) -> dict[str, str]:
    """The staleness of each stored index that the server has in use, by protocol."""
    status = await _ask(app, "ivy_status", mode="capabilities")
    return {name: said["status"] for name, said in status["staleness_detail"].items()}


async def _in_use(app) -> list[str]:
    """The protocols whose stored index the server has in use."""
    return sorted(await _staleness(app))


async def _actions(app, protocol: str) -> list[str]:
    """The actions that the server's model holds of a protocol."""
    summary = await _ask(app, "ivy_visualize", mode="summary")
    return sorted(
        row["actionName"] for row in summary["rows"] if row["protocol"] == protocol
    )


@pytest.mark.parametrize("marker", ["above", "below"])
async def test_a_load_that_takes_another_folder_is_not_made_at_every_call(
    marker, tmp_path, monkeypatch
):
    """A marker above the workspace, or of one protocol, names the load's folder."""
    root = tmp_path.resolve() / "above" / "ws"
    place = root.parent if marker == "above" else root / "protocol-testing/a"
    place.mkdir(parents=True)
    (place / ".ivyworkspace").write_text(json.dumps({"version": 3}))
    if marker == "below":
        (place / "a.ivy").write_text("#lang ivy1.7\n")
        workspace = _BareWorkspace(root, "b")
    else:
        workspace = _BareWorkspace(root, "a", "b")
    made = []
    load, build = WorkspaceContext.load, server.build_mcp_model
    monkeypatch.setattr(
        WorkspaceContext, "load", lambda start: made.append("load") or load(start)
    )
    monkeypatch.setattr(
        server, "build_mcp_model", lambda **k: made.append("model") or build(**k)
    )
    app = workspace.serve()

    for _ in range(4):
        await _ask(app, "ivy_coverage", mode="matrix")

    assert sorted(made) == ["load", "model"]


async def test_the_look_is_at_the_folder_that_the_load_took(tmp_path):
    above = tmp_path.resolve() / "above"
    taken = _BareWorkspace(above, "c")
    (above / ".ivyworkspace").write_text(json.dumps({"version": 3}))
    aside = taken.manifest("c").replace(above / "aside")
    (above / "ws").mkdir()
    app = _BareWorkspace(above / "ws").serve()
    assert await _in_use(app) == []

    aside.replace(taken.manifest("c"))

    assert await _in_use(app) == ["c"]


@pytest.mark.parametrize("how", ["closed", "gone"])
async def test_an_own_build_leaves_the_index_in_use_of_another_protocol(how, tmp_path):
    workspace = _BareWorkspace(tmp_path.resolve() / "ws", "a", "b")
    manifest = workspace.manifest("b")
    app = workspace.serve()
    assert await _in_use(app) == ["a", "b"]
    if how == "closed":
        manifest.chmod(0)
    else:
        manifest.unlink()
    try:
        reply = await _ask(app, "ivy_index", protocol="a", force=True)
        assert reply["outcome"]["status"] == oc.PASS
        assert await _staleness(app) == {"a": "fresh", "b": "fresh"}
        assert await _actions(app, "b") == ["go"]
    finally:
        if how == "closed":
            manifest.chmod(0o644)


async def test_an_index_that_a_link_now_leads_out_is_kept_in_use_no_longer(tmp_path):
    """No later load takes it, so the copy from before would stay for good."""
    workspace = _BareWorkspace(tmp_path.resolve() / "ws", "a", "b")
    app = workspace.serve()
    assert await _in_use(app) == ["a", "b"]
    store = workspace.manifest("b").parent
    store.rename(tmp_path / "outside")
    store.symlink_to(tmp_path / "outside")

    await _ask(app, "ivy_index", protocol="a", force=True)

    assert await _in_use(app) == ["a"]


@pytest.mark.parametrize("load", ["own build", "own cut build", "look"])
async def test_the_next_model_is_not_made_from_a_kept_index_that_is_out_of_date(
    load, tmp_path, monkeypatch
):
    workspace = _BareWorkspace(tmp_path.resolve() / "ws", "a", "b")
    app = workspace.serve()
    assert await _actions(app, "b") == ["go"]
    workspace.edit("b")
    workspace.manifest("b").unlink()

    if load == "own build":
        await _ask(app, "ivy_index", protocol="a", force=True)
    elif load == "own cut build":

        def cut(**_artifacts):
            raise index_writer.IndexNotWritten("No index is stored now.")

        monkeypatch.setattr(index_writer, "write_index_artifacts", cut)
        reply = await _ask(app, "ivy_index", protocol="b", force=True)
        assert reply["outcome"]["status"] != oc.PASS
    else:
        workspace.edit("a")
        workspace.build("a")

    assert await _staleness(app) == {"a": "fresh", "b": "stale_major"}
    assert await _actions(app, "b") == ["go", "more"]


async def test_a_kept_index_with_few_changed_files_gives_the_model(tmp_path):
    """Below a tenth of the files it is out of date a little, and stays the source."""
    workspace = _BareWorkspace(tmp_path.resolve() / "ws", "a", "b")
    for number in range(12):
        part = workspace.root / f"protocol-testing/b/part_{number}.ivy"
        part.write_text("#lang ivy1.7\n")
    workspace.build("b")
    app = workspace.serve()
    assert await _in_use(app) == ["a", "b"]
    workspace.edit("b")
    workspace.manifest("b").unlink()

    await _ask(app, "ivy_index", protocol="a", force=True)

    assert await _staleness(app) == {"a": "fresh", "b": "stale_minor"}
    assert await _actions(app, "b") == ["go"]


@pytest.mark.parametrize("load", ["own build", "look"])
async def test_an_index_whose_folder_is_closed_goes_on_answering(load, tmp_path):
    """A closed folder does not say whether the sources in it changed."""
    workspace = _BareWorkspace(tmp_path.resolve() / "ws", "a", "b")
    app = workspace.serve()
    assert await _in_use(app) == ["a", "b"]
    folder = workspace.root / "protocol-testing/b"
    folder.chmod(0)
    try:
        if load == "own build":
            await _ask(app, "ivy_index", protocol="a", force=True)
        else:
            workspace.edit("a")
            workspace.build("a")
        assert await _actions(app, "b") == ["go"]
        view = await _ask(app, "ivy_visualize", mode="summary", protocol="b")
        assert view["totals"]["actions"] == 1
        assert view["totals"]["requirements"] == 1
        assert any(str(folder) in warning for warning in view["warnings"])
        said = view["warnings"]
        view = await _ask(app, "ivy_visualize", mode="requirements", protocol="b")
        assert [action["actionName"] for action in view["actions"]] == ["go"]
        assert view["warnings"] == said
        assert await _staleness(app) == {"a": "fresh", "b": "fresh"}
    finally:
        folder.chmod(0o755)

    assert await _staleness(app) == {"a": "fresh", "b": "fresh"}
    assert await _actions(app, "b") == ["go"]


@pytest.mark.parametrize("load", ["own build", "look"])
async def test_an_index_out_of_date_answers_while_its_folder_is_closed(load, tmp_path):
    """The sources would give the better model, but nobody can read them."""
    workspace = _BareWorkspace(tmp_path.resolve() / "ws", "a", "b")
    workspace.edit("b")
    app = workspace.serve()
    assert await _staleness(app) == {"a": "fresh", "b": "stale_major"}
    assert await _actions(app, "b") == ["go", "more"]
    folder = workspace.root / "protocol-testing/b"
    folder.chmod(0)
    try:
        if load == "own build":
            await _ask(app, "ivy_index", protocol="a", force=True)
        else:
            workspace.edit("a")
            workspace.build("a")
        view = await _ask(app, "ivy_visualize", mode="summary", protocol="b")
        assert [row["actionName"] for row in view["rows"]] == ["go"]
        assert view["totals"]["requirements"] == 1
        assert any(str(folder) in warning for warning in view["warnings"])
        assert await _staleness(app) == {"a": "fresh", "b": "stale_major"}
    finally:
        folder.chmod(0o755)

    assert await _actions(app, "b") == ["go", "more"]
    assert await _staleness(app) == {"a": "fresh", "b": "stale_major"}


@pytest.fixture
def with_a_source_folder(tmp_path):
    """Protocols a and b, whose sources lie in a folder beside the stored index."""
    workspace = _BareWorkspace(tmp_path.resolve() / "ws", "a", "b")
    sources = workspace.root / "protocol-testing/b/src"
    sources.mkdir()
    (sources.parent / "b.ivy").rename(sources / "b.ivy")
    workspace.build("b")
    yield workspace, sources
    sources.chmod(0o755)


@pytest.mark.parametrize("changed", [False, True])
async def test_an_index_goes_on_answering_while_its_sources_alone_are_closed(
    changed, with_a_source_folder
):
    """The manifest can be read then, and says nothing of the sources."""
    workspace, sources = with_a_source_folder
    app = workspace.serve()
    assert await _in_use(app) == ["a", "b"]
    if changed:
        workspace.edit("b")
    sources.chmod(0)

    await _ask(app, "ivy_index", protocol="a", force=True)

    assert await _staleness(app) == {"a": "fresh", "b": "fresh"}
    assert await _actions(app, "b") == ["go"]
    sources.chmod(0o755)
    after = ("stale_major", ["go", "more"]) if changed else ("fresh", ["go"])
    assert ((await _staleness(app))["b"], await _actions(app, "b")) == after


async def test_an_index_loaded_with_closed_sources_is_compared_when_they_open(
    with_a_source_folder,
):
    workspace, sources = with_a_source_folder
    sources.chmod(0)
    app = workspace.serve()
    assert await _staleness(app) == {"a": "fresh", "b": "stale_major"}

    sources.chmod(0o755)

    assert await _staleness(app) == {"a": "fresh", "b": "fresh"}
    assert await _actions(app, "b") == ["go"]


async def test_a_closed_folder_brings_one_load(with_a_source_folder, monkeypatch):
    workspace, sources = with_a_source_folder
    app = workspace.serve()
    assert await _in_use(app) == ["a", "b"]
    sources.chmod(0)
    await _ask(app, "ivy_index", protocol="a", force=True)
    made = []
    load = WorkspaceContext.load
    monkeypatch.setattr(
        WorkspaceContext, "load", lambda start: made.append(start) or load(start)
    )

    for _ in range(3):
        await _in_use(app)
    assert made == []
    sources.chmod(0o755)
    for _ in range(3):
        await _in_use(app)
    assert len(made) == 1


@pytest.mark.parametrize("stored", ["newer", "refused"])
async def test_another_index_is_followed_while_the_sources_are_closed(
    stored, with_a_source_folder
):
    """Another process may read them, and its manifest can be read here."""
    workspace, sources = with_a_source_folder
    app = workspace.serve()
    assert await _in_use(app) == ["a", "b"]
    sources.chmod(0)
    await _ask(app, "ivy_index", protocol="a", force=True)
    assert await _staleness(app) == {"a": "fresh", "b": "fresh"}

    sources.chmod(0o755)
    if stored == "newer":
        workspace.edit("b")
        workspace.build("b")
    else:
        manifest = workspace.manifest("b")
        of_another_format = json.loads(manifest.read_text()) | {"version": 1}
        manifest.write_text(json.dumps(of_another_format))
    sources.chmod(0)

    assert await _in_use(app) == (["a", "b"] if stored == "newer" else ["a"])
    assert await _actions(app, "b") == (["go", "more"] if stored == "newer" else [])


@pytest.mark.parametrize("gone", ["file", "folder"])
@pytest.mark.parametrize("manifest", ["there", "gone"])
async def test_a_file_that_is_gone_leaves_no_index_fresh_beside_a_closed_folder(
    manifest, gone, with_a_source_folder
):
    """The index gives the model all the same: the other sources cannot be read."""
    workspace, sources = with_a_source_folder
    beside = sources.parent / "part/beside.ivy"
    beside.parent.mkdir()
    beside.write_text("#lang ivy1.7\naction beside\n")
    workspace.build("b")
    app = workspace.serve()
    assert await _staleness(app) == {"a": "fresh", "b": "fresh"}
    beside.unlink()
    if gone == "folder":
        beside.parent.rmdir()
        beside.parent.write_text("a file of that name")
    if manifest == "gone":
        workspace.manifest("b").unlink()
    sources.chmod(0)

    await _ask(app, "ivy_index", protocol="a", force=True)

    assert await _staleness(app) == {"a": "fresh", "b": "stale_major"}
    assert await _actions(app, "b") == ["beside", "go"]


@pytest.mark.parametrize("manifest", ["there", "gone"])
async def test_an_index_of_other_excluded_folders_is_out_of_date_behind_a_closed_one(
    manifest, with_a_source_folder
):
    """What the project excludes is told without a look at the files."""
    workspace, sources = with_a_source_folder
    app = workspace.serve()
    assert await _staleness(app) == {"a": "fresh", "b": "fresh"}
    marker = {"version": 3, "exclude_paths": ["protocol-testing/b/src/old"]}
    (workspace.root / ".ivyworkspace").write_text(json.dumps(marker))
    if manifest == "gone":
        workspace.manifest("b").unlink()
    sources.chmod(0)

    await _ask(app, "ivy_index", protocol="a", force=True)

    assert await _staleness(app) == {"a": "fresh", "b": "stale_major"}
    assert await _actions(app, "b") == ["go"]


@pytest.fixture
def with_an_exclusion(with_a_source_folder):
    """Give the project a protocol c, and a marker that excludes a folder of b."""
    workspace, sources = with_a_source_folder
    protocols = workspace.root / "protocol-testing"
    (protocols / "c").mkdir()
    (protocols / "c/c.ivy").write_text("#lang ivy1.7\n")
    (workspace.root / ".ivyworkspace").write_text(json.dumps({"version": 3}))

    def exclude_by(holder: str):
        marker = protocols / holder / ".ivyworkspace"
        fields = {
            "version": 3,
            "workspace_root_offset": "../..",
            "exclude_paths": ["protocol-testing/b/src/old"],
        }
        marker.write_text(json.dumps(fields))
        workspace.build()
        return workspace, sources, marker

    yield exclude_by
    for name in "bc":
        (protocols / name).chmod(0o755)


@pytest.mark.parametrize("holder, closed", [("b", "b"), ("c", "b"), ("c", "b/src")])
async def test_a_marker_behind_a_closed_folder_says_nothing_of_the_excluded_ones(
    holder, closed, with_an_exclusion
):
    """What it excludes cannot be read then, which is no change of it."""
    workspace, sources, marker = with_an_exclusion(holder)
    app = workspace.serve()
    assert (await _staleness(app))["b"] == "fresh"
    shut = {sources if closed == "b/src" else sources.parent, marker.parent}
    for folder in shut:
        folder.chmod(0)

    await _ask(app, "ivy_index", protocol="a", force=True)

    assert (await _staleness(app))["b"] == "fresh"
    assert await _actions(app, "b") == ["go"]
    for folder in shut:
        folder.chmod(0o755)
    assert (await _staleness(app))["b"] == "fresh"


async def test_a_damaged_marker_excludes_nothing_beside_a_closed_folder(
    with_an_exclusion,
):
    """It can be read, so what it excluded is known to count no more."""
    workspace, sources, marker = with_an_exclusion("c")
    app = workspace.serve()
    assert (await _staleness(app))["b"] == "fresh"
    marker.write_text("{")
    sources.chmod(0)

    await _ask(app, "ivy_index", protocol="a", force=True)

    assert (await _staleness(app))["b"] == "stale_major"
    assert await _actions(app, "b") == ["go"]


async def test_a_folder_without_sources_keeps_no_index_fresh(tmp_path):
    """The file is gone from a folder that can be read; the closed one hid none."""
    workspace = _BareWorkspace(tmp_path.resolve() / "ws", "a", "b")
    app = workspace.serve()
    assert await _in_use(app) == ["a", "b"]
    folder = workspace.root / "protocol-testing/b"
    (folder / "b.ivy").unlink()
    workspace.manifest("b").unlink()
    (folder / "docs").mkdir()
    (folder / "docs").chmod(0)
    try:
        await _ask(app, "ivy_index", protocol="a", force=True)
        assert await _staleness(app) == {"a": "fresh", "b": "stale_major"}
        assert await _actions(app, "b") == []
    finally:
        (folder / "docs").chmod(0o755)


async def test_the_first_look_loads_nothing_for_an_edited_source(tmp_path, monkeypatch):
    """An edit alone is not followed, whether or not a call came before it."""
    workspace = _BareWorkspace(tmp_path.resolve() / "ws", "a", "b")
    app = workspace.serve()
    made = []
    load = WorkspaceContext.load
    monkeypatch.setattr(
        WorkspaceContext, "load", lambda start: made.append(start) or load(start)
    )
    workspace.edit("b")

    assert await _staleness(app) == {"a": "fresh", "b": "fresh"}
    assert made == []


@pytest.mark.parametrize("manifest", ["there", "gone"])
@pytest.mark.parametrize("files", [1, 13])
async def test_an_index_whose_sources_changed_behind_a_closed_folder_is_out_of_date(
    files, manifest, tmp_path
):
    workspace = _BareWorkspace(tmp_path.resolve() / "ws", "a", "b")
    folder = workspace.root / "protocol-testing/b"
    for number in range(1, files):
        (folder / f"part_{number}.ivy").write_text("#lang ivy1.7\n")
    workspace.build("b")
    app = workspace.serve()
    assert await _in_use(app) == ["a", "b"]
    workspace.edit("b")
    folder.chmod(0)
    try:
        await _ask(app, "ivy_index", protocol="a", force=True)
        assert await _staleness(app) == {"a": "fresh", "b": "fresh"}
    finally:
        folder.chmod(0o755)
    if manifest == "gone":
        workspace.manifest("b").unlink()

    out_of_date = (
        ("stale_minor", ["go"]) if files > 1 else ("stale_major", ["go", "more"])
    )
    assert ((await _staleness(app))["b"], await _actions(app, "b")) == out_of_date


async def test_a_kept_index_is_fresh_again_with_its_sources_and_its_manifest(tmp_path):
    workspace = _BareWorkspace(tmp_path.resolve() / "ws", "a", "b")
    app = workspace.serve()
    assert await _in_use(app) == ["a", "b"]
    source = workspace.root / "protocol-testing/b/b.ivy"
    text, before = source.read_text(), source.stat()
    workspace.edit("b")
    manifest = workspace.manifest("b")
    aside = manifest.replace(manifest.with_name("aside"))
    await _ask(app, "ivy_index", protocol="a", force=True)
    assert await _staleness(app) == {"a": "fresh", "b": "stale_major"}

    source.write_text(text)
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    aside.replace(manifest)

    assert await _staleness(app) == {"a": "fresh", "b": "fresh"}
    assert await _actions(app, "b") == ["go"]


async def test_a_build_of_all_leaves_the_index_in_use_that_it_did_not_replace(
    tmp_path, monkeypatch
):
    workspace = _BareWorkspace(tmp_path.resolve() / "ws", "a", "b")
    app = workspace.serve()
    assert await _in_use(app) == ["a", "b"]
    workspace.manifest("b").unlink()
    write = index_writer.write_index_artifacts

    def write_the_first_alone(**artifacts):
        monkeypatch.setattr(index_writer, "write_index_artifacts", cut)
        return write(**artifacts)

    def cut(**_artifacts):
        raise index_writer.IndexNotWritten("No index is stored now.")

    monkeypatch.setattr(index_writer, "write_index_artifacts", write_the_first_alone)
    reply = await _ask(app, "ivy_index", protocol="all", force=True)

    built = {one["protocol"]: one["status"] for one in reply["summaries"]}
    assert built == {"a": "ok", "b": "failed"}
    assert await _staleness(app) == {"a": "fresh", "b": "fresh"}
    assert await _actions(app, "b") == ["go"]


def test_the_wait_bound_is_five_seconds():
    assert server.STORED_INDEX_LOAD_WAIT_SECONDS == 5.0


def test_a_model_reader_during_the_load_is_told_it_is_queued_within_the_bound(
    make_state, slow_load, builds, monkeypatch
):
    set_bound(monkeypatch, BOUND)
    seen, _ = builds
    _, ctx = loading_state(make_state)

    (model, payload), took = timed(get_model_or_error(ctx, "ivy_coverage"))

    assert model is None
    _assert_queued_for_the_load(payload)
    assert payload["outcome"]["tool"] == "ivy_coverage"
    assert BOUND * 0.8 <= took < LATE, took
    assert seen["model"] == [], "the build ran before the stored-index load ended"


def test_a_load_that_ends_inside_the_window_answers_with_the_model(
    make_state, slow_load, builds, monkeypatch
):
    set_bound(monkeypatch, ROOMY_BOUND)
    seen, results = builds
    _, ctx = loading_state(make_state)
    _release_after(slow_load, 0.2)

    (model, payload), took = timed(get_model_or_error(ctx, "ivy_coverage"), 10.0)

    assert payload is None
    assert model is results["model"]
    assert seen["model"] == [slow_load.context]
    assert took < ROOMY_BOUND, took


def test_a_build_that_fails_inside_the_window_answers_none_at_once(
    make_state, slow_load, monkeypatch
):
    set_bound(monkeypatch, ROOMY_BOUND)
    monkeypatch.setattr("ivy_lsp.mcp.server.build_mcp_model", lambda **_: None)
    state, _ = loading_state(make_state)
    _release_after(slow_load, 0.2)

    model, took = timed(state.get_model(), 10.0)

    assert model is None
    assert took < ROOMY_BOUND / 2, took


def test_a_graph_reader_during_the_load_gets_none_within_the_bound(
    make_state, slow_load, builds, monkeypatch
):
    set_bound(monkeypatch, BOUND)
    seen, _ = builds
    state, _ = loading_state(make_state)

    graph, took = timed(state.get_req_graph())

    assert graph is None
    assert BOUND * 0.8 <= took < LATE, took
    assert seen["graph"] == []


def test_a_load_that_ends_inside_the_window_answers_with_the_graph(
    make_state, slow_load, builds, monkeypatch
):
    set_bound(monkeypatch, ROOMY_BOUND)
    seen, results = builds
    state, _ = loading_state(make_state)
    _release_after(slow_load, 0.2)

    graph, took = timed(state.get_req_graph(), 10.0)

    assert graph is results["graph"]
    assert seen["graph"] == [slow_load.context]
    assert took < ROOMY_BOUND, took


def test_the_model_status_during_the_load_reads_queued_for_the_load(
    make_state, slow_load, builds
):
    state, _ = loading_state(make_state)

    before_any_build = state.get_model_status()
    asyncio.run(state.get_model_or_none(timeout=0))  # a build now waits on the load
    with_a_build = state.get_model_status()

    for status in (before_any_build, with_a_build):
        assert status["state"] == "queued", status
        assert status["waiting_for"] == server.WAITING_FOR_STORED_INDEX_LOAD
        assert set(status) == {"state", "waiting_for", "waited_s"}
        assert isinstance(status["waited_s"], float)
        assert queued_waiting_for(status) == "the stored-index load"

    slow_load.release.set()
    join_the_load()
    asyncio.run(state._model_builder.wait_for_active())
    assert state.get_model_status() == {"state": "ready"}


def test_a_ready_model_reads_ready_during_the_load(make_state, slow_load):
    state = make_state()
    model = object()
    state.semantic_model = model
    start_the_load(state)

    assert state.get_model_status() == {"state": "ready"}
    assert asyncio.run(state.get_model()) is model


async def _health_workspace_context(ctx: ToolContext) -> str:
    result = await create_mcp_app(ctx).call_tool("ivy_status", {"mode": "health"})
    return json.loads(extract_text(result))["workspace_context"]


def test_health_reads_the_load_in_progress_then_loaded(make_state, slow_load):
    _, ctx = loading_state(make_state)

    during = asyncio.run(_health_workspace_context(ctx))
    slow_load.release.set()
    join_the_load()
    after = asyncio.run(_health_workspace_context(ctx))

    assert re.fullmatch(r"loading \(\d+\.\d s so far\)", during), during
    assert after == "loaded"


def test_health_reads_a_failed_load_and_a_load_never_started(make_state, slow_load):
    slow_load.error = RuntimeError("boom")
    _, ctx = loading_state(make_state)
    slow_load.release.set()
    join_the_load()
    never = make_state().build_tool_context()

    assert (
        asyncio.run(_health_workspace_context(ctx))
        == "unavailable (RuntimeError: boom)"
    )
    assert asyncio.run(_health_workspace_context(never)) == "unavailable (not loaded)"


def test_health_reads_the_records_error_when_the_tool_context_holds_none(
    make_state, slow_load
):
    """A load thread that stops mid-load leaves only the record's error to read."""
    slow_load.error = SystemExit("stopped")
    _, ctx = loading_state(make_state)
    slow_load.release.set()
    join_the_load()

    assert ctx.workspace_context_error is None
    assert asyncio.run(_health_workspace_context(ctx)) == (
        "unavailable (the first-use load thread stopped before the stored-index "
        "load ended)"
    )


def _readback_tool(ctx: ToolContext):
    """Register ``ivy_readback`` on a mock MCP and return the tool function."""
    mcp = MagicMock()
    captured = []
    mcp.tool = lambda: lambda fn: captured.append(fn) or fn
    register_readback_tools(mcp, ctx)
    (tool_fn,) = captured
    return tool_fn


@pytest.mark.parametrize("protocol", [None, "quic"], ids=["inferred", "named"])
def test_a_readback_report_during_the_load_says_the_indexes_are_still_loading(
    make_state, slow_load, monkeypatch, protocol
):
    set_bound(monkeypatch, BOUND)
    _, ctx = loading_state(make_state)

    result, took = timed(_readback_tool(ctx)(mode="report", protocol=protocol))

    assert result["success"] is False
    assert result["outcome"]["status"] == oc.INCOMPLETE
    assert result["outcome"]["reason"] == "still_computing"
    assert "still loading" in result["message"]
    assert "ivy_index" not in result["message"]
    assert BOUND * 0.8 <= took < LATE, took


def test_a_readback_report_waits_for_a_load_that_ends_inside_the_window(
    tmp_path, make_state, slow_load, monkeypatch
):
    set_bound(monkeypatch, ROOMY_BOUND)
    index = SimpleNamespace(index_dir=str(tmp_path / "quic-index"))
    slow_load.context.protocol_indexes = {"quic": index}
    _, ctx = loading_state(make_state)
    _release_after(slow_load, 0.2)

    result, took = timed(_readback_tool(ctx)(mode="report"), 10.0)

    assert "pairs" in result, result
    assert took < ROOMY_BOUND, took


def test_without_a_load_a_build_that_lands_inside_the_bound_answers_the_starter(
    make_state, builds
):
    seen, results = builds
    model = object()
    default = ToolContext(root="/w", staging_dir=None)

    async def _get_model_or_none(timeout: float = 5.0):
        return model

    default.get_model_or_none = _get_model_or_none
    assert default.get_stored_index_load() == {"state": "not_started"}
    assert asyncio.run(get_model_or_error(default, "ivy_coverage")) == (model, None)

    no_prewarm = make_state().build_tool_context()
    built, payload = asyncio.run(get_model_or_error(no_prewarm, "ivy_coverage"))
    assert payload is None
    assert built is results["model"]
    assert seen["model"] == [None]


def test_concurrent_readers_during_the_load_do_not_block_each_other(
    make_state, slow_load, builds, monkeypatch
):
    set_bound(monkeypatch, BOUND)
    _, ctx = loading_state(make_state)

    async def _both():
        return await asyncio.gather(
            get_model_or_error(ctx, "ivy_coverage"),
            get_model_or_error(ctx, "ivy_model_info"),
        )

    answers, took = timed(_both())

    for model, payload in answers:
        assert model is None
        _assert_queued_for_the_load(payload)
    # Run one after the other, the two waits would take at least LATE.
    assert took < LATE, took


def test_a_coverage_diff_during_the_load_reads_queued_not_baseline_missing(
    make_state, slow_load, builds, monkeypatch, caplog
):
    set_bound(monkeypatch, BOUND)
    caplog.set_level(logging.DEBUG, logger=TOOLS_LOGGER)
    _, ctx = loading_state(make_state)

    payload, took = timed(coverage_diff(ctx))

    assert_ran_locally(caplog)
    _assert_queued_for_the_load(payload)
    assert payload["outcome"]["tool"] == "ivy_coverage"
    assert BOUND * 0.8 <= took < LATE, took


def test_a_coverage_diff_behind_another_build_reads_queued_not_baseline_missing(
    tmp_path, caplog
):
    caplog.set_level(logging.DEBUG, logger=TOOLS_LOGGER)
    ctx = ToolContext(root=str(tmp_path), staging_dir=None)
    ctx.get_model_status = lambda: {
        "state": "queued",
        "behind": "index",
        "waited_s": 1.0,
    }
    ctx.get_model_or_none = AsyncMock(return_value=None)

    payload, _ = timed(coverage_diff(ctx))

    assert_ran_locally(caplog)
    assert payload["success"] is False
    assert "No coverage baseline cached" not in payload["message"]
    assert payload["message"] == (
        "Semantic model build is queued, waiting for the index build"
    )
    assert "Only one build runs at a time" in payload["note"]
    assert payload["outcome"]["status"] == oc.INCOMPLETE
    assert payload["outcome"]["reason"] == "still_computing"
    assert payload["outcome"]["tool"] == "ivy_coverage"
    # A build queued behind another is refused at once, never waited on.
    ctx.get_model_or_none.assert_not_awaited()


# --- An index build that finishes during the load is loaded when the load ends --------

_ANALYSIS_LOGGER = "ivy_lsp.mcp.tools.analysis"
_RELOADS = "loading the stored indexes again"  # the pre-warm, once per owed reload
_OWED = "Stored indexes are still loading"  # _on_complete, when it owed the reload
_REBUILT_INDEX_LOADED = "Loaded offline index for: quic"


class _RebuiltContext(LoadedContext):
    """The stored index as an index build rewrote it."""


@pytest.fixture
def index_builds(monkeypatch):
    """Make ``ivy_index``'s builds run their ``on_complete`` and return at once."""
    ran: list[str] = []
    summary = {"protocol": "quic", "status": "empty", "files": 0, "files_available": 0}

    def _build_protocol(self, protocol_dir, *, on_complete=None):
        ran.append("build")
        if on_complete is not None:
            on_complete()
        return dict(summary)

    def _build_all(self, *, on_complete=None):
        return [_build_protocol(self, None, on_complete=on_complete)]

    monkeypatch.setattr(IndexBuilder, "build_protocol", _build_protocol)
    monkeypatch.setattr(IndexBuilder, "build_all", _build_all)
    return ran


def _ivy_index(ctx: ToolContext) -> dict:
    """Call the registered ``ivy_index`` tool for every protocol; return its payload."""

    async def _call() -> dict:
        result = await create_mcp_app(ctx).call_tool("ivy_index", {"protocol": "all"})
        return json.loads(extract_text(result))

    return asyncio.run(_call())


def test_an_index_build_that_finishes_during_the_load_is_loaded_when_it_ends(
    make_state, slow_load, index_builds, caplog
):
    first, rebuilt = LoadedContext(), _RebuiltContext()
    slow_load.contexts = [first, rebuilt]
    state, ctx = loading_state(make_state)
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        with caplog.at_level(logging.INFO, logger=_ANALYSIS_LOGGER):
            data = _ivy_index(ctx)
            assert index_builds == ["build"], data
            slow_load.release.set()
            join_the_load()

    assert slow_load.calls == 2, "the index build's reload was skipped"
    assert state.workspace_context is rebuilt
    assert ctx.workspace_context is rebuilt
    assert state.stored_index_load.snapshot() == {"state": "loaded"}
    owed = _logged(caplog, _OWED)
    assert len(owed) == 1 and owed[0].startswith("[MCP-INDEX] "), owed
    reloads = _logged(caplog, _RELOADS)
    assert len(reloads) == 1 and reloads[0].startswith("[MCP-INDEX] "), reloads
    assert "[INDEX-" not in reloads[0] and "[MCP-PREWARM-" not in reloads[0]
    assert len(_logged(caplog, _REBUILT_INDEX_LOADED)) == 1
    assert not _logged(caplog, "Reloaded WorkspaceContext after index build")
    assert len(_logged(caplog, "Invalidated model caches after index rebuild")) == 1


def test_a_model_build_waiting_on_a_load_owing_a_reload_lands_on_the_rebuilt_index(
    make_state, slow_load, index_builds, builds, caplog
):
    seen, results = builds
    first, rebuilt = LoadedContext(), _RebuiltContext()
    slow_load.contexts = [first, rebuilt]
    state, ctx = loading_state(make_state)
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        _ivy_index(ctx)
        # The build takes the build lock the index build released, then waits on the
        # load.
        assert asyncio.run(state.get_model_or_none(timeout=0)) is None
        wait_for(lambda: _logged(caplog, _WAIT_STARTS), timeout=10.0)
        assert parser_session.build_lock_holder()[0] == "semantic_model"
        slow_load.release.set()
        asyncio.run(state._model_builder.wait_for_active())

    assert slow_load.calls == 2
    assert seen["model"] == [rebuilt]
    assert state.semantic_model is results["model"], "the waiting build was superseded"
    assert not _logged(caplog, "superseded")


def test_an_owed_reload_drops_the_file_caches_and_keeps_the_builders(
    tmp_path, make_state, slow_load, index_builds
):
    slow_load.contexts = [LoadedContext(), _RebuiltContext()]
    proto = tmp_path / "protocol-testing" / "quic"
    proto.mkdir(parents=True)
    (proto / "quic_types.ivy").write_text("#lang ivy1.7\n")
    state, ctx = loading_state(make_state)
    _ivy_index(ctx)
    # A tool call during the load fills the file caches again after the index build.
    before = list(state.find_ivy_files_cached(str(tmp_path)))
    assert "quic_new" not in state.get_basename_cache()
    model, graph = object(), object()
    state.semantic_model = model
    state._graph_builder.value = graph
    (proto / "quic_new.ivy").write_text("#lang ivy1.7\n")

    slow_load.release.set()
    join_the_load()

    after = state.find_ivy_files_cached(str(tmp_path))
    assert len(after) == len(before) + 1, (before, after)
    assert any(path.endswith("quic_new.ivy") for path in after), after
    assert "quic_new" in state.get_basename_cache()
    assert state.semantic_model is model
    assert state._graph_builder.value is graph


@pytest.mark.parametrize("load", ["never_started", "ended"])
def test_outside_the_load_an_index_build_gives_the_builds_the_rebuilt_index_too(
    make_state, slow_load, index_builds, caplog, load
):
    first, rebuilt = LoadedContext(), _RebuiltContext()
    state = make_state()
    ctx = state.build_tool_context()
    slow_load.release.set()
    if load == "ended":
        slow_load.contexts = [first, rebuilt]
        start_the_load(state, ctx)
        join_the_load()
        assert ctx.workspace_context is first
    else:
        slow_load.contexts = [rebuilt]
        ctx.workspace_context = first
    loads_before = slow_load.calls
    assert ctx.owe_stored_index_reload() is False

    with caplog.at_level(logging.INFO, logger=_ANALYSIS_LOGGER):
        _ivy_index(ctx)

    assert slow_load.calls == loads_before + 1
    assert ctx.workspace_context is rebuilt
    assert state.workspace_context is rebuilt, "a model build reads the old index"
    assert len(_logged(caplog, "Reloaded WorkspaceContext after index build")) == 1
    assert len(_logged(caplog, "Invalidated model caches after index rebuild")) == 1
    assert not _logged(caplog, _OWED)


def test_the_owe_call_returns_false_outside_a_load_and_by_default(
    make_state, slow_load
):
    assert ToolContext(root="/w", staging_dir=None).owe_stored_index_reload() is False
    state = make_state()
    ctx = state.build_tool_context()
    assert ctx.owe_stored_index_reload() is False
    slow_load.release.set()
    start_the_load(state, ctx)
    join_the_load()
    assert ctx.owe_stored_index_reload() is False
    assert slow_load.calls == 1


def test_a_reload_owed_during_the_reload_makes_one_more_load(
    make_state, slow_load, index_builds, caplog
):
    first, second, third = LoadedContext(), _RebuiltContext(), _RebuiltContext()
    slow_load.contexts = [first, second, third]
    owed_during_the_reload: list[bool] = []
    state, ctx = loading_state(make_state)
    slow_load.on_load = lambda: (
        owed_during_the_reload.append(ctx.owe_stored_index_reload())
        if slow_load.calls == 2
        else None
    )
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        _ivy_index(ctx)
        slow_load.release.set()
        join_the_load()

    assert owed_during_the_reload == [True]
    assert slow_load.calls == 3
    assert state.workspace_context is third and ctx.workspace_context is third
    assert len(_logged(caplog, _RELOADS)) == 2
    assert len(_logged(caplog, _REBUILT_INDEX_LOADED)) == 1


def test_a_failed_reload_ends_the_record_failed_with_its_error(
    make_state, slow_load, index_builds
):
    slow_load.contexts = [LoadedContext(), RuntimeError("torn index")]
    state, ctx = loading_state(make_state)
    _ivy_index(ctx)
    slow_load.release.set()
    join_the_load()

    assert slow_load.calls == 2
    assert state.stored_index_load.snapshot() == {
        "state": "failed",
        "error": "RuntimeError: torn index",
    }
    assert ctx.workspace_context_error == "RuntimeError: torn index"
    assert state.workspace_context is None and ctx.workspace_context is None


def test_a_failed_first_load_with_a_reload_owed_loads_again(
    make_state, slow_load, index_builds, caplog
):
    """The first load reads while the index build rewrites the files and fails on it."""
    rebuilt = _RebuiltContext()
    slow_load.contexts = [RuntimeError("half-written index"), rebuilt]
    state, ctx = loading_state(make_state)
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        _ivy_index(ctx)
        slow_load.release.set()
        join_the_load()

    assert slow_load.calls == 2, "the owed reload was dropped by the failed load"
    assert state.stored_index_load.snapshot() == {"state": "loaded"}
    assert state.workspace_context is rebuilt and ctx.workspace_context is rebuilt
    assert ctx.workspace_context_error is None
    assert len(_logged(caplog, _RELOADS)) == 1
    assert len(_logged(caplog, _REBUILT_INDEX_LOADED)) == 1


class _RefusingToolContext(ToolContext):
    """A tool context that refuses to hold a loaded workspace context."""

    def __setattr__(self, name, value):
        if name == "workspace_context" and value is not None:
            raise RuntimeError("the tool context refused the context")
        super().__setattr__(name, value)


@pytest.mark.parametrize("owed", [False, True], ids=["first_load", "owed_reload"])
def test_a_raise_as_the_load_ends_fails_the_record_and_the_pre_warm_goes_on(
    tmp_path, make_state, slow_load, caplog, owed
):
    """Handing the context to its holders is in the load: a raise there fails it."""
    state = make_state()
    ctx = _RefusingToolContext(root=str(tmp_path), staging_dir=None)
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        start_the_load(state, ctx)
        if owed:
            assert state.stored_index_load.owe_reload() is True
        slow_load.release.set()
        join_the_load()

    error = "RuntimeError: the tool context refused the context"
    assert slow_load.calls == (2 if owed else 1)
    assert state.stored_index_load.snapshot() == {"state": "failed", "error": error}
    assert ctx.workspace_context_error == error
    assert ctx.workspace_context is None
    assert not _logged(caplog, _REBUILT_INDEX_LOADED)
    tokens = _logged(caplog, "[MCP-PREWARM-")
    assert len(tokens) == 1 and tokens[0].startswith("[MCP-PREWARM-SKIPPED]"), tokens


def test_the_record_owes_a_reload_only_while_it_reads_loading():
    record = server.StoredIndexLoad()
    published: list[str] = []
    assert record.owe_reload() is False

    record.mark_loading()
    assert record.owe_reload() is True
    assert record.owe_reload() is True
    assert not record.mark_loaded_unless_reload_owed(lambda: published.append("1st"))
    assert published == [] and record.is_loading() and not record.ended.is_set()
    assert record.mark_loaded_unless_reload_owed(lambda: published.append("2nd"))
    assert published == ["2nd"]
    assert record.snapshot() == {"state": "loaded"} and record.ended.is_set()
    assert record.owe_reload() is False

    record.mark_loading()
    assert record.owe_reload() is True
    record.mark_failed("boom")
    assert record.owe_reload() is False
    record.mark_loading()
    assert record.mark_loaded_unless_reload_owed(lambda: None), "a stale owe survived"

    record.mark_loading()
    assert record.owe_reload() is True
    assert not record.mark_failed_unless_reload_owed("half-written")
    assert record.is_loading() and not record.ended.is_set()
    assert record.mark_failed_unless_reload_owed("boom")
    assert record.snapshot() == {"state": "failed", "error": "boom"}
    assert record.owe_reload() is False


def test_a_reload_owed_while_the_load_ends_is_refused_not_lost():
    """An owe racing the end step either is seen by it or reads the load ended."""
    record = server.StoredIndexLoad()
    record.mark_loading()
    answers: list[bool] = []
    about_to_owe = threading.Event()

    def _race() -> None:
        about_to_owe.set()
        answers.append(record.owe_reload())

    racer = threading.Thread(target=_race)

    def _publish() -> None:
        racer.start()
        assert about_to_owe.wait(5), "the racer never started"
        # The racer is at its owe_reload call: an end step that does not exclude it
        # lets it owe a reload well inside this window.
        racer.join(0.2)

    assert record.mark_loaded_unless_reload_owed(_publish)
    racer.join(5)
    assert not racer.is_alive(), "the racer never finished"
    assert answers == [False], "a reload was owed after the end step looked"
    assert record.snapshot() == {"state": "loaded"}


def test_the_wait_returns_the_state_the_load_ended_in():
    record = server.StoredIndexLoad()
    assert record.wait_until_not_loading() == "not_started"
    record.mark_loading()
    timer = threading.Timer(0.05, record.mark_failed, args=("boom",))
    timer.start()
    assert record.wait_until_not_loading() == "failed"
    timer.join()


class _LoadingAgainOnceWaited(server.StoredIndexLoad):
    """A record that reads loading again as soon as a wait on it returns."""

    waited = False

    def wait_until_not_loading(self):
        ended = super().wait_until_not_loading()
        self.waited = True
        return ended

    def snapshot(self) -> dict:
        if self.waited:
            return {"state": self.LOADING, "seconds": 0.0}
        return super().snapshot()


def test_the_wait_end_line_names_the_state_the_load_ended_in(
    make_state, slow_load, builds, caplog
):
    state = make_state()
    state.stored_index_load = _LoadingAgainOnceWaited()
    with caplog.at_level(logging.INFO, logger=_SERVER_LOGGER):
        start_the_load(state)
        assert asyncio.run(state.get_model_or_none(timeout=0)) is None
        wait_for(lambda: _logged(caplog, _WAIT_STARTS), timeout=10.0)
        slow_load.release.set()
        asyncio.run(state._model_builder.wait_for_active())

    ended = _logged(caplog, _WAIT_ENDS)
    assert len(ended) == 1 and ended[0].endswith("which loaded"), ended
