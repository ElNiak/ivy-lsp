"""What an ``ivy_index`` build leaves behind, and how it is watched and ended."""

from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import glob
import gzip
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from mcp.types import CallToolResult

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.parsing.parser_session import acquire_build_lock, release_build_lock
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import detect_ivy_workspace
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.engine_code import EngineCode
from ivy_lsp.infra.utils import serialization
from ivy_lsp.lsp import index_builder, index_writer
from ivy_lsp.lsp.diagnostics import compute, publisher
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import server
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.startup import start_mcp
from ivy_lsp.mcp.tools import analysis as analysis_tools
from tests.helpers.http_host import served
from tests.helpers.include_editor import IncludeEditor
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.process_pools import pool_with_a_slow_worker
from tests.helpers.reply import app_payload
from tests.helpers.started_threads import join_builder_threads, track_started_threads

pytestmark = pytest.mark.unit

FINE = "#lang ivy1.7\n"


# --- the refresh of the workspace's files after a build ---


@pytest.mark.parametrize(
    "returns", [True, False], ids=["went-and-returned", "came-and-went"]
)
def test_a_builds_refresh_mends_a_list_made_while_an_include_moved(
    returns, tmp_path, monkeypatch
):
    """No look came between, so the refresh finds the same files as the one before."""
    monkeypatch.setenv("IVY_LSP_DEBOUNCE_DELAY", "0")
    folder = tmp_path.resolve() / "files"
    folder.mkdir()
    low = folder / "low.ivy"
    if returns:
        low.write_text(FINE)
    (folder / "m.ivy").write_text(FINE + "include low\n")
    make = compute.compute_diagnostics

    def make_as_low_moves(parser, source, path, *rest, **kwargs):
        if os.path.basename(path) != "m.ivy" or low.exists() != returns:
            return make(parser, source, path, *rest, **kwargs)
        low.unlink() if returns else low.write_text(FINE)
        try:
            return make(parser, source, path, *rest, **kwargs)
        finally:
            low.write_text(FINE) if returns else low.unlink()

    async def live(editor):
        await editor.reindex()
        with monkeypatch.context() as patch:
            for reader in (compute, publisher):
                patch.setattr(reader, "compute_diagnostics", make_as_low_moves)
            await editor.open("m.ivy")
        assert (editor.lists("m.ivy")[-1] == []) != returns
        editor.server.event_loop = asyncio.get_running_loop()
        ctx = ToolContext.from_lsp_server(editor.server)
        analysis_tools.refresh_workspace_files_after_build(ctx)
        await editor.settle()
        assert (editor.lists("m.ivy")[-1] == []) == returns
        assert editor.lists("m.ivy")[-1] == editor.errors_now("m.ivy")

    with IncludeEditor(folder) as editor:
        asyncio.run(live(editor))


# --- a build that others watch, join and stop ---


class _Gate:
    """Holds the build at chosen files, and lists each file that was read."""

    def __init__(self) -> None:
        self.read: list[str] = []
        self.reached = {}
        self.free = {}

    def hold(self, name: str) -> None:
        self.reached[name], self.free[name] = threading.Event(), threading.Event()

    def pass_by(self, name: str) -> None:
        self.read.append(name)
        if name in self.free:
            self.reached[name].set()
            assert self.free[name].wait(60), f"{name} was never let go"

    async def at(self, name: str) -> None:
        assert await asyncio.to_thread(self.reached[name].wait, 30), f"no {name}"

    def let_go(self) -> None:
        for event in self.free.values():
            event.set()


@pytest.fixture
def gate(monkeypatch):
    """The gate that every read file of every build passes."""
    held = _Gate()
    extract = TieredExtractor.extract

    def extract_at_the_gate(self, source, filepath, **kwargs):
        held.pass_by(Path(filepath).stem)
        return extract(self, source, filepath, **kwargs)

    monkeypatch.setattr(TieredExtractor, "extract", extract_at_the_gate)
    tracked = track_started_threads(monkeypatch)
    next(tracked)
    yield held
    held.let_go()
    join_builder_threads()
    next(tracked, None)


def _protocol(root: Path, name: str, files: int = 2) -> Path:
    folder = root / "protocol-testing" / name
    folder.mkdir(parents=True)
    for number in range(1, files + 1):
        (folder / f"{name}_{number}.ivy").write_text(f"{FINE}type {name}_t{number}\n")
    return folder


@pytest.fixture
def root(tmp_path):
    """A workspace of the protocols ``a`` and ``b``, two files each, and no index."""
    root = tmp_path.resolve() / "ws"
    _protocol(root, "a")
    _protocol(root, "b")
    return root


@pytest.fixture
def app(root):
    return create_mcp_app(ToolContext(root=str(root), staging_dir=None))


@pytest.fixture
def short_budget(monkeypatch):
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_INDEX", "1")
    reset_config()


@pytest.fixture
def close():
    """Close folders and files to every reader, and open them again at the end."""
    closed: list[Path] = []

    def close_one(path: Path, mode: int = 0) -> None:
        path.chmod(mode)
        closed.append(path)

    yield close_one
    for path in closed:
        path.chmod(0o755)


async def _index(app, **arguments) -> dict:
    result = await app.call_tool("ivy_index", arguments)
    text = extract_text(result)
    # A call that raised, was refused or was cancelled answers with its header alone.
    return json.loads(text) if text.startswith("{") else app_payload(result)


async def _jobs(app) -> dict[str, tuple[str, str]]:
    """The phase and the detail of each job that the progress table lists."""
    answer = await app.call_tool("ivy_status", {"mode": "progress"})
    return {
        row["id"]: (row["phase"], row["detail"])
        for row in json.loads(extract_text(answer))["records"]
        if row["kind"] == "job"
    }


def _has_index(root: Path, protocol: str) -> bool:
    return (root / "protocol-testing" / protocol / ".ivy-index/manifest.json").exists()


def _verdict(reply: dict) -> tuple[str, str | None]:
    return reply["outcome"]["status"], reply["outcome"]["reason"]


def _statuses(reply: dict) -> dict[str, str]:
    return {one["protocol"]: one["status"] for one in reply["summaries"]}


@pytest.mark.usefixtures("short_budget")
async def test_a_build_longer_than_its_call_goes_on_as_a_job(app, root, gate):
    gate.hold("b_2")
    reply = await _index(app)

    assert _verdict(reply) == ("INCOMPLETE", "still_computing")
    assert reply["job"] == "index:all"
    assert _statuses(reply) == {"a": "ok"}
    assert reply["outcome"]["detail"] == (
        "the build goes on as job index:all: 1 of 2 protocols done; b: 1 of 2 files "
        "read"
    )
    assert reply["message"].startswith(
        'Do not build again: ivy_status(mode="progress") shows how far the build is, '
        'and ivy_index(protocol="all", action="stop") ends it. '
    )
    assert reply["message"].endswith(" -m ivy_lsp index --all")
    assert await _jobs(app) == {
        "index:all": ("running", "1 of 2 protocols done; b: 1 of 2 files read"),
        "index:a": ("done", "ok"),
        "index:b": ("running", "1 of 2 files read"),
    }
    assert (_has_index(root, "a"), _has_index(root, "b")) == (True, False)

    gate.let_go()
    join_builder_threads()
    assert _has_index(root, "b")
    assert await _jobs(app) == {
        "index:all": ("done", "2 of 2 protocols done"),
        "index:a": ("done", "ok"),
        "index:b": ("done", "ok"),
    }


@pytest.mark.usefixtures("short_budget")
@pytest.mark.parametrize("first", ["b", "all"])
async def test_a_second_call_for_a_running_protocol_joins_its_build(
    first, app, root, gate, monkeypatch
):
    gate.hold("b_1")
    told = await _index(app, protocol=first)
    assert told["job"] == f"index:{first}"
    again = await _index(app, protocol="b")
    assert (again["job"], _verdict(again)) == (told["job"], _verdict(told))
    assert again["message"].count('protocol="b", action="stop"') == 1

    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_INDEX", "60")
    reset_config()
    third = asyncio.create_task(_index(app, protocol="b", force=True))
    await asyncio.sleep(0.2)
    gate.let_go()
    reply = await third

    assert (_verdict(reply), _statuses(reply)) == (("PASS", None), {"b": "ok"})
    assert reply["warnings"] == [
        f"This call joined the running build index:{first}, which was started with "
        "fast=False, force=False."
    ]
    join_builder_threads()
    assert sorted(gate.read) == ["a_1", "a_2"] * (first == "all") + ["b_1", "b_2"]


async def test_a_call_for_a_protocol_that_a_running_build_finished_builds_it_anew(
    app, gate
):
    gate.hold("b_1")
    whole = asyncio.create_task(_index(app))
    await gate.at("b_1")
    own = asyncio.create_task(_index(app, protocol="a", force=True))
    await asyncio.sleep(0.2)
    assert (await _jobs(app))["index:a"] == (
        "queued",
        "waiting for the build lock, behind index",
    )
    gate.let_go()

    assert _statuses(await whole) == {"a": "ok", "b": "ok"}
    assert _statuses(await own) == {"a": "ok"}
    assert gate.read == ["a_1", "a_2", "b_1", "b_2", "a_1", "a_2"]


async def test_a_joined_call_answers_once_this_server_uses_the_new_index(root, gate):
    """The build of all goes on, but the index of ``a`` is in use already."""
    ctx = ToolContext(root=str(root), staging_dir=None)
    ctx.workspace_context = WorkspaceContext.load(str(root))
    dropped = []
    ctx.invalidate_caches = lambda: dropped.append(list(gate.read))
    app = create_mcp_app(ctx)
    gate.hold("a_1")
    gate.hold("b_1")
    whole = asyncio.create_task(_index(app))
    await gate.at("a_1")
    joined = asyncio.create_task(_index(app, protocol="a"))
    await asyncio.sleep(0.2)
    gate.free["a_1"].set()

    reply = await asyncio.wait_for(joined, 20)
    assert (_verdict(reply), _statuses(reply)) == (("PASS", None), {"a": "ok"})
    assert list(ctx.workspace_context.protocol_indexes) == ["a"]
    assert dropped == [[], ["a_1", "a_2"]]
    gate.let_go()
    await whole
    assert list(ctx.workspace_context.protocol_indexes) == ["a", "b"]
    assert dropped[2:] == [["a_1", "a_2", "b_1", "b_2"]]


class _Sources:
    """A workspace whose protocol ``a`` has one action and two requirements."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.folder = root / "protocol-testing/a"
        self.source = self.folder / "a_1.ivy"
        self.config = detect_ivy_workspace(str(root))
        (self.folder / "a_requirements.yaml").write_text(
            "rfc: RFC1\nrequirements:\n"
            "  rfc1:1: {text: One, section: '1', level: MUST, testable: true}\n"
            "  rfc1:2: {text: Two, section: '2', level: MUST, testable: true}\n"
        )
        self.write("go", "rfc1:1")

    def write(self, action: str, tag: str) -> None:
        """Give the source this action, which covers the requirement *tag*."""
        moved = self.source.stat().st_mtime + 100
        self.source.write_text(
            f"{FINE}relation r\naction {action}\nbefore {action} {{\n"
            f"    require ~r; # [{tag}]\n}}\n"
        )
        os.utime(self.source, (moved, moved))

    def manifest(self, protocol: str) -> Path:
        """Where the manifest of a protocol's stored index lies."""
        return self.root / "protocol-testing" / protocol / ".ivy-index/manifest.json"

    def build_elsewhere(self) -> None:
        """Build the indexes as another process does: no server is told."""
        index_builder.IndexBuilder(str(self.root), self.config).build_all()

    def server(self):
        """An MCP process of the workspace, with its stored indexes loaded."""
        return start_mcp(
            workspace_root=str(self.root), ws_config=self.config, _return_app=True
        )


async def _read(app) -> tuple[list[str], list[str]]:
    """The actions of the graph and the covered requirements of the model."""
    summary = await app.call_tool("ivy_visualize", {"mode": "summary"})
    matrix = await app.call_tool("ivy_coverage", {"mode": "matrix"})
    rows = json.loads(extract_text(summary))["rows"]
    listed = json.loads(extract_text(matrix))["matrix"]
    return (
        [row["actionName"] for row in rows],
        [one["id"] for one in listed if one["covered"]],
    )


async def _loaded(app) -> list[str]:
    """The protocols whose stored index the server has loaded."""
    answer = await app.call_tool("ivy_status", {"mode": "capabilities"})
    return sorted(json.loads(extract_text(answer))["staleness_detail"])


@pytest.mark.usefixtures("gate")
@pytest.mark.parametrize("protocol", ["a", "all", None])
async def test_the_model_and_the_graph_are_made_from_the_new_index(protocol, root):
    """Also when another process built it, as a Language Server or a shell does."""
    sources = _Sources(root)
    sources.build_elsewhere()
    app = sources.server()
    assert await _read(app) == (["go"], ["rfc1:1"])
    sources.write("stay", "rfc1:2")
    if protocol is None:
        sources.build_elsewhere()
    else:
        assert _verdict(await _index(app, protocol=protocol)) == ("PASS", None)
    assert await _read(app) == (["stay"], ["rfc1:2"])


@pytest.mark.usefixtures("gate")
@pytest.mark.parametrize("builds_an_index", [True, False])
async def test_what_this_process_wrote_itself_drops_nothing(
    builds_an_index, root, monkeypatch
):
    """Its own index is in use already, and its model build's manifest is refused."""
    made = []

    def count(holder, name):
        make = getattr(holder, name)

        def make_and_count(*given, **named):
            made.append(name)
            return make(*given, **named)

        monkeypatch.setattr(holder, name, make_and_count)

    count(server, "build_mcp_model")
    count(server, "build_requirement_graph")
    count(WorkspaceContext, "load")
    app = _Sources(root).server()
    if builds_an_index:
        await _index(app)
    made.clear()
    assert await _read(app) == (["go"], ["rfc1:1"])
    assert _has_index(root, "a")
    assert await _read(app) == (["go"], ["rfc1:1"])
    assert sorted(made) == ["build_mcp_model", "build_requirement_graph"]


def _hide(manifest: Path, how: str, close) -> Callable[[], object]:
    """Close a manifest or put it aside; the call that is returned puts it back."""
    if how == "closed":
        close(manifest)
        return lambda: manifest.chmod(0o644)
    aside = manifest.replace(manifest.with_name("aside"))
    return lambda: aside.replace(manifest)


_HOW_HIDDEN = pytest.mark.parametrize("how", ["closed", "gone"])


@_HOW_HIDDEN
async def test_an_index_that_was_not_there_at_the_start_is_loaded_when_it_is(
    how, root, close
):
    """As when the server started while another process put the index in place."""
    sources = _Sources(root)
    sources.build_elsewhere()
    put_back = _hide(sources.manifest("b"), how, close)
    app = sources.server()
    assert await _loaded(app) == ["a"]
    put_back()
    assert await _loaded(app) == ["a", "b"]


@pytest.mark.usefixtures("gate")
@_HOW_HIDDEN
@pytest.mark.parametrize("another_moved", [True, False])
async def test_an_index_that_cannot_be_loaded_now_leaves_the_copy_in_use(
    another_moved, how, root, close
):
    """When the index of another protocol moved, all others are loaded again.

    The copy that stays is then compared with its source, which has changed: the model
    is made from that.
    """
    sources = _Sources(root)
    sources.build_elsewhere()
    app = sources.server()
    assert await _read(app) == (["go"], ["rfc1:1"])
    sources.write("stay", "rfc1:2")
    if another_moved:
        changed = root / "protocol-testing/b/b_1.ivy"
        changed.write_text(f"{FINE}type changed\n")
        os.utime(changed, (1_000_000_000,) * 2)
    sources.build_elsewhere()
    put_back = _hide(sources.manifest("a"), how, close)

    new, old = (["stay"], ["rfc1:2"]), (["go"], ["rfc1:1"])
    assert await _read(app) == (new if another_moved else old)
    assert await _loaded(app) == ["a", "b"]
    put_back()
    assert await _read(app) == (["stay"], ["rfc1:2"])


@pytest.mark.parametrize("why", ["refused", "no-source", "a-hidden-source"])
async def test_an_index_that_no_load_takes_any_more_is_not_kept(why, root):
    """A load reads no source in a hidden folder, though a build does."""
    sources = _Sources(root)
    sources.build_elsewhere()
    app = sources.server()
    assert await _loaded(app) == ["a", "b"]
    folder = root / "protocol-testing/b"
    if why == "refused":
        stub = {"version": 1, "protocol": "b", "files": {}}
        sources.manifest("b").write_text(json.dumps(stub))
    else:
        for source in folder.glob("*.ivy"):
            source.unlink()
        if why == "a-hidden-source":
            (folder / ".old").mkdir()
            (folder / ".old/b_1.ivy").write_text(FINE)
        sources.write("stay", "rfc1:2")
        index_builder.IndexBuilder(str(root), sources.config).build_protocol(
            str(sources.folder)
        )
    assert await _loaded(app) == ["a"]


async def test_an_index_that_no_load_takes_is_not_loaded_again_and_again(
    root, monkeypatch
):
    """Its only source lies in a folder that every build leaves out."""
    sources = _Sources(root)
    sources.build_elsewhere()
    moved = root / "protocol-testing/b/build"
    moved.mkdir()
    for source in moved.parent.glob("*.ivy"):
        source.rename(moved / source.name)
    app = sources.server()
    loads = []
    load = WorkspaceContext.load
    monkeypatch.setattr(
        WorkspaceContext, "load", lambda start: loads.append(start) or load(start)
    )
    assert [await _loaded(app), await _loaded(app)] == [["a"], ["a"]]
    assert loads == []


async def test_an_older_copy_that_an_own_build_loaded_does_not_stay_in_use(
    root, gate, monkeypatch
):
    """Its load read the old ``a``; a call took the new one in before it ended."""
    sources = _Sources(root)
    index = sources.manifest("a").parent
    sources.write("stay", "rfc1:2")
    sources.build_elsewhere()
    new = index.rename(root / "new")
    sources.write("go", "rfc1:1")
    sources.build_elsewhere()
    app = sources.server()
    assert await _read(app) == (["go"], ["rfc1:1"])
    load = WorkspaceContext.load

    def load_and_wait_once(start):
        loaded = load(start)
        if "the load" not in gate.read:
            gate.pass_by("the load")
        return loaded

    monkeypatch.setattr(WorkspaceContext, "load", load_and_wait_once)
    gate.hold("the load")
    own = asyncio.create_task(_index(app, protocol="b", force=True))
    await gate.at("the load")
    sources.write("stay", "rfc1:2")
    index.rename(root / "old")
    new.rename(index)
    assert await _loaded(app) == ["a", "b"]
    gate.let_go()
    assert _verdict(await own) == ("PASS", None)
    assert await _read(app) == (["stay"], ["rfc1:2"])


@pytest.mark.parametrize("elsewhere", [True, False])
async def test_a_reload_that_fails_is_a_warning_and_is_tried_again(
    elsewhere, root, monkeypatch, caplog
):
    sources = _Sources(root)
    app = sources.server()
    assert await _loaded(app) == []

    def refuse(_root):
        raise TypeError("a faulty marker")

    with monkeypatch.context() as patch:
        patch.setattr(WorkspaceContext, "load", refuse)
        if elsewhere:
            sources.build_elsewhere()
            assert await _loaded(app) == []
        else:
            await _index(app)
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelname == "WARNING" and "could not be loaded" in record.message
    ]
    assert len(warnings) == 1 + (not elsewhere)
    assert all("the copy from before stays in use" in text for text in warnings)
    assert await _loaded(app) == ["a", "b"]


async def test_the_call_after_a_joined_one_uses_an_index_another_process_wrote(
    root, gate, monkeypatch
):
    """Written as the build came to ``b``, which it then skipped; ``c`` still runs."""
    _protocol(root, "c")
    sources = _Sources(root)
    sources.build_elsewhere()
    folder = root / "protocol-testing/b/.ivy-index"
    aside = folder.replace(root / "aside")
    app = sources.server()
    changed = root / "protocol-testing/c/c_1.ivy"
    changed.write_text(f"{FINE}type changed\n")
    os.utime(changed, (1_000_000_000,) * 2)
    look = index_builder.IndexBuilder.check_status

    def look_after_another_process(self, protocol_dir):
        if os.path.basename(protocol_dir) == "b" and aside.exists():
            aside.replace(folder)
        return look(self, protocol_dir)

    monkeypatch.setattr(
        index_builder.IndexBuilder, "check_status", look_after_another_process
    )
    gate.hold("c_1")
    whole = asyncio.create_task(_index(app))
    await gate.at("c_1")
    assert await _loaded(app) == ["a", "b", "c"]
    gate.let_go()
    assert _statuses(await whole)["b"] == "skipped_fresh"


def test_a_build_of_all_completes_once_when_it_writes_nothing(root):
    """Another process may have written the indexes that it finds fresh."""
    builder = index_builder.IndexBuilder(str(root), detect_ivy_workspace(str(root)))
    completed = []
    builder.build_all(on_complete=lambda: completed.append("written"))
    assert completed == ["written"] * 2
    builder.build_all(on_complete=lambda: completed.append("fresh"))
    assert completed[2:] == ["fresh"]


async def test_other_calls_are_answered_while_a_build_of_all_looks_for_protocols(
    app, gate, monkeypatch
):
    gate.hold("the look")
    has_sources = index_builder.has_ivy_sources

    def look_at_the_gate(folder):
        gate.pass_by("the look")
        return has_sources(folder)

    monkeypatch.setattr(index_builder, "has_ivy_sources", look_at_the_gate)
    building = asyncio.create_task(_index(app))
    await gate.at("the look")
    assert await _jobs(app) == {}
    gate.let_go()
    assert _statuses(await building) == {"a": "ok", "b": "ok"}


async def test_an_index_written_by_another_process_during_the_build_is_loaded(
    root, gate
):
    """Also when this build had written one before, and finds that one fresh."""
    _protocol(root, "c")
    ctx = ToolContext(root=str(root), staging_dir=None)
    ctx.workspace_context = WorkspaceContext.load(str(root))
    app = create_mcp_app(ctx)
    gate.hold("b_1")
    whole = asyncio.create_task(_index(app))
    await gate.at("b_1")
    built = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-m", "ivy_lsp", "index", str(root / "protocol-testing/c")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert built.returncode == 0, built.stderr
    stop = asyncio.create_task(_index(app, protocol="b", action="stop"))
    await asyncio.sleep(0.2)
    gate.let_go()

    await stop
    assert _statuses(await whole) == {"a": "ok", "b": "stopped", "c": "skipped_fresh"}
    assert list(ctx.workspace_context.protocol_indexes) == ["a", "c"]


async def test_a_new_build_of_all_builds_the_protocol_that_was_stopped(app, root, gate):
    gate.hold("b_1")
    first = asyncio.create_task(_index(app))
    await gate.at("b_1")
    stop = asyncio.create_task(_index(app, protocol="b", action="stop"))
    await asyncio.sleep(0.2)
    again = asyncio.create_task(_index(app))
    await asyncio.sleep(0.2)
    gate.let_go()

    assert (await stop)["stopped"][0]["stopped"] == ["b"]
    assert _statuses(await first) == {"a": "ok", "b": "stopped"}
    assert _statuses(await again) == {"a": "skipped_fresh", "b": "ok"}
    assert _has_index(root, "b")


async def test_a_refused_protocol_is_named_so_beside_a_stop_and_to_a_joined_call(
    app, root, gate
):
    """It ended without a new index, and each reply names the full build once."""
    await _index(app, protocol="a")
    (root / "protocol-testing/a/a_1.ivy").write_text(f"{FINE}type changed\n")
    gate.hold("a_1")
    gate.hold("b_1")
    whole = asyncio.create_task(_index(app, fast=True, force=True))
    await gate.at("a_1")
    joined = asyncio.create_task(_index(app, protocol="a", fast=True, force=True))
    await asyncio.sleep(0.2)
    gate.free["a_1"].set()
    refusal = await joined
    assert _verdict(refusal) == ("ERROR", "schema_downgrade")
    in_a_shell = "run it in a shell, where no timeout applies: "
    assert refusal["outcome"]["detail"].count(in_a_shell) == 1
    stop = asyncio.create_task(_index(app, action="stop"))
    await asyncio.sleep(0.2)
    gate.let_go()

    [row] = (await stop)["stopped"]
    assert (row["stopped"], row["finished"]) == (["b"], [])
    reply = await whole
    assert reply["outcome"]["detail"] == (
        "stopped, and no new index written: b; the others: a (refused_tier_downgrade)"
    )
    for summary in (refusal["summaries"][0], reply["summaries"][0]):
        [error] = summary["errors"]
        assert error.count(in_a_shell) == 1
        assert error.endswith(f"-m ivy_lsp index {root}/protocol-testing/a")


async def test_a_cancel_of_the_call_that_started_a_build_ends_it(app, root, gate):
    gate.hold("b_1")
    first = asyncio.create_task(_index(app))
    await gate.at("b_1")
    joined = asyncio.create_task(_index(app, protocol="b"))
    await asyncio.sleep(0.2)
    first.cancel()
    await asyncio.sleep(0.2)
    gate.let_go()

    reply = await joined
    assert (_verdict(reply), _statuses(reply)) == (
        ("INCOMPLETE", "cancelled"),
        {"b": "stopped"},
    )
    assert _verdict(await first) == ("INCOMPLETE", "cancelled")
    assert gate.read == ["a_1", "a_2", "b_1"]
    assert (_has_index(root, "a"), _has_index(root, "b")) == (True, False)
    assert (await _jobs(app))["index:all"] == (
        "cancelled",
        "1 of 2 protocols done; stopped: b",
    )


async def test_a_cancel_of_a_call_that_joined_a_build_leaves_it(app, root, gate):
    gate.hold("b_1")
    first = asyncio.create_task(_index(app, protocol="b"))
    await gate.at("b_1")
    joined = asyncio.create_task(_index(app, protocol="b"))
    await asyncio.sleep(0.2)
    joined.cancel()
    assert _verdict(await joined) == ("INCOMPLETE", "cancelled")
    gate.let_go()

    assert _statuses(await first) == {"b": "ok"}
    assert _has_index(root, "b")


@pytest.mark.usefixtures("short_budget")
async def test_a_stop_ends_a_build_that_outlived_its_call_and_keeps_what_is_finished(
    app, root, gate
):
    gate.hold("b_1")
    await _index(app)
    stop = asyncio.create_task(_index(app, action="stop"))
    await asyncio.sleep(0.2)
    gate.let_go()

    reply = await stop
    assert reply == {
        "stopped": [
            {
                "job": "index:all",
                "where": "this server",
                "stopped": ["b"],
                "finished": ["a"],
                "ended": True,
            }
        ],
        "message": (
            "index:all (this server): stopped b, which keeps the stored index from "
            "before, if there was one; a is finished."
        ),
    }
    assert gate.read == ["a_1", "a_2", "b_1"]
    assert (_has_index(root, "a"), _has_index(root, "b")) == (True, False)
    assert (await _index(app, protocol="a", action="status"))["status"] == "fresh"


async def test_a_stop_of_one_protocol_leaves_the_others_of_the_build(app, root, gate):
    gate.hold("a_1")
    whole = asyncio.create_task(_index(app))
    await gate.at("a_1")
    stop = asyncio.create_task(_index(app, protocol="a", action="stop"))
    await asyncio.sleep(0.2)
    gate.let_go()

    [row] = (await stop)["stopped"]
    assert (row["stopped"], row["finished"], row["ended"]) == (["a"], [], True)
    reply = await whole
    assert _statuses(reply) == {"a": "stopped", "b": "ok"}
    assert _verdict(reply) == ("INCOMPLETE", "cancelled")
    assert reply["outcome"]["detail"] == (
        "stopped, and no new index written: a; the others: b (ok)"
    )
    assert (_has_index(root, "a"), _has_index(root, "b")) == (False, True)
    assert (await _jobs(app))["index:all"][0] == "done"


async def test_a_stop_of_a_finished_protocol_says_that_the_build_goes_on(
    app, root, gate
):
    gate.hold("b_1")
    whole = asyncio.create_task(_index(app))
    await gate.at("b_1")
    reply = await _index(app, protocol="a", action="stop")
    gate.let_go()

    assert reply == {
        "stopped": [
            {
                "job": "index:all",
                "where": "this server",
                "stopped": [],
                "finished": ["a"],
            }
        ],
        "message": (
            "index:all (this server): a is finished; nothing was stopped, and the "
            "build goes on with its other protocols, if any are left."
        ),
    }
    assert _statuses(await whole) == {"a": "ok", "b": "ok"}


async def test_a_stop_by_a_folders_second_name_is_refused_as_a_build_is(
    app, root, gate
):
    (root / "protocol-testing/z").symlink_to("b")
    gate.hold("b_1")
    whole = asyncio.create_task(_index(app))
    await gate.at("b_1")
    stop = await _index(app, protocol="z", action="stop")
    build = await _index(app, protocol="z")
    gate.let_go()

    assert _verdict(stop) == ("ERROR", "invalid_argument")
    assert "'z' is another name for the folder of the protocol 'b'" in stop["message"]
    assert stop["message"] == build["message"]
    assert _statuses(await whole) == {"a": "ok", "b": "ok"}


@pytest.mark.parametrize("protocol", ["all", "b"])
async def test_a_stop_ends_a_build_that_waits_for_the_build_lock(
    protocol, app, root, gate
):
    acquire_build_lock("semantic_model")
    try:
        waiting = asyncio.create_task(_index(app, protocol=protocol))
        await asyncio.sleep(0.2)
        assert (await _jobs(app))[f"index:{protocol}"] == (
            "queued",
            (
                "waiting for the build lock, behind semantic_model"
                if protocol == "b"
                else "0 of 2 protocols done; waiting for the build lock, behind "
                "semantic_model"
            ),
        )
        [row] = (await _index(app, action="stop"))["stopped"]
        reply = await asyncio.wait_for(waiting, 10)
    finally:
        release_build_lock()
    assert row["ended"]
    assert set(_statuses(reply).values()) == {"stopped"}
    assert row["stopped"] == list(_statuses(reply))
    assert gate.read == []


async def test_a_stop_during_the_write_finds_the_protocol_finished(
    app, root, gate, monkeypatch
):
    write = index_writer.write_index_artifacts
    gate.hold("the write")

    def write_at_the_gate(**artifacts):
        gate.pass_by("the write")
        write(**artifacts)

    monkeypatch.setattr(index_writer, "write_index_artifacts", write_at_the_gate)
    building = asyncio.create_task(_index(app, protocol="b"))
    await gate.at("the write")
    reply = await _index(app, protocol="b", action="stop")
    assert reply["message"] == "index:b (this server): b is finished."
    gate.let_go()

    assert _statuses(await building) == {"b": "ok"}
    assert _has_index(root, "b")
    assert (await _jobs(app))["index:b"] == ("done", "ok")


async def test_a_stop_just_before_the_write_writes_nothing(
    app, root, gate, monkeypatch
):
    """The last look and the write are one step: no stop is lost between them."""
    build = index_builder.IndexJob.write
    gate.hold("before the write")

    def look_at_the_gate(job, protocol):
        gate.pass_by("before the write")
        build(job, protocol)

    monkeypatch.setattr(index_builder.IndexJob, "write", look_at_the_gate)
    building = asyncio.create_task(_index(app, protocol="b"))
    await gate.at("before the write")
    stop = asyncio.create_task(_index(app, action="stop"))
    await asyncio.sleep(0.2)
    gate.let_go()

    assert (await stop)["stopped"][0]["stopped"] == ["b"]
    assert _statuses(await building) == {"b": "stopped"}
    assert not _has_index(root, "b")


async def test_a_stop_drops_the_files_that_no_worker_of_the_pool_has_begun(
    app, root, gate, monkeypatch
):
    _protocol(root, "wide", files=6)
    pool = pool_with_a_slow_worker()
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", pool)
    monkeypatch.setattr(index_builder, "default_workers", lambda: 2)
    building = asyncio.create_task(_index(app, protocol="wide"))
    while "index:wide" not in (jobs := await _jobs(app)) or "read" not in str(jobs):
        await asyncio.sleep(0.05)
    assert jobs["index:wide"] == ("running", "0 of 6 files read")
    reply = await _index(app, protocol="wide", action="stop")

    assert reply["stopped"][0]["ended"]
    assert _statuses(await building) == {"wide": "stopped"}
    assert [Path(name).stem for name in pool.read] == ["wide_1"]
    assert not _has_index(root, "wide")


@pytest.mark.usefixtures("short_budget")
async def test_a_new_call_after_a_stop_builds_anew_while_the_stopped_file_is_read(
    app, gate, monkeypatch
):
    gate.hold("b_1")
    await _index(app, protocol="b")
    reply = await _index(app, protocol="b", action="stop")
    assert reply["stopped"][0]["ended"] is False
    assert reply["message"].endswith(
        "; the files that were begun are still read to their end, then the build is "
        "over."
    )
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_INDEX", "60")
    reset_config()
    again = asyncio.create_task(_index(app, protocol="b"))
    await asyncio.sleep(0.2)
    gate.let_go()

    assert _statuses(await again) == {"b": "ok"}
    assert gate.read == ["b_1", "b_1", "b_2"]
    assert (await _jobs(app))["index:b"] == ("done", "ok")


_ENDS_DURING_A_BUILD = """
import asyncio, concurrent.futures, sys, time
from ivy_lsp.lsp import index_builder
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app

class Pool(concurrent.futures.ThreadPoolExecutor):
    def __init__(self, **_options):
        super().__init__(max_workers=1)
    def submit(self, call, *args, **kwargs):
        def read():
            print("read", flush=True)
            time.sleep(0.5)
            return call(*args, **kwargs)
        return super().submit(read)

concurrent.futures.ProcessPoolExecutor = Pool
index_builder.default_workers = lambda: 2
app = create_mcp_app(ToolContext(root=sys.argv[1], staging_dir=None))
reply = asyncio.run(app.call_tool("ivy_index", {"protocol": "wide"}))
assert "still_computing" in str(reply), reply
"""


@pytest.mark.usefixtures("short_budget")
def test_a_server_that_ends_reads_only_the_files_that_were_begun(root):
    _protocol(root, "wide", files=16)
    ended = subprocess.run(
        [sys.executable, "-c", _ENDS_DURING_A_BUILD, str(root)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ended.returncode == 0, ended.stderr
    assert 1 <= ended.stdout.count("read") <= 6
    assert not _has_index(root, "wide")


_ENDS_DURING_THE_WRITE = """
import asyncio, sys, threading, time
from ivy_lsp.infra.utils import serialization
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app

begun = threading.Event()
write = serialization.write_atomic

def write_slowly(*args, **kwargs):
    write(*args, **kwargs)
    begun.set()
    time.sleep(0.3)

serialization.write_atomic = write_slowly
app = create_mcp_app(ToolContext(root=sys.argv[1], staging_dir=None))

async def serve():
    reply = await app.call_tool("ivy_index", {"protocol": "b"})
    assert await asyncio.to_thread(begun.wait, 30)
    return reply

assert "still_computing" in str(asyncio.run(serve()))
"""


async def test_a_server_that_ends_during_a_write_ends_the_write_first(
    app, root, monkeypatch
):
    """A write that is cut leaves no new index, and the build was for nothing."""
    await _index(app, protocol="b")
    (root / "protocol-testing/b/b_1.ivy").write_text(f"{FINE}type changed\n")
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_INDEX", "1")
    ended = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", _ENDS_DURING_THE_WRITE, str(root)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ended.returncode == 0, ended.stderr
    assert (await _index(app, protocol="b", action="status"))["status"] == "fresh"
    stored = root / "protocol-testing/b/.ivy-index/semantic_model.pickle.gz"
    model = gzip.decompress(stored.read_bytes())
    assert (b"changed" in model, b"b_t1" in model) == (True, False)


async def test_a_stop_needs_no_slot_when_the_builds_calls_hold_all(
    app, gate, monkeypatch
):
    """A stop that waited for one would answer after the build, or not at all."""
    monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", "1")
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_INDEX", "4")
    reset_config()
    gate.hold("b_1")
    building = asyncio.create_task(_index(app, protocol="b"))
    await gate.at("b_1")
    stop = asyncio.create_task(_index(app, protocol="b", action="stop"))
    await asyncio.sleep(0.2)
    gate.let_go()

    assert (await stop)["stopped"][0]["stopped"] == ["b"]
    assert _verdict(await building) == ("INCOMPLETE", "cancelled")


async def test_a_stop_says_so_when_no_build_was_running(app, root):
    reply = await _index(app, action="stop")
    assert reply == {
        "stopped": [],
        "message": "No index build was running in this server; nothing was ended.",
    }
    await _index(app, protocol="b")
    reply = await _index(app, protocol="b", action="stop")
    assert reply["message"] == (
        "No index build of b was running in this server; nothing was ended. The last "
        "one, index:b, ended done."
    )
    assert _has_index(root, "b")


async def test_a_build_that_fails_fails_every_call_that_waits_for_it(
    app, gate, monkeypatch
):
    gate.hold("b_1")
    monkeypatch.setattr(
        index_writer,
        "write_index_artifacts",
        lambda **_artifacts: (_ for _ in ()).throw(OSError("no space left")),
    )
    calls = [asyncio.create_task(_index(app, protocol="b")) for _ in range(2)]
    await gate.at("b_1")
    gate.let_go()

    for reply in await asyncio.gather(*calls):
        assert _verdict(reply) == ("ERROR", "internal_error")
        assert "no space left" in reply["message"]
    assert (await _jobs(app))["index:b"] == ("failed", "OSError: no space left")
    assert (await _index(app, action="stop"))["stopped"] == []


def _refuse_the_writes_of(monkeypatch, *protocols: str) -> None:
    """Let each write into the index of these protocols meet a full disk."""
    write = serialization.write_atomic_stream

    def write_or_fail(path, *args, **kwargs):
        if any(f"/protocol-testing/{name}/" in path for name in protocols):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        write(path, *args, **kwargs)

    monkeypatch.setattr(serialization, "write_atomic_stream", write_or_fail)


NOT_WRITTEN = (
    "The index was not written. symbols.json: No space left on device. The stored "
    "index from before is kept, if there was one."
)


async def test_a_build_whose_index_is_not_written_is_an_error(app, root, monkeypatch):
    _refuse_the_writes_of(monkeypatch, "b")
    reply = await _index(app, protocol="b")
    assert _statuses(reply) == {"b": "failed"}
    assert reply["summaries"][0]["errors"] == [NOT_WRITTEN]
    assert _verdict(reply) == ("ERROR", "internal_error")
    assert reply["outcome"]["detail"] == f"b: {NOT_WRITTEN}"
    assert (await _jobs(app))["index:b"] == ("failed", f"b failed: {NOT_WRITTEN}")
    assert not _has_index(root, "b")


async def test_a_full_disk_for_one_protocol_leaves_the_others_their_new_index(
    app, root, monkeypatch
):
    _protocol(root, "c")
    _refuse_the_writes_of(monkeypatch, "b")
    reply = await _index(app)
    assert _statuses(reply) == {"a": "ok", "b": "failed", "c": "ok"}
    assert _verdict(reply) == ("ERROR", "internal_error")
    assert reply["outcome"]["detail"] == f"b: {NOT_WRITTEN}"
    assert reply["outcome"]["evidence"]["evaluated"] == 4
    assert await _jobs(app) == {
        "index:all": (
            "failed",
            f"2 of 3 protocols done; b failed: {NOT_WRITTEN}",
        ),
        "index:a": ("done", "ok"),
        "index:b": ("failed", NOT_WRITTEN),
        "index:c": ("done", "ok"),
    }
    assert [_has_index(root, name) for name in "abc"] == [True, False, True]


def _not_read(folder: Path) -> str:
    return (
        f"The index was not written. {folder} cannot be read or entered. Change its "
        "permissions. The stored index from before is kept, if there was one."
    )


@pytest.mark.parametrize("asked", ["all", "b"])
@pytest.mark.parametrize("stored", [True, False], ids=["stored", "none-stored"])
@pytest.mark.parametrize(
    "part, mode", [("", 0), ("more", 0), ("more", 0o400)], ids=["whole", "part", "list"]
)
async def test_a_build_that_could_not_read_a_folder_names_it_and_writes_nothing(
    part, mode, stored, asked, app, root, close
):
    """A folder that may be listed and not entered hides its files as well."""
    folder = root / "protocol-testing/b"
    if stored:
        await _index(app)
    (folder / "more").mkdir()
    (folder / "more/b_hidden.ivy").write_text(FINE)
    close(folder / part, mode)
    told = _not_read(folder / part)

    reply = await _index(app, protocol=asked)

    others = {} if asked == "b" else {"a": "skipped_fresh" if stored else "ok"}
    assert _statuses(reply) == {**others, "b": "failed"}
    assert reply["summaries"][-1]["errors"] == [told]
    assert _verdict(reply) == ("ERROR", "internal_error")
    assert reply["outcome"]["detail"] == f"b: {told}"
    assert (await _jobs(app))["index:b"][0] == "failed"
    folder.chmod(0o755)
    assert _has_index(root, "b") == stored


@pytest.mark.parametrize(
    "part, step",
    [("", (glob, "glob")), ("more", (IncludeResolver, "create_staging_directory"))],
    ids=["whole", "part"],
)
async def test_a_folder_that_closes_after_the_first_look_is_named_as_well(
    part, step, app, root, close, monkeypatch
):
    """The build lists its files a second time, and those are the ones it reads."""
    folder = root / "protocol-testing/b"
    (folder / "more").mkdir()
    (folder / "more/b_hidden.ivy").write_text(FINE)
    begin = getattr(*step)

    def close_and_begin(*given, **named):
        close(folder / part)
        return begin(*given, **named)

    monkeypatch.setattr(*step, close_and_begin)
    reply = await _index(app, protocol="b")

    assert _verdict(reply) == ("ERROR", "internal_error")
    assert reply["summaries"][0]["errors"] == [_not_read(folder / part)]
    folder.chmod(0o755)
    assert not _has_index(root, "b")


@pytest.mark.parametrize("asked", ["all", "b"])
@pytest.mark.parametrize(
    "broken, told_of",
    [
        (
            {"workspace_groups": 7},
            "is faulty: workspace_groups is not a mapping of names to layers. The "
            "layers of b are read",
        ),
        (
            {"workspace_layers": [{"id": None, "include_paths": ["common"]}]},
            "is faulty: the id of a layer, None, is not a name. The layers of b may be "
            "read",
        ),
        (
            {"version": 2},
            "was passed over: its version is not supported. The layers of b may be "
            "read",
        ),
    ],
    ids=["groups", "layers", "version-2"],
)
async def test_a_faulty_root_marker_fails_the_builds_that_need_its_layers(
    broken, told_of, asked, app, root
):
    """An index built without them would replace a good one and read as fresh."""
    (root / "common").mkdir()
    (root / "common/shared.ivy").write_text(FINE)
    a, b = (root / "protocol-testing" / name for name in "ab")
    b_file = b / "b_uses.ivy"
    b_file.write_text("#lang ivy1.7\ninclude shared\n")
    layers = [
        {"id": "common", "include_paths": ["common"]},
        {"id": "b", "include_paths": ["protocol-testing/b"], "depends_on": ["common"]},
    ]
    marker = root / ".ivyworkspace"
    good_marker = {"version": 3, "workspace_layers": layers}
    marker.write_text(json.dumps(good_marker))
    own = {"version": 3, "workspace_root_offset": "../.."}
    own["workspace_layers"] = [{"id": "a", "include_paths": ["protocol-testing/a"]}]
    (a / ".ivyworkspace").write_text(json.dumps(own))
    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok"}
    includes = b / ".ivy-index/includes.json"
    good = includes.read_bytes()
    assert b"shared.ivy" in good

    marker.write_text(json.dumps({**good_marker, **broken}))
    for edited in (b_file, a / "a_1.ivy"):
        edited.write_text(f"{edited.read_text()}type edited\n")
        os.utime(edited, (1_000_000_000,) * 2)
    for force in (False, True):
        reply = await _index(app, protocol=asked, force=force)

        assert _statuses(reply) == {
            **({} if asked == "b" else {"a": "ok"}),
            "b": "failed",
        }
        assert _verdict(reply) == ("ERROR", "internal_error")
        [told] = reply["summaries"][-1]["errors"]
        assert told.startswith(
            f"The index was not written. The marker {marker} {told_of} from it."
        )
        assert includes.read_bytes() == good


def _layers(*folders: str) -> dict:
    """A marker's fields with a layer for each folder, which depends on those before."""
    names = [os.path.basename(folder) for folder in folders]
    return {
        "version": 3,
        "workspace_layers": [
            {"id": name, "include_paths": [folder], "depends_on": names[:place]}
            for place, (name, folder) in enumerate(zip(names, folders))
        ],
    }


@pytest.mark.parametrize(
    "broken, said, known",
    [
        ("{bad", "it is not a readable JSON object", False),
        (
            {"workspace_layers": [{"id": "common", "include_paths": "common"}]},
            "include_paths of the layer common is not a list of names",
            False,
        ),
        (
            {"workspace_layers": [{"include_paths": ["common"]}]},
            "a layer has no 'id'",
            False,
        ),
        (
            {"workspace_layers": None},
            "workspace_layers is not a list of layers",
            False,
        ),
        (
            {"workspace_layers": {"id": "common"}},
            "workspace_layers is not a list of layers",
            False,
        ),
        (
            {"workspace_root_offset": 5},
            "workspace_root_offset, 5, is not a path",
            True,
        ),
        ({"version": "3"}, "version is not a number", True),
        ({"version": True}, "version is not a number", True),
        ({"version": 2}, "its version is not supported", True),
        ({"version": ...}, "its version is not supported", True),
        (
            {"version": 1, "workspace_layers": ..., "include_paths": ["common"]},
            "its version is not supported",
            False,
        ),
    ],
    ids=[
        "json",
        "paths-as-text",
        "layer-without-id",
        "layers-null",
        "layers-an-object",
        "offset-a-number",
        "version-as-text",
        "version-true",
        "version-2",
        "no-version",
        "before-the-layers",
    ],
)
@pytest.mark.parametrize(
    "others",
    [
        "none",
        "borrowed",
        "root-of-b",
        "root-of-common",
        "root-unjoined",
        "root-of-both",
        "root-mixed",
        "root-above",
    ],
)
async def test_a_protocols_own_faulty_marker_fails_its_build(
    others, broken, said, known, app, root
):
    """Unless the root's marker is known to find all that this one names.

    A layer that another protocol's marker names is not enough: that protocol says
    what it needs, not what this one has. With no other marker the layers were those
    of ``a`` as well, so its build fails too.
    """
    (root / "common").mkdir()
    (root / "common/shared.ivy").write_text(FINE)
    (root / "panther_ivy.py").write_text("")
    a, b = (root / "protocol-testing" / name for name in "ab")
    (b / "b_uses.ivy").write_text("#lang ivy1.7\ninclude shared\n")
    both = ("common", "protocol-testing/b")
    unjoined = _layers(*both)
    del unjoined["workspace_layers"][1]["depends_on"]
    of_the_root = {
        "root-of-b": _layers("protocol-testing/b"),
        "root-of-common": _layers("common"),
        "root-unjoined": unjoined,
        "root-of-both": _layers(*both),
        "root-mixed": {
            "version": 3,
            "workspace_layers": [{"id": "all", "include_paths": both}],
        },
        "root-above": _layers("common", "protocol-testing"),
    }
    if others in of_the_root:
        (root / ".ivyworkspace").write_text(json.dumps(of_the_root[others]))
    if others == "borrowed":
        borrowing = _layers("protocol-testing/a", "protocol-testing/b")
        borrowing["workspace_root_offset"] = "../.."
        (a / ".ivyworkspace").write_text(json.dumps(borrowing))
    marker = b / ".ivyworkspace"
    good_marker = {**_layers(*both), "workspace_root_offset": "../.."}
    marker.write_text(json.dumps(good_marker))
    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok"}
    includes = b / ".ivy-index/includes.json"
    good = includes.read_bytes()
    assert b"shared.ivy" in good

    marker.write_text(_broken(good_marker, broken))
    reply = await _index(app, force=True)

    assert includes.read_bytes() == good
    if known and others in ("root-of-both", "root-mixed", "root-above"):
        assert _statuses(reply) == {"a": "ok", "b": "ok"}
        assert _verdict(reply) == ("PASS", None)
        return
    assert _statuses(reply) == {
        "a": "failed" if others == "none" else "ok",
        "b": "failed",
    }
    assert _verdict(reply) == ("ERROR", "internal_error")
    assert reply["summaries"][-1]["errors"] == [
        f"The index was not written. The marker {marker} is faulty: {said}. The layers "
        f"of b {'are' if known else 'may be'} read from it. The stored index from "
        "before is kept, if there was one."
    ]
    marker.write_text(json.dumps(good_marker))
    assert _statuses(await _index(app)) == {"a": "skipped_fresh", "b": "skipped_fresh"}


def _broken(good_marker: dict, broken) -> str:
    """The text of a marker with other fields, ``...`` for one that it has no more."""
    if isinstance(broken, str):
        return broken
    fields = {**good_marker, **broken}
    return json.dumps({name: value for name, value in fields.items() if value != ...})


def _wants_the_shared_file(root: Path, protocol: str) -> Path:
    """Give a protocol a file that a layer beside ``protocol-testing/`` serves.

    Returns the stored list of what its files include, for a comparison.
    """
    (root / "common").mkdir(exist_ok=True)
    (root / "common/shared.ivy").write_text(FINE)
    folder = root / "protocol-testing" / protocol
    (folder / f"{protocol}_uses.ivy").write_text("#lang ivy1.7\ninclude shared\n")
    return folder / ".ivy-index/includes.json"


async def _fails_and_keeps(app, includes: Path, marker: Path, fault: str) -> dict:
    """Build all protocols, then ``a`` alone, each time without its layers.

    *fault* is the reason, and ends with whatever is said of other markers. Returns the
    statuses of the first build.
    """
    good = includes.read_bytes()
    assert b"shared.ivy" in good
    them = "them" if " was passed over: " in fault else "it"
    statuses = {}
    for asked in ("all", "a"):
        reply = await _index(app, protocol=asked, force=True)

        assert includes.read_bytes() == good
        assert _verdict(reply) == ("ERROR", "internal_error")
        assert reply["summaries"][0]["errors"] == [
            f"The index was not written. The marker {marker} was passed over: {fault}. "
            f"The layers of a may be read from {them}. The stored index from before is "
            "kept, if there was one."
        ]
        statuses = statuses or _statuses(reply)
    return statuses


@pytest.mark.parametrize(
    "broken, fault, of_b",
    [
        (
            {"workspace_groups": 7},
            "workspace_groups is not a mapping of names to layers",
            "ok",
        ),
        ({"version": "3"}, "version is not a number", "failed"),
        ({"version": True}, "version is not a number", "failed"),
        ({"version": 2}, "its version is not supported", "failed"),
        ({"version": 1}, "its version is not supported", "failed"),
        (
            {"workspace_root_offset": ".."},
            "its workspace_root_offset, '..', leads to another root, {root}"
            "/protocol-testing",
            "ok",
        ),
    ],
    ids=["groups", "version-as-text", "version-true", "version-2", "version-1", "root"],
)
@pytest.mark.parametrize("checkout", [True, False])
@pytest.mark.parametrize("third", ["none", "sound"])
async def test_a_protocol_without_a_marker_fails_with_the_faulty_one_it_needs(
    third, checkout, broken, fault, of_b, app, root
):
    """Its layers are those of the protocols' markers, and one of them is missing."""
    if checkout:
        (root / "panther_ivy.py").write_text("")
    _protocol(root, "c")
    includes = _wants_the_shared_file(root, "a")
    offset = {"workspace_root_offset": "../.."}
    if third == "sound":
        (root / "protocol-testing/c/.ivyworkspace").write_text(
            json.dumps({**_layers("protocol-testing/c"), **offset})
        )
    marker = root / "protocol-testing/b/.ivyworkspace"
    good_marker = {
        **_layers("common", "protocol-testing/a", "protocol-testing/b"),
        **offset,
    }
    marker.write_text(json.dumps(good_marker))
    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok", "c": "ok"}

    marker.write_text(json.dumps({**good_marker, **broken}))
    said = fault.replace("{root}", str(root))
    assert await _fails_and_keeps(app, includes, marker, said) == {
        "a": "failed",
        "b": of_b,
        "c": "ok" if third == "sound" else "failed",
    }
    marker.write_text(json.dumps(good_marker))
    assert _statuses(await _index(app))["a"] == "skipped_fresh"


@pytest.mark.parametrize("skip", ["no-offset", "layer-id"])
async def test_a_sound_marker_that_the_merge_skips_fails_who_may_need_it(
    skip, app, root
):
    """A checkout's layers come from every protocol's marker, so one is missing."""
    (root / "panther_ivy.py").write_text("")
    includes = _wants_the_shared_file(root, "a")
    marker = root / "protocol-testing/b/.ivyworkspace"
    good_marker = _layers("common", "protocol-testing/a", "protocol-testing/b")
    good_marker["workspace_root_offset"] = "../.."
    marker.write_text(json.dumps(good_marker))
    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok"}

    if skip == "no-offset":
        del good_marker["workspace_root_offset"]
        marker.write_text(json.dumps(good_marker))
        fault = f"without a workspace_root_offset its root is another, {marker.parent}"
        rest = {"b": "ok"}
    else:
        earlier = _protocol(root, "aa") / ".ivyworkspace"
        taken = {"id": "common", "include_paths": ["protocol-testing/aa"]}
        fields = {"version": 3, "workspace_layers": [taken]}
        earlier.write_text(json.dumps({**fields, "workspace_root_offset": "../.."}))
        fault = f"the ids of its layers stand for others: common in {earlier}"
        rest = {"aa": "ok", "b": "ok"}

    found = await _fails_and_keeps(app, includes, marker, fault)

    assert found == {"a": "failed", **rest}


@pytest.mark.parametrize("place", ["protocol-testing", "config", "deep/down"])
@pytest.mark.parametrize(
    "broken, fault",
    [
        ({"version": "3"}, "version is not a number"),
        ({"version": 2}, "its version is not supported"),
        ("{bad", "it is not a readable JSON object"),
        ({"workspace_root_offset": 5}, "workspace_root_offset, 5, is not a path"),
        (
            {"workspace_root_offset": "../gone"},
            "workspace_root_offset, '../gone', leads " "to no folder",
        ),
    ],
    ids=["version-as-text", "version-2", "json", "offset-a-number", "offset-gone"],
)
async def test_a_faulty_marker_elsewhere_that_may_give_the_root_fails_the_builds(
    broken, fault, place, app, root
):
    """The walk down finds the workspace by it, and looks past it once it is faulty."""
    includes = _wants_the_shared_file(root, "a")
    marker = root / place / ".ivyworkspace"
    marker.parent.mkdir(parents=True, exist_ok=True)
    good_marker = _layers("common", "protocol-testing/a", "protocol-testing/b")
    good_marker["workspace_root_offset"] = "/".join([".."] * len(Path(place).parts))
    marker.write_text(json.dumps(good_marker))
    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok"}

    marker.write_text(_broken(good_marker, broken))
    assert await _fails_and_keeps(app, includes, marker, fault) == {
        "a": "failed",
        "b": "failed",
    }
    marker.write_text(json.dumps(good_marker))
    assert _statuses(await _index(app)) == {"a": "skipped_fresh", "b": "skipped_fresh"}


@pytest.mark.parametrize("version", ["3", 2])
@pytest.mark.parametrize("offset", [None, "..", "../../.."])
async def test_a_faulty_marker_of_another_workspace_fails_no_build(
    offset, version, app, root
):
    """Its offset, or its place without one, says that the layers here are not its."""
    folder = root / "tools/example"
    folder.mkdir(parents=True)
    marker = {**_layers("common"), "version": version, "workspace_root_offset": offset}
    (folder / ".ivyworkspace").write_text(json.dumps(marker))

    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok"}


async def test_a_marker_beside_the_protocols_that_turns_to_another_root_is_told(
    app, root
):
    """A sound marker there is this workspace's, whatever root its offset gives now."""
    includes = _wants_the_shared_file(root, "a")
    marker = root / "protocol-testing/.ivyworkspace"
    good_marker = _layers("common", "protocol-testing/a", "protocol-testing/b")
    marker.write_text(json.dumps({**good_marker, "workspace_root_offset": ".."}))
    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok"}

    marker.write_text(json.dumps({**good_marker, "workspace_root_offset": "../.."}))
    fault = (
        "its workspace_root_offset, '../..', leads to another root, "
        f"{os.path.realpath(root.parent)}"
    )
    assert await _fails_and_keeps(app, includes, marker, fault) == {
        "a": "failed",
        "b": "failed",
    }


@pytest.mark.parametrize(
    "place, offset, in_use, its_offset",
    [
        ("protocol-testing", "..", "tools", ".."),
        ("", None, "tools", ".."),
        ("", None, "..", "{root}"),
    ],
    ids=["beside-the-protocols", "root", "root-below-another"],
)
@pytest.mark.parametrize("finds_all", [False, True])
async def test_another_marker_stands_in_for_a_skipped_one_that_names_no_more(
    finds_all, place, offset, in_use, its_offset, app, root
):
    """The marker then in use has the protocols in a layer, but not all they need."""
    includes = _wants_the_shared_file(root, "a")
    other = root / in_use / ".ivyworkspace"
    other.parent.mkdir(exist_ok=True)
    found = ("common", "protocol-testing") if finds_all else ("protocol-testing",)
    its_offset = its_offset.replace("{root}", root.name)
    other.write_text(
        json.dumps({**_layers(*found), "workspace_root_offset": its_offset})
    )
    marker = root / place / ".ivyworkspace"
    good_marker = _layers("common", "protocol-testing/a", "protocol-testing/b")
    good_marker["workspace_root_offset"] = offset
    marker.write_text(json.dumps(good_marker))
    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok"}
    assert b"shared.ivy" in includes.read_bytes()

    marker.write_text(json.dumps({**good_marker, "version": 2}))
    if finds_all:
        assert _statuses(await _index(app, force=True)) == {"a": "ok", "b": "ok"}
        assert b"shared.ivy" in includes.read_bytes()
        return
    fault = "its version is not supported"
    assert await _fails_and_keeps(app, includes, marker, fault) == {
        "a": "failed",
        "b": "failed",
    }
    marker.write_text(json.dumps(good_marker))
    assert _statuses(await _index(app)) == {"a": "skipped_fresh", "b": "skipped_fresh"}


@pytest.mark.parametrize("kind", ["link-to-nothing", "folder"])
@pytest.mark.parametrize(
    "place, checkout",
    [
        ("", True),
        ("", False),
        ("protocol-testing", False),
        ("protocol-testing/b", True),
        ("protocol-testing/b", False),
    ],
)
async def test_a_marker_without_a_text_is_a_faulty_one(
    place, checkout, kind, app, root
):
    """A link whose target was renamed, or a folder of that name, is no absent file.

    A detection that takes it for one goes on to the sound marker of ``c``.
    """
    if checkout:
        (root / "panther_ivy.py").write_text("")
    (_protocol(root, "c") / ".ivyworkspace").write_text(
        json.dumps({**_layers("protocol-testing/c"), "workspace_root_offset": "../.."})
    )
    includes = _wants_the_shared_file(root, "a")
    marker = root / place / ".ivyworkspace"
    layers = _layers("common", "protocol-testing/a", "protocol-testing/b")
    offset = "/".join([".."] * len(Path(place).parts)) or None
    target = root / "marker.json"
    target.write_text(json.dumps({**layers, "workspace_root_offset": offset}))
    marker.symlink_to(target)
    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok", "c": "ok"}
    good = includes.read_bytes()
    assert b"shared.ivy" in good

    if kind == "folder":
        marker.unlink()
        marker.mkdir()
    else:
        target.rename(root / "renamed.json")
    reply = await _index(app, force=True)

    assert _statuses(reply) == {"a": "failed", "b": "failed", "c": "ok"}
    assert includes.read_bytes() == good
    told = [summary["errors"][0] for summary in reply["summaries"][:2]]
    assert all(f"The marker {marker} " in text for text in told)
    assert all(": it is not a readable JSON object. " in text for text in told)


async def test_every_marker_that_was_passed_over_is_named(app, root):
    """Else a user repairs one and meets the next."""
    (root / "panther_ivy.py").write_text("")
    includes = _wants_the_shared_file(root, "a")
    _protocol(root, "c")
    markers = [root / f"protocol-testing/{name}/.ivyworkspace" for name in "bc"]
    marker = {**_layers("common", "protocol-testing/a"), "version": 3}
    marker["workspace_root_offset"] = "../.."
    for path in markers:
        path.write_text(json.dumps(marker))
    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok", "c": "ok"}

    markers[0].write_text(json.dumps({**marker, "version": 2}))
    markers[1].write_text("{bad")
    fault = (
        f"its version is not supported. The marker {markers[1]} was passed over: it is "
        "not a readable JSON object"
    )
    await _fails_and_keeps(app, includes, markers[0], fault)


@pytest.mark.parametrize("checkout", [True, False])
@pytest.mark.parametrize(
    "skipped",
    [
        {"version": 3, "workspace_root_offset": ".."},
        {"version": 2, "workspace_root_offset": "../.."},
        {"version": 3, "workspace_groups": 7},
        {},
    ],
    ids=["root", "version-2", "groups", "empty"],
)
async def test_a_skipped_marker_that_names_no_layer_fails_no_build(
    skipped, checkout, app, root
):
    if checkout:
        (root / "panther_ivy.py").write_text("")
    (root / "protocol-testing/b/.ivyworkspace").write_text(json.dumps(skipped))

    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok"}


@pytest.mark.parametrize("own", [{}, {"version": 2}], ids=["empty", "version-2"])
@pytest.mark.parametrize(
    "place, checkout",
    [
        ("", True),
        ("", False),
        ("protocol-testing", False),
        ("protocol-testing/b", True),
        ("protocol-testing/b", False),
    ],
)
async def test_an_own_marker_without_a_layer_leaves_the_others_to_be_compared(
    place, checkout, own, app, root
):
    """The protocol's layers are another marker's then, as if it had none."""
    if checkout:
        (root / "panther_ivy.py").write_text("")
    includes = _wants_the_shared_file(root, "a")
    (root / "protocol-testing/a/.ivyworkspace").write_text(json.dumps(own))
    marker = root / place / ".ivyworkspace"
    good_marker = _layers("common", "protocol-testing/a", "protocol-testing/b")
    good_marker["workspace_root_offset"] = "/".join([".."] * len(Path(place).parts))
    marker.write_text(json.dumps(good_marker))
    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok"}

    marker.write_text(json.dumps({**good_marker, "version": 2}))
    fault = "its version is not supported"
    assert (await _fails_and_keeps(app, includes, marker, fault))["a"] == "failed"
    marker.write_text(json.dumps(good_marker))
    assert _statuses(await _index(app))["a"] == "skipped_fresh"


@pytest.mark.parametrize("place", ["", "protocol-testing"])
async def test_an_own_marker_whose_layers_are_found_leaves_the_others_to_be_compared(
    place, app, root
):
    includes = _wants_the_shared_file(root, "a")
    for folder, version, layers in (
        ("tools", 3, ("protocol-testing",)),
        ("protocol-testing/a", 2, ("protocol-testing/a",)),
    ):
        (root / folder).mkdir(exist_ok=True)
        offset = "/".join([".."] * len(Path(folder).parts))
        fields = {"version": version, "workspace_root_offset": offset}
        (root / folder / ".ivyworkspace").write_text(
            json.dumps({**_layers(*layers), **fields})
        )
    marker = root / place / ".ivyworkspace"
    good_marker = _layers("common", "protocol-testing/a", "protocol-testing/b")
    good_marker["workspace_root_offset"] = ".." if place else None
    marker.write_text(json.dumps(good_marker))
    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok"}

    marker.write_text(json.dumps({**good_marker, "version": 2}))
    fault = "its version is not supported"
    assert await _fails_and_keeps(app, includes, marker, fault) == {
        "a": "failed",
        "b": "failed",
    }


def _roots_marker_and_an_own_one(root: Path, in_use: list[dict], own: dict) -> Path:
    """Write the root's marker with layers, and a sound own one for ``b``."""
    fields = {"version": 3, "workspace_layers": in_use}
    (root / ".ivyworkspace").write_text(json.dumps(fields))
    marker = root / "protocol-testing/b/.ivyworkspace"
    marker.write_text(json.dumps({**own, "workspace_root_offset": "../.."}))
    return marker


@pytest.mark.parametrize("direct", [False, True])
async def test_layers_in_a_circle_find_what_they_name_themselves(direct, app, root):
    """Nothing is then staged for a layer, and an include reaches one step."""
    includes = _wants_the_shared_file(root, "b")
    (root / "between").mkdir()
    circle = [
        {"id": "b", "include_paths": ["protocol-testing/b"], "depends_on": ["between"]},
        {"id": "between", "include_paths": ["between"], "depends_on": ["common"]},
        {"id": "common", "include_paths": ["common"], "depends_on": ["between"]},
    ]
    if direct:
        circle[0]["depends_on"].append("common")
    own = _layers("common", "between", "protocol-testing/b")
    own["workspace_layers"][2]["depends_on"] = ["between"]
    marker = _roots_marker_and_an_own_one(root, circle, own)
    assert _statuses(await _index(app))["b"] == "ok"
    good = includes.read_bytes()
    assert b"shared.ivy" in good

    marker.write_text(json.dumps({**own, "version": 2}))
    reply = await _index(app, protocol="b", force=True)

    assert _statuses(reply) == {"b": "ok" if direct else "failed"}
    assert includes.read_bytes() == good


async def test_a_folder_that_is_not_there_is_no_loss(app, root):
    """A skipped marker may name one that an earlier layout had."""
    includes = _wants_the_shared_file(root, "b")
    both = ("common", "protocol-testing/b")
    own = _layers("common", "protocol-testing/b/old", "gone", "protocol-testing/b")
    marker = _roots_marker_and_an_own_one(root, _layers(*both)["workspace_layers"], own)
    assert _statuses(await _index(app)) == {"a": "ok", "b": "ok"}
    good = includes.read_bytes()
    assert b"shared.ivy" in good

    marker.write_text(json.dumps({**own, "version": 2}))

    assert _statuses(await _index(app, force=True)) == {"a": "ok", "b": "ok"}
    assert includes.read_bytes() == good


async def test_outside_a_checkout_a_faulty_marker_after_the_one_in_use_fails_its_own(
    app, root
):
    """The first sound marker, by name, gives the layers; no other build reads this."""
    _protocol(root, "c")
    for name, version in (("a", 3), ("b", "3")):
        marker = {**_layers(f"protocol-testing/{name}"), "version": version}
        (root / f"protocol-testing/{name}/.ivyworkspace").write_text(
            json.dumps({**marker, "workspace_root_offset": "../.."})
        )

    assert _statuses(await _index(app)) == {"a": "ok", "b": "failed", "c": "ok"}


async def test_a_closed_folder_that_no_build_reads_fails_none(app, root, close):
    folder = root / "protocol-testing/b"
    old, build = folder / "old", folder / "build"
    marker = {"version": 3, "exclude_paths": ["protocol-testing/b/old"]}
    (root / ".ivyworkspace").write_text(json.dumps(marker))
    for left_out in (old, build):
        left_out.mkdir()
        close(left_out)
    reply = await _index(app)
    assert (_verdict(reply), _statuses(reply)) == (
        ("PASS", None),
        {"a": "ok", "b": "ok"},
    )


async def test_a_refusal_stands_beside_the_failure_of_another_protocol(
    app, root, close
):
    """The failure gives the reason: another flag does not put it right."""
    await _index(app)
    (root / "protocol-testing/a/a_1.ivy").write_text(f"{FINE}type changed\n")
    os.utime(root / "protocol-testing/a/a_1.ivy", (1_000_000_000,) * 2)
    refusal = (await _index(app, protocol="a", fast=True))["outcome"]
    assert refusal["reason"] == "schema_downgrade"
    folder = root / "protocol-testing/b"
    close(folder)

    reply = await _index(app, fast=True)

    assert _statuses(reply) == {"a": "refused_tier_downgrade", "b": "failed"}
    assert _verdict(reply) == ("ERROR", "internal_error")
    assert reply["outcome"]["detail"] == (
        f"b: {_not_read(folder)} a: {refusal['detail']}"
    )
    assert reply["outcome"]["evidence"] == refusal["evidence"]


async def test_a_stop_after_a_failed_write_names_the_protocol_that_failed(
    app, gate, monkeypatch
):
    _refuse_the_writes_of(monkeypatch, "a")
    gate.hold("b_1")
    building = asyncio.create_task(_index(app))
    await gate.at("b_1")
    stop = asyncio.create_task(_index(app, action="stop"))
    await asyncio.sleep(0.2)
    gate.let_go()
    [row] = (await stop)["stopped"]
    assert (row["stopped"], row["finished"]) == (["b"], [])
    reply = await building
    assert _verdict(reply) == ("INCOMPLETE", "cancelled")
    assert reply["outcome"]["detail"] == (
        "stopped, and no new index written: b; the others: a (failed)"
    )


@pytest.mark.parametrize("action", ["status", "stop"])
@pytest.mark.parametrize("flag", ["fast", "force"])
async def test_what_changes_a_build_is_refused_with_another_action(action, flag, app):
    reply = await _index(app, action=action, **{flag: True})
    assert _verdict(reply) == ("ERROR", "invalid_argument")
    assert reply["message"] == (
        f"Invalid '{flag}': only action='build' reads it, not action='{action}'."
    )


async def test_the_status_that_was_a_parameter_is_refused_and_builds_nothing(app, root):
    reply = await _index(app, status=True)
    assert _verdict(reply) == ("ERROR", "invalid_argument")
    assert "no parameter 'status'" in reply["message"]
    assert "(did you mean action='status'?)" in reply["message"]
    assert "It takes: protocol, action, fast, force." in reply["message"]
    assert not _has_index(root, "a")


# --- a build that runs in the Language Server ---


@pytest.fixture
def held(monkeypatch):
    """Hold a host of this session's selection: every other call goes to it."""
    before = sidecar_client.get_sidecar_route()

    def hold(port: int) -> None:
        sidecar_client.set_sidecar_route((port, sidecar_client.ROUTE_OWN))
        sidecar_client.set_sidecar_host_selection(port, {"group": None, "layers": []})

    yield hold
    sidecar_client.set_sidecar_route(before)
    sidecar_client.set_sidecar_host_selection(None, None)
    sidecar_client.set_sidecar_host_engine(None, {})


async def test_a_stop_ends_the_builds_of_both_servers(
    app, root, gate, held, tmp_path, monkeypatch
):
    # With it a host's reply has no data for the server that asked.
    monkeypatch.delenv("IVY_LSP_RAW_JSON")
    there = tmp_path.resolve() / "host"
    _protocol(there, "h")
    host = create_mcp_app(ToolContext(root=str(there), staging_dir=None))
    gate.hold("b_1")
    async with served(host) as port:
        here = asyncio.create_task(_index(app, protocol="b"))
        await gate.at("b_1")
        # The lock is held by the build of b, so the host's own waits for it.
        other = asyncio.create_task(_index(host, protocol="h"))
        await asyncio.sleep(0.2)
        held(port)
        # The host runs in a thread of this process, and holds no host itself.
        here_only = threading.current_thread()
        for reader in ("ivy_lsp.mcp.tools", "ivy_lsp.mcp.client"):
            monkeypatch.setattr(
                f"{reader}.get_sidecar_port",
                lambda: port if threading.current_thread() is here_only else None,
            )
        stop = asyncio.create_task(_index(app, action="stop"))
        # The host's build ends while the file of the one here is still read.
        ended = await asyncio.wait_for(other, 20)
        assert ended["outcome"]["detail"] == "stopped, and no new index written: h"
        gate.let_go()
        reply = await stop
    assert _verdict(await here) == ("INCOMPLETE", "cancelled")
    kept = ", which keeps the stored index from before, if there was one."
    assert reply["message"] == (
        f"index:b (this server): stopped b{kept} index:h (host {port}): stopped h{kept}"
    )
    assert not _has_index(there, "h")


@pytest.mark.parametrize("finished", [True, False])
async def test_a_host_that_lists_no_build_is_never_asked_to_stop_one(
    finished, app, root, held, monkeypatch
):
    """One whose engine has no ``action`` would start a build."""
    asked = []
    rows = [{"kind": "job", "id": "index:b", "phase": "done"}] if finished else []

    async def call(port, tool, arguments, deadline, meta=None):
        asked.append(tool)
        return CallToolResult(content=[], structuredContent={"records": rows})

    monkeypatch.setattr(sidecar_client, "call_sidecar_once", call)
    held(19853)
    reply = await _index(app, action="stop")

    assert asked == ["ivy_status"]
    assert reply["stopped"] == []
    assert reply["message"].startswith(
        "No index build was running in this server or in the Language Server on port "
        "19853; nothing was ended. The Language Server on port 19853 lists no build. "
        "Its engine is not known to be this server's: "
    )


async def test_a_stop_without_time_left_does_not_ask_the_host(app, held, monkeypatch):
    """Its answer would come after this call's own, which then names no build."""
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_INDEX", "2")
    reset_config()
    asked = []

    async def call(port, tool, arguments, deadline, meta=None):
        asked.append(tool)
        await asyncio.sleep(0.8)
        rows = [{"kind": "job", "id": "index:b", "phase": "running"}]
        return CallToolResult(content=[], structuredContent={"records": rows})

    monkeypatch.setattr(sidecar_client, "call_sidecar_once", call)
    held(19853)
    reply = await _index(app, action="stop")
    assert asked == ["ivy_status"]
    assert reply["warnings"] == [
        "A build in the Language Server on port 19853 is not ended: this call had no "
        "time left to ask for it."
    ]


@pytest.mark.parametrize(
    "mode, uncommitted, warns", [("pinned", 0, False), ("live-optin", 3, True)]
)
async def test_a_host_of_the_same_commit_is_doubted_only_with_uncommitted_files(
    mode, uncommitted, warns, app, held, monkeypatch
):
    """Its commit has ``action`` then, but the code that runs may be older."""

    async def call(*_args, **_kwargs):
        return CallToolResult(content=[], structuredContent={"records": []})

    monkeypatch.setattr(sidecar_client, "call_sidecar_once", call)
    own = EngineCode(True, "pinned", "a" * 40, 0, None)
    monkeypatch.setattr(analysis_tools, "running_engine", lambda: own)
    held(19853)
    host = EngineCode(True, mode, "a" * 40, uncommitted, None)
    sidecar_client.set_sidecar_host_engine(19853, {"engine": host.as_dict()})
    reply = await _index(app, action="stop")
    assert ("warnings" in reply) == warns


@pytest.mark.parametrize(
    "theirs, sent", [("a" * 40, True), ("b" * 40, False), (None, False)]
)
@pytest.mark.usefixtures("root")
async def test_a_status_goes_only_to_a_host_of_the_same_engine(
    theirs, sent, app, held, monkeypatch
):
    """Any other may lack the parameter ``action``, and would start a build."""
    asked = []

    async def call(port, tool, arguments, deadline, meta=None):
        asked.append(arguments["action"])
        return CallToolResult(content=[], structuredContent={"status_reports": []})

    monkeypatch.setattr("ivy_lsp.mcp.tools.call_sidecar_once", call)
    own = EngineCode(True, "pinned", "a" * 40, 0, None)
    monkeypatch.setattr("ivy_lsp.mcp.tools.running_engine", lambda: own)
    held(19853)
    if theirs is not None:
        host = EngineCode(True, "pinned", theirs, 0, None)
        sidecar_client.set_sidecar_host_engine(19853, {"engine": host.as_dict()})
    await _index(app, action="status")
    assert asked == ["status"] * sent


async def test_a_stop_says_that_a_host_could_not_be_read(app, held, monkeypatch):
    async def gone(*_args, **_kwargs):
        return None

    monkeypatch.setattr(sidecar_client, "call_sidecar_once", gone)
    held(19853)
    reply = await _index(app, action="stop")
    assert reply["warnings"] == [
        "A build in the Language Server on port 19853 is not ended: it was not read "
        "(the sidecar was not reached before the send)."
    ]
    assert reply["message"].startswith(
        "No index build was running in this server; nothing was ended. "
    )
