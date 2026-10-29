"""Compile folders, read through both callers.

A **compile folder** is a fresh folder of links made for one compile. It mirrors
the folder the compile opens its file through (the server's layer folder, its
flat root, or the file's own folder): one link per entry, to the entry's real
path, and an empty ``build/``. The compiler runs there and writes its output
there, and the folder is removed when the compile ends, so no compile writes
Ivy's include folder or the model tree. Two callers compile:
``run_ivy_compile`` (the MCP ``ivy_compile``) and ``IvyRunner.compile`` (the
Language Server's ``ivy/compile``). Every case here runs against both, with a
scripted compiler that records where it ran and what it saw while it ran.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable

import pytest

from ivy_lsp.core import environment, ivy_run, verification
from ivy_lsp.core.ivy_run import IvyRunner, RunWorkspace
from ivy_lsp.core.staging.flat import relink_in_place
from ivy_lsp.infra.utils.async_subprocess import SubprocessResult
from tests.helpers.scripted_interpreter import ScriptedInterpreter

pytestmark = pytest.mark.unit


@dataclass
class Run:
    """One start of the compiler, as it saw the disk while it ran.

    Attributes:
        cwd: The folder it ran in.
        entry: The file it was handed, its last argument.
        include: Ivy's include folder's names while it ran.
        links: Each entry of ``cwd`` but ``build``: its real path, and whether
            it resolves.
        build: ``cwd`` held a ``build`` folder.
    """

    cwd: str
    entry: str
    include: list[str]
    links: dict[str, tuple[str, bool]]
    build: bool


def _observe(cwd: str, entry: str, include: Path) -> Run:
    links = {
        item.name: (os.path.realpath(item.path), os.path.exists(item.path))
        for item in os.scandir(cwd)
        if item.name != "build"
    }
    return Run(
        cwd=cwd,
        entry=entry,
        include=sorted(p.name for p in include.iterdir()),
        links=links,
        build=os.path.isdir(os.path.join(cwd, "build")),
    )


# How each scripted run ends, in each caller's own terms.
_SUBPROCESS = {
    "ok": SubprocessResult(success=True, message="OK", duration=0.1),
    "fail": SubprocessResult(success=False, message="Exit code 1", returncode=1),
    "timeout": SubprocessResult(success=False, message="Timed out after 1s"),
}
_PROCESS = {
    "ok": {"ok": True, "message": "OK"},
    "fail": {"ok": False, "message": "Exit code 1"},
    "timeout": {"ok": False, "message": "Timed out after 1s", "timed_out": True},
}


class _Compiler(ScriptedInterpreter):
    """A scripted interpreter that awaits *hook* while each run is in place."""

    def __init__(self, hook: Callable[[str, str], Awaitable[None]], **reply: Any):
        super().__init__(**reply)
        self._hook = hook

    async def run(self, argv, *, cwd, env, timeout, slot, name):
        await self._hook(cwd, list(argv)[-1])
        return await super().run(
            argv, cwd=cwd, env=env, timeout=timeout, slot=slot, name=name
        )


class Harness:
    """Compiles through one caller; every compiler start lands on ``runs``.

    Attributes:
        caller: ``"mcp"`` or ``"lsp"``.
        runs: Every compiler start, in order.
        outcome: How the next runs end: ``ok``, ``fail``, ``timeout`` or
            ``cancel`` (the run is cancelled while the compiler runs).
        during: Awaited with the run's folder while the compiler runs, before
            the disk is read.
    """

    def __init__(self, caller: str, include: Path, monkeypatch) -> None:
        self.caller = caller
        self.include = include
        self.runs: list[Run] = []
        self.outcome = "ok"
        self.during: Callable[[str], Awaitable[None]] | None = None
        if caller == "mcp":
            monkeypatch.setattr(verification, "run_ivy_subprocess", self._subprocess)

    async def _hook(self, cwd: str, entry: str) -> None:
        if self.during is not None:
            await self.during(cwd)
        self.runs.append(_observe(cwd, entry, self.include))
        if self.outcome == "cancel":
            raise asyncio.CancelledError

    async def _subprocess(self, cmd, *, cwd: str = "", **_kwargs):
        await self._hook(cwd, cmd[-1])
        return _SUBPROCESS[self.outcome]

    async def compile(
        self,
        path: Path,
        *,
        resolver: Any = None,
        staging_dir: str | None = None,
        target: str = "test",
    ) -> dict[str, Any]:
        """Compile *path* through this harness's caller and return its result."""
        if self.caller == "mcp":
            return await verification.run_ivy_compile(
                str(path), target=target, staging_dir=staging_dir, resolver=resolver
            )
        reply = _PROCESS.get(self.outcome, _PROCESS["ok"])
        runner = IvyRunner(
            _Compiler(self._hook, **reply),
            lambda: RunWorkspace(resolver=resolver, staging_dir=staging_dir),
        )
        return dict(await runner.compile(str(path), target=target))


@pytest.fixture(params=["mcp", "lsp"])
def harness(request, monkeypatch, tmp_path) -> Harness:
    """A harness on one caller, with a stand-in for Ivy's include folder."""
    include = tmp_path / "ivy-stdlib" / "1.7"
    include.mkdir(parents=True)
    (include / "own.ivy").write_text("#lang ivy1.7\n")
    for module in (environment, verification, ivy_run):
        monkeypatch.setattr(
            module, "ivy_stdlib_dir", lambda: str(include), raising=False
        )
    return Harness(request.param, include, monkeypatch)


def _marker(root: Path, layers: list[list[str]], **extra: Any) -> None:
    data: dict[str, Any] = {
        "version": 3,
        "scope_detection": "auto",
        "workspace_layers": [
            {"id": f"layer{i}", "include_paths": paths, "priority": 1}
            for i, paths in enumerate(layers)
        ],
        **extra,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / ".ivyworkspace").write_text(json.dumps(data))


def _ivy(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#lang ivy1.7\n")
    return path


@dataclass
class World:
    """A one-layer workspace and the server's staging root for it.

    Attributes:
        test: The test file compiled.
        files: Every real file of the layer, the test included.
        root: The server's staging root.
        layer_dir: The layer's folder in it.
        resolver: A resolver whose maps the staging lookup reads.
    """

    test: Path
    files: list[Path]
    root: Path
    layer_dir: Path
    resolver: Any


def _world(tmp_path: Path, *, link_the_test: bool = True) -> World:
    ws = tmp_path / "ws"
    _marker(ws, [["proto"]])
    files = [
        _ivy(ws / "proto" / "types.ivy"),
        _ivy(ws / "proto" / "frame.ivy"),
        _ivy(ws / "proto" / "proto_server_test.ivy"),
    ]
    test = files[2]
    root = tmp_path / "stage"
    layer_dir = root / "layer_layer0"
    layer_dir.mkdir(parents=True)
    linked = files if link_the_test else files[:2]
    for path in linked:
        os.symlink(path, layer_dir / path.name)
    resolver = SimpleNamespace(
        _staging_dir=str(root),
        _file_to_layer={os.path.realpath(p): "layer0" for p in linked},
        _partition_staging={"layer0": str(layer_dir)},
        _staging_lock=None,
        refresh_if_moved=lambda: None,
    )
    return World(test, files, root, layer_dir, resolver)


async def _compile_in(harness: Harness, world: World, **kwargs: Any) -> dict:
    return await harness.compile(
        world.test, resolver=world.resolver, staging_dir=str(world.root), **kwargs
    )


def _refusal(harness: Harness, result: dict[str, Any]) -> str:
    """The cause of a compile refused before the compiler ran."""
    assert harness.runs == [], "the compiler ran"
    assert result["success"] is False
    assert result["diagnostics"] == []
    summary = result["error_summary"]
    assert summary.startswith("staging failed: "), summary
    cause = summary.removeprefix("staging failed: ")
    if harness.caller == "mcp":
        assert result["staging_failed"] == cause
    else:
        assert result["cannot_run"] is False
    return cause


def _same(a: str, b: str | Path) -> bool:
    return os.path.realpath(a) == os.path.realpath(str(b))


# -- Ivy's include folder -----------------------------------------------------------


async def test_the_include_folder_holds_only_its_own_files_while_a_test_compiles(
    harness, tmp_path
):
    world = _world(tmp_path)

    await _compile_in(harness, world)

    (run,) = harness.runs
    assert run.include == ["own.ivy"]


# -- one folder per compile ---------------------------------------------------------


async def test_two_compiles_of_one_test_at_once_run_in_different_folders(
    harness, tmp_path
):
    world = _world(tmp_path)
    started = 0
    both = asyncio.Event()

    async def wait_for_the_other(_cwd: str) -> None:
        nonlocal started
        started += 1
        if started == 2:
            both.set()
        await asyncio.wait_for(both.wait(), timeout=5)

    harness.during = wait_for_the_other
    await asyncio.gather(_compile_in(harness, world), _compile_in(harness, world))

    first, second = harness.runs
    assert first.cwd != second.cwd
    for run in (first, second):
        assert _same(os.path.dirname(run.cwd), world.root / "compile")


@pytest.mark.parametrize("outcome", ["ok", "fail", "timeout", "cancel"])
async def test_the_compile_folder_mirrors_the_layer_folder_and_goes_when_it_ends(
    harness, tmp_path, outcome
):
    world = _world(tmp_path)
    harness.outcome = outcome

    if outcome == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await _compile_in(harness, world)
    else:
        result = await _compile_in(harness, world)
        assert result["success"] is (outcome == "ok")
        assert bool(result.get("timed_out")) is (outcome == "timeout")

    # Where it ran, read first: the folder that is gone below was the one used.
    (run,) = harness.runs
    assert _same(os.path.dirname(run.cwd), world.root / "compile")
    assert run.entry == world.test.name
    assert run.build
    assert run.links == {p.name: (os.path.realpath(p), True) for p in world.files}
    assert not os.path.lexists(run.cwd)
    # Removing the folder removed links only: every real file and the layer
    # folder's own links are still there.
    assert all(p.is_file() for p in world.files)
    assert sorted(os.listdir(world.layer_dir)) == sorted(p.name for p in world.files)


async def test_a_relink_while_a_compile_runs_leaves_its_folder_whole(harness, tmp_path):
    world = _world(tmp_path)

    async def relink_everything(_cwd: str) -> None:
        relink_in_place(str(world.layer_dir), {})
        relink_in_place(str(world.root), {})

    harness.during = relink_everything
    await _compile_in(harness, world)

    (run,) = harness.runs
    assert set(run.links) == {p.name for p in world.files}
    assert all(resolves for _target, resolves in run.links.values())


async def test_a_file_in_no_layer_compiles_in_a_mirror_of_its_own_folder(
    harness, tmp_path
):
    loose = tmp_path / "loose"
    model = _ivy(loose / "model.ivy")
    sibling = _ivy(loose / "sibling.ivy")

    await harness.compile(model)

    (run,) = harness.runs
    assert not _same(run.cwd, loose)
    assert _same(os.path.dirname(run.cwd), tempfile.gettempdir())
    assert not os.path.basename(run.cwd).startswith("ivy-lsp-compile-")
    assert run.links == {
        "model.ivy": (os.path.realpath(model), True),
        "sibling.ivy": (os.path.realpath(sibling), True),
    }
    assert run.build
    assert not os.path.lexists(run.cwd)
    assert sorted(os.listdir(loose)) == ["model.ivy", "sibling.ivy"]


# -- a layered file the server has no folder for ----------------------------------


async def test_a_layered_file_before_the_layer_folders_exist_is_refused(
    harness, tmp_path
):
    world = _world(tmp_path)

    result = await harness.compile(world.test)

    cause = _refusal(harness, result)
    assert "the server's layer folders are not built yet" in cause
    assert world.test.name in cause and "layer0" in cause


async def test_a_layered_file_its_layer_folder_does_not_link_is_refused(
    harness, tmp_path
):
    world = _world(tmp_path, link_the_test=False)

    result = await _compile_in(harness, world)

    cause = _refusal(harness, result)
    assert "the layer folder for layer0 does not link" in cause
    assert world.test.name in cause


@pytest.mark.parametrize(
    ("folder", "extra"),
    [
        ("scratch", {"exclude_paths": ["proto/scratch"]}),
        ("examples", {}),
    ],
    ids=["exclude_paths", "pruned_by_name"],
)
async def test_a_file_the_workspace_excludes_compiles_as_one_in_no_layer(
    harness, tmp_path, folder, extra
):
    ws = tmp_path / "ws"
    _marker(ws, [["proto"]], **extra)
    _ivy(ws / "proto" / "types.ivy")
    model = _ivy(ws / "proto" / folder / "model.ivy")

    result = await harness.compile(model)

    (run,) = harness.runs
    assert result["success"] is True
    assert not _same(run.cwd, model.parent)
    assert run.links == {"model.ivy": (os.path.realpath(model), True)}


# -- the editor's compile reads the disk first --------------------------------------


async def test_the_editor_compile_reads_the_disk_before_it_picks_a_folder(tmp_path):
    from tests.test_commands import (
        _as_entry_point,
        _layered,
        _make_namedtuple_params,
        _make_registered_handlers,
    )

    events: list[str] = []
    source, _layer_dir, resolver = _layered(tmp_path)
    resolver.refresh_if_moved = lambda: events.append("refresh")
    interpreter = ScriptedInterpreter(
        "ok", during_run=lambda _call: events.append("compile")
    )
    server, registered, _ = _make_registered_handlers(interpreter)
    server.indexer.resolver = resolver
    server.indexer._workspace_root = str(tmp_path)
    _as_entry_point(server, source)
    params = _make_namedtuple_params(
        {
            "textDocument": {"uri": source.as_uri()},
            "workDoneToken": None,
            "target": "test",
        }
    )

    await registered["ivy/compile"](params)

    assert events == ["refresh", "compile"]
