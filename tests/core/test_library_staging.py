"""Library staging, read through both of its callers (Engine Landing 380).

Library staging copies the ``.ivy`` files of a test's workspace layer into Ivy's
standard library folder for the length of one ``target=test`` compile, so the
compiler finds them by name; it never overwrites or removes a file it did not
copy. Two callers stage: ``run_ivy_compile`` (the MCP ``ivy_compile``) and
``IvyRunner.compile`` (the Language Server's ``ivy/compile``). Every test here
runs against both, on a workspace whose include folder is a stand-in patched at
the caller's own module, so no test writes into the real one.

The rulings are Engine Landing 372's: a file in no layer stages nothing (R1); a
layer stages the union of its include paths minus the marker's
``exclude_paths`` (R2); a different-bytes collision refuses (R3); a refusal or an
OS error removes every copy the run made and the compiler never runs (R4, R7).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

import pytest

from ivy_lsp.core import ivy_run, verification
from ivy_lsp.core.ivy_run import IvyRunner, RunWorkspace
from ivy_lsp.infra.utils.async_subprocess import SubprocessResult
from tests.helpers.scripted_interpreter import ScriptedInterpreter

pytestmark = pytest.mark.unit


@dataclass
class Compiled:
    """One compile, as either caller ran it.

    Attributes:
        caller: ``"mcp"`` or ``"lsp"``.
        result: The caller's own result.
        seen: The include folder's files and bytes while each compiler ran, one
            mapping per run; empty when the compiler never ran.
    """

    caller: str
    result: dict[str, Any]
    seen: list[dict[str, bytes]]

    @property
    def during(self) -> list[list[str]]:
        """The include folder's names while each compiler ran."""
        return [sorted(files) for files in self.seen]

    @property
    def warnings(self) -> list[str]:
        return list(self.result.get("staging_warnings") or [])


Compile = Callable[[Path, Path, Path], Awaitable[Compiled]]


@pytest.fixture(params=["mcp", "lsp"])
def compile_with(request, monkeypatch) -> Compile:
    """Compile a file through one caller, with *include* as Ivy's include folder."""

    async def run(path: Path, include: Path, workspace_root: Path) -> Compiled:
        seen: list[dict[str, bytes]] = []
        if request.param == "mcp":
            monkeypatch.setattr(verification, "ivy_stdlib_dir", lambda: str(include))

            async def fake_subprocess(*_args, **_kwargs):
                seen.append(_snapshot(include))
                return SubprocessResult(
                    success=True, message="OK", output_lines=[], duration=0.1
                )

            monkeypatch.setattr(verification, "run_ivy_subprocess", fake_subprocess)
            result = await verification.run_ivy_compile(
                str(path), workspace_root=str(workspace_root), target="test"
            )
        else:
            monkeypatch.setattr(ivy_run, "ivy_stdlib_dir", lambda: str(include))
            runner = IvyRunner(
                ScriptedInterpreter(
                    during_run=lambda _call: seen.append(_snapshot(include))
                ),
                lambda: RunWorkspace(None, None, str(workspace_root)),
            )
            result = dict(await runner.compile(str(path), target="test"))
        return Compiled(request.param, result, seen)

    return run


def _marker(
    root: Path,
    layers: list[list[str]] | None = None,
    *,
    include_paths: list[str] | None = None,
    exclude_paths: list[str] | None = None,
) -> Path:
    data: dict[str, Any] = {"version": 3, "scope_detection": "auto"}
    if layers is not None:
        data["workspace_layers"] = [
            {"id": f"layer{i}", "include_paths": paths, "priority": 1}
            for i, paths in enumerate(layers)
        ]
    if include_paths is not None:
        data["include_paths"] = include_paths
    if exclude_paths is not None:
        data["exclude_paths"] = exclude_paths
    root.mkdir(parents=True, exist_ok=True)
    marker = root / ".ivyworkspace"
    marker.write_text(json.dumps(data))
    return marker


def _ivy(path: Path, body: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#lang ivy1.7\n{body}")
    return path


def _include(tmp_path: Path, **existing: str) -> Path:
    include = tmp_path / "include" / "1.7"
    include.mkdir(parents=True)
    for name, body in existing.items():
        (include / f"{name}.ivy").write_text(body)
    return include


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


def _assert_refused(compiled: Compiled, *paths: Path) -> None:
    """The compile refused before the compiler ran, naming every path."""
    assert compiled.during == [], "the compiler ran despite a staging failure"
    result = compiled.result
    assert result["success"] is False
    if compiled.caller == "mcp":
        detail = result["staging_failed"]
        assert result["diagnostics"] == []
    else:
        detail = result["error_summary"]
        assert result["cannot_run"] is False
    for path in paths:
        assert str(path) in detail, (path, detail)


# -- R1: a file in no layer stages nothing ------------------------------------------


@pytest.mark.parametrize("declared", ["layers", "include_paths"])
async def test_a_file_in_no_layer_stages_nothing(tmp_path, compile_with, declared):
    """The compile runs against Ivy's standard library alone, and says why.

    Before 380, a file in no layer staged the bare workspace root: in
    panther_ivy that copied ``test/``'s 290 files into the shared include
    folder, where they stayed.
    """
    ws = tmp_path / "ws"
    if declared == "layers":
        marker = _marker(ws, [["proto/stack"]])
    else:
        marker = _marker(ws, include_paths=["proto/stack"])
    _ivy(ws / "proto" / "stack" / "proto_types.ivy")
    _ivy(ws / "elsewhere" / "helper.ivy")
    model = _ivy(ws / "elsewhere" / "main.ivy")
    include = _include(tmp_path, keep="# not ours")
    before = _snapshot(include)

    compiled = await compile_with(model, include, ws)

    assert compiled.during == [["keep.ivy"]]
    assert _snapshot(include) == before
    (warning,) = [w for w in compiled.warnings if "none of its layers" in w]
    assert str(marker) in warning


# -- R2: a layer stages its include paths, minus the exclusions ---------------------


async def test_a_layer_stages_its_include_paths_not_their_common_ancestor(
    tmp_path, compile_with
):
    """A sibling under the paths' common ancestor is not in the layer."""
    ws = tmp_path / "ws"
    _marker(ws, [["proto/a", "proto/b"]])
    one = _ivy(ws / "proto" / "a" / "one.ivy", "# a's one")
    _ivy(ws / "proto" / "b" / "two.ivy")
    # Same name as a's file, different bytes, outside the layer.
    _ivy(ws / "proto" / "c" / "one.ivy", "# c's one")
    _ivy(ws / "proto" / "c" / "three.ivy")
    model = _ivy(ws / "proto" / "a" / "main.ivy")
    include = _include(tmp_path)

    compiled = await compile_with(model, include, ws)

    assert compiled.during == [["main.ivy", "one.ivy", "two.ivy"]]
    assert compiled.seen[0]["one.ivy"] == one.read_bytes()
    assert os.listdir(include) == []


async def test_a_file_under_an_excluded_path_is_never_staged(tmp_path, compile_with):
    ws = tmp_path / "ws"
    _marker(ws, [["proto"]], exclude_paths=["proto/vendor"])
    _ivy(ws / "proto" / "stack" / "proto_types.ivy")
    _ivy(ws / "proto" / "vendor" / "vendored.ivy")
    model = _ivy(ws / "proto" / "stack" / "main.ivy")
    include = _include(tmp_path)

    compiled = await compile_with(model, include, ws)

    assert compiled.during == [["main.ivy", "proto_types.ivy"]]


async def test_a_marker_declaring_no_scope_stages_its_root_minus_exclusions(
    tmp_path, compile_with
):
    ws = tmp_path / "ws"
    _marker(ws, exclude_paths=["vendor"])
    _ivy(ws / "stack" / "proto_types.ivy")
    _ivy(ws / "vendor" / "vendored.ivy")
    model = _ivy(ws / "stack" / "main.ivy")
    include = _include(tmp_path)

    compiled = await compile_with(model, include, ws)

    assert compiled.during == [["main.ivy", "proto_types.ivy"]]


# -- R3, R4: a different-bytes collision refuses, and nothing is left ----------------


async def test_a_sibling_collision_with_different_bytes_refuses(tmp_path, compile_with):
    ws = tmp_path / "ws"
    _marker(ws, [["proto/a", "proto/b"]])
    first = _ivy(ws / "proto" / "a" / "dup.ivy", "# a")
    second = _ivy(ws / "proto" / "b" / "dup.ivy", "# b")
    model = _ivy(ws / "proto" / "a" / "main.ivy")
    include = _include(tmp_path, keep="# not ours")
    before = _snapshot(include)

    compiled = await compile_with(model, include, ws)

    _assert_refused(compiled, first, second)
    assert _snapshot(include) == before


async def test_a_pre_existing_file_with_different_bytes_refuses_and_survives(
    tmp_path, compile_with
):
    """Staging never overwrites or deletes a file it did not create."""
    ws = tmp_path / "ws"
    _marker(ws, [["proto"]])
    ours = _ivy(ws / "proto" / "dup.ivy", "# ours")
    model = _ivy(ws / "proto" / "main.ivy")
    include = _include(tmp_path, dup="# already there")
    before = _snapshot(include)

    compiled = await compile_with(model, include, ws)

    _assert_refused(compiled, ours, include / "dup.ivy")
    assert _snapshot(include) == before


async def test_an_os_error_while_copying_removes_every_copy_already_made(
    tmp_path, compile_with
):
    """The copy of ``b.ivy`` fails; ``a.ivy``, already copied, is removed."""
    ws = tmp_path / "ws"
    _marker(ws, [["proto"]])
    _ivy(ws / "proto" / "a.ivy")
    unreadable = _ivy(ws / "proto" / "b.ivy")
    _ivy(ws / "proto" / "c.ivy")
    model = _ivy(ws / "proto" / "main.ivy")
    include = _include(tmp_path, keep="# not ours")
    before = _snapshot(include)
    unreadable.chmod(0)
    try:
        compiled = await compile_with(model, include, ws)
    finally:
        unreadable.chmod(0o644)

    _assert_refused(compiled, unreadable)
    assert _snapshot(include) == before


# -- R3: identical bytes are no collision --------------------------------------------


async def test_an_identical_pre_existing_file_is_used_and_survives(
    tmp_path, compile_with
):
    ws = tmp_path / "ws"
    _marker(ws, [["proto"]])
    _ivy(ws / "proto" / "same.ivy", "# shared")
    _ivy(ws / "proto" / "only_ours.ivy")
    model = _ivy(ws / "proto" / "main.ivy")
    include = _include(tmp_path, same="#lang ivy1.7\n# shared")
    before = _snapshot(include)

    compiled = await compile_with(model, include, ws)

    assert compiled.during == [["main.ivy", "only_ours.ivy", "same.ivy"]]
    assert compiled.result["success"] is True
    assert _snapshot(include) == before


async def test_identical_siblings_with_one_name_stage_once(
    tmp_path, compile_with, caplog
):
    """A control: two byte-identical files of one name are one staged file."""
    ws = tmp_path / "ws"
    _marker(ws, [["proto/a", "proto/b"]])
    _ivy(ws / "proto" / "a" / "same.ivy", "# shared")
    _ivy(ws / "proto" / "b" / "same.ivy", "# shared")
    model = _ivy(ws / "proto" / "a" / "main.ivy")
    include = _include(tmp_path)

    with caplog.at_level(logging.WARNING):
        compiled = await compile_with(model, include, ws)

    assert compiled.during == [["main.ivy", "same.ivy"]]
    assert compiled.result["success"] is True
    assert os.listdir(include) == []
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
