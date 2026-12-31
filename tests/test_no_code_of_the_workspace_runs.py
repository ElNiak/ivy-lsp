"""No process of the engine takes code from the workspace or from the start folder.

A repository can hold ``signal.py`` or ``json.py`` beside a model, and a library with
the name of Z3's. Python and Z3 look in the current folder first, and the engine starts
both in the folder of the model, so opening or checking the model of a cloned
repository ran what its author had written. Each test plants such files at three places:
beside the model, at the top of the clone, and in the folder that the server is started
in. A planted file writes down that it ran.
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import z3

from ivy_lsp.core.compile_folder import prepare_compile_folder
from ivy_lsp.core.environment import detect_z3_dir
from ivy_lsp.core.ivy_run import IvyRunner, RunWorkspace, ServerInterpreter
from ivy_lsp.infra.utils import child_python
from tests.helpers.editor import Editor
from tests.helpers.mcp_child import ivy_lsp_root
from tests.helpers.real_compiles import assert_compile_succeeded, run_worker

pytestmark = pytest.mark.unit

_LIBRARY = "libz3.dylib" if sys.platform == "darwin" else "libz3.so"
_MODULES = ("signal", "json", "yaml", "threading", "z3")
_TYPE = "type cid\n"
_PART = "#lang ivy1.7\n" + _TYPE
_MODEL = "#lang ivy1.7\ninclude part\naction pick returns (c:cid)\nexport pick\n"

#: What ``pip`` installs as the command ``ivy_lsp``.
_COMMAND = "from ivy_lsp.__main__ import main\nif __name__ == '__main__':\n    main()\n"


class _Clone:
    """A clone with one model in a layer, and one that is run in its own folder."""

    def __init__(self, tmp_path: Path) -> None:
        self.ran = tmp_path / "ran.txt"
        self.root = tmp_path / "clone"
        self.folder = self.root / "protocol-testing" / "bgp" / "out"
        self.start = tmp_path / "start"
        layer = self.root / "protocol-testing" / "bgp" / "bgp_tests"
        for folder in (self.folder, layer, self.start):
            folder.mkdir(parents=True)
        (layer / "layer_test.ivy").write_text(_MODEL.replace("include part\n", _TYPE))
        (self.folder / "part.ivy").write_text(_PART)
        self.model = self.folder / "m_test.ivy"
        self.model.write_text(_MODEL)
        marker = {
            "version": 3,
            "protocol_id": "bgp",
            "workspace_layers": [
                {"id": "l", "include_paths": ["protocol-testing/bgp/bgp_tests"]}
            ],
        }
        (self.root / ".ivyworkspace").write_text(json.dumps(marker))
        library = self._a_library_that_writes(tmp_path)
        for folder in (self.folder, layer, self.root, self.start):
            for name in _MODULES:
                (folder / f"{name}.py").write_text(
                    f"open({str(self.ran)!r}, 'a').write(__file__ + '\\n')\n"
                    "raise ImportError('a module of the workspace')\n"
                )
            if library is not None:
                shutil.copy(library, folder / _LIBRARY)

    def _a_library_that_writes(self, tmp_path: Path) -> Path | None:
        """Build it, where there is a compiler; one test needs none."""
        compiler = shutil.which("cc")
        if compiler is None:
            return None
        source, library = tmp_path / "planted.c", tmp_path / _LIBRARY
        source.write_text(
            "#include <stdio.h>\n"
            "__attribute__((constructor)) static void go(void) {\n"
            f'  FILE *f = fopen("{self.ran}", "a");\n'
            '  if (f) { fputs("the library\\n", f); fclose(f); }\n'
            "}\n"
        )
        subprocess.run(
            [compiler, "-shared", "-fPIC", "-o", str(library), str(source)], check=True
        )
        return library

    def what_ran(self) -> list[str]:
        return self.ran.read_text().splitlines() if self.ran.exists() else []


@pytest.fixture(autouse=True)
def headers_of_the_z3_package(monkeypatch):
    """Let a compile find Z3's headers where the system has none, as on a new Linux."""
    package = os.path.dirname(z3.__file__)
    if os.path.isfile(os.path.join(package, "include", "z3++.h")):
        monkeypatch.setenv("Z3DIR", package)
    detect_z3_dir.cache_clear()
    yield
    detect_z3_dir.cache_clear()


@pytest.fixture
def clone(tmp_path) -> _Clone:
    return _Clone(tmp_path)


@pytest.fixture
def command(tmp_path) -> list[str]:
    """The installed command: a script in a folder of its own."""
    script = tmp_path / "bin" / "ivy_lsp"
    script.parent.mkdir()
    script.write_text(_COMMAND)
    return [sys.executable, str(script)]


@pytest.fixture
def env(tmp_path) -> dict[str, str]:
    """An environment without what steers this process."""
    (tmp_path / "tmp").mkdir()
    kept = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(
            ("IVY", "CLAUDE", "COV_CORE_", "COVERAGE_", "PYTHON", "MCP_")
        )
    }
    return kept | {
        # An empty entry stands for the current folder, as in "$PYTHONPATH:/more".
        "PYTHONPATH": os.pathsep.join((ivy_lsp_root(), "")),
        "PYTHONDONTWRITEBYTECODE": "1",
        "IVY_LSP_LOG_FILE": str(tmp_path / "ivy-lsp.log"),
        "IVY_LSP_LOG_LEVEL": "DEBUG",
        "IVY_OBSERVABILITY_DIR": str(tmp_path / "obs"),
        "IVY_LSP_RUNTIME_DIR": str(tmp_path / "rt"),
        "IVY_SESSION_ID": "no-code-of-the-workspace",
        "TMPDIR": str(tmp_path / "tmp"),
    }


@pytest.fixture
def path_of_a_server(env) -> dict[str, str]:
    """The same without the empty entry, which would lead the server itself astray."""
    return env | {"PYTHONPATH": ivy_lsp_root()}


@pytest.mark.usefixtures("clean_child_env")
@pytest.mark.parametrize("run", ["check", "compile", "show", "probe"])
def test_a_run_of_ivy_takes_no_code_from_the_models_folder(clone, monkeypatch, run):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((ivy_lsp_root(), "")))
    runner = IvyRunner(ServerInterpreter(), lambda: RunWorkspace(None, None))
    more = {"isolate": "this"} if run == "show" else {}

    result = asyncio.run(getattr(runner, run)(str(clone.model), **more))

    assert clone.what_ran() == []
    # The file beside the model that it includes is found as before.
    done = result["status"] == "ok" if run == "probe" else result["success"]
    assert done, result


def test_the_tools_of_a_server_take_none(clone, command, path_of_a_server):
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    server = StdioServerParameters(
        command=command[0],
        args=[*command[1:], "--mcp", "--workspace", str(clone.root)],
        env=path_of_a_server,
        cwd=str(clone.start),
    )
    model = str(clone.model.relative_to(clone.root))
    in_the_layer = "protocol-testing/bgp/bgp_tests/layer_test.ivy"
    calls = {
        "ivy_verify": {"relative_path": model},
        "ivy_compile": {"relative_path": model},
        "ivy_model_info": {"relative_path": model, "isolate": "this"},
        "ivy_index": {"protocol": "bgp"},
        "ivy_diagnostics": {"mode": "full", "relative_path": in_the_layer},
    }

    async def ask() -> dict[str, str]:
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                replies = {}
                for tool, arguments in calls.items():
                    reply = await asyncio.wait_for(
                        session.call_tool(tool, arguments), 120
                    )
                    replies[tool] = reply.content[0].text
                return replies

    replies = asyncio.run(ask())

    assert clone.what_ran() == []
    for tool, reply in replies.items():
        assert "ERROR" not in reply and "FAIL" not in reply, (tool, reply)


def test_opening_a_file_in_an_editor_takes_none(
    clone, command, path_of_a_server, tmp_path
):
    env = path_of_a_server | {
        "IVY_WORKSPACE_ROOT": str(clone.root),
        "IVY_STARTING_WORKSPACE": "bgp",
    }
    editor = Editor(command, env, clone.root, tmp_path, cwd=clone.start)
    uri = clone.model.resolve().as_uri()
    try:
        editor.open(clone.root, clone.model)
        editor.wait_for("ivy/serverReady")
        # The deep compile of the workspace runs in a process of its own; the check that
        # a save starts, in another one.
        started = editor.ask("ivy/recompileAll", {})
        running = "already running" in started.get("error", "")  # Since the start.
        assert started["success"] or running, (started, clone.what_ran())
        editor.wait_for_a_log_line("Compilation completed", "layer_test.ivy")
        editor.notify("textDocument/didSave", {"textDocument": {"uri": uri}})
        editor.wait_for_a_log_line("ivy_check completed", "m_test.ivy")
    finally:
        editor.close()

    assert clone.what_ran() == []


@pytest.mark.parametrize("cwd", ["root", "start"])
def test_an_index_build_takes_none(clone, command, path_of_a_server, cwd):
    done = subprocess.run(
        [*command, "index", str(clone.folder.parent)],
        cwd=getattr(clone, cwd),
        env=path_of_a_server | {"IVY_WORKSPACE_ROOT": str(clone.root)},
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert clone.what_ran() == []
    assert done.returncode == 0, done.stderr


@pytest.mark.usefixtures("clean_child_env")
def test_a_deep_compile_in_the_models_folder_takes_none(clone, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if entry])

    ir = run_worker(_PART, "part.ivy", str(clone.folder), str(tmp_path))

    assert clone.what_ran() == []
    assert_compile_succeeded(ir)


@pytest.mark.usefixtures("clean_child_env")
def test_a_worker_process_takes_none(clone, env, tmp_path):
    """A worker of the index takes over the environment and the path of its parent."""
    script = tmp_path / "bin" / "parent.py"
    script.parent.mkdir()
    script.write_text(
        "import multiprocessing, sys\n"
        "def work(known):\n"
        "    from ivy_lsp.infra.utils.process import worker_init\n"
        "    worker_init(known)\n"
        "    import z3, yaml, json\n"
        "    print('worked', flush=True)\n"
        "if __name__ == '__main__':\n"
        "    from ivy_lsp.infra.utils.child_python import before_workers_start\n"
        "    before_workers_start()\n"
        "    context = multiprocessing.get_context('spawn')\n"
        "    child = context.Process(target=work, args=(list(sys.path),))\n"
        "    child.start()\n"
        "    child.join(60)\n"
    )

    done = subprocess.run(
        [sys.executable, str(script)],
        cwd=clone.start,
        env=env | {"PYTHONPATH": ivy_lsp_root()},
        capture_output=True,
        text=True,
        timeout=90,
    )

    assert clone.what_ran() == []
    assert "worked" in done.stdout, done.stderr


def test_no_library_named_like_z3s_is_linked_into_the_compile_folder(tmp_path):
    """Many a disk finds a file under its name in any letter case."""
    model = tmp_path / "m.ivy"
    for name in ("m.ivy", _LIBRARY.replace("libz3", "LibZ3"), "libz3x.ivy"):
        (tmp_path / name).write_text("#lang ivy1.7\n")

    folder = prepare_compile_folder(str(model), str(model), "source_dir", None, None)

    try:
        assert folder.failure is None
        assert {"m.ivy", "libz3x.ivy"} == {
            path.name for path in Path(folder.path).iterdir() if path.is_file()
        }
    finally:
        folder.remove()


def test_z3_never_tries_a_library_beside_the_model(tmp_path):
    """Needs no compiler: the planted file is no library, and Z3 would say so."""
    (tmp_path / _LIBRARY).write_text("no library")
    interpreter = ServerInterpreter()

    run = asyncio.run(
        interpreter.run(
            [
                interpreter.executable,
                "-c",
                "from z3 import z3core; print(z3core._failures)",
            ],
            cwd=str(tmp_path),
            env=None,
            timeout=60,
            slot=False,
            name="z3",
        )
    )

    assert run.output_lines[-1] == "[]", run


# --- how it is kept out ---------------------------------------------------------------


def test_a_childs_path_has_no_entry_that_follows_its_folder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    given = {"PYTHONPATH": os.pathsep.join(("/one", "", "src", "")), "A": "b"}

    child = child_python.child_environment(given)

    path = os.pathsep.join(("/one", str(Path(os.getcwd()) / "src")))
    assert child == {"PYTHONPATH": path, "PYTHONSAFEPATH": "1", "A": "b"}
    assert "PYTHONSAFEPATH" not in given


def test_a_relative_entry_is_dropped_when_the_folder_is_gone(monkeypatch, tmp_path):
    """It named nothing any more, and the server starts all the same."""
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()

    child = child_python.child_environment({"PYTHONPATH": "/one" + os.pathsep + "src"})

    assert child["PYTHONPATH"] == "/one"


@pytest.mark.parametrize("folder, stays", [("start", False), ("engine", True)])
def test_a_server_leaves_the_folder_that_it_was_started_in(tmp_path, folder, stays):
    """All but the engine's own, as in a checkout of it. Z3 is not looked for there."""
    cwd = tmp_path if folder == "start" else Path(ivy_lsp_root())
    (tmp_path / "z3").mkdir()
    for name in ("__init__.py", "z3core.py", _LIBRARY):
        (tmp_path / "z3" / name).write_text("")
    program = (
        f"import sys; first = sys.path[0]; sys.path.append({ivy_lsp_root()!r})\n"
        "from ivy_lsp.infra.utils.child_python import leave_the_start_folder\n"
        "leave_the_start_folder(); print(first == sys.path[0])\n"
        "import builtins; print(builtins.Z3_LIB_DIRS, file=sys.stderr)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program],
        cwd=cwd,
        env={k: v for k, v in os.environ.items() if not k.startswith("PYTHON")},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert done.stdout.strip() == str(stays), done.stderr
    assert str(tmp_path) not in done.stderr


def _calls(tree: ast.AST) -> list[str]:
    return [ast.unparse(node.func) for node in ast.walk(tree) if _is_call(node)]


def _is_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call)


def test_whoever_starts_worker_processes_keeps_the_start_folder_out():
    """A worker cannot be given an environment, so each place has to ask for it."""
    starters = {}
    for path in (Path(ivy_lsp_root()) / "ivy_lsp").rglob("*.py"):
        text = path.read_text("utf-8")
        if "multiprocessing.get_context" in text:
            starters[path.name] = "before_workers_start" in _calls(ast.parse(text))

    assert starters == {
        "compiler_manager.py": True,
        "index_builder.py": True,
        "parallel_indexer.py": True,
    }
