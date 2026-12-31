"""An installation without the optional extra ``mcp``: the index command and the editor.

``pip install ivy-lsp`` brings neither the mcp SDK nor what else the extra names. The
index command, and a Language Server that an editor starts, work all the same. Each test
runs the real command in a child process where a finder refuses every package that only
the extra brings, and the first test shows that the finder does.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.editor import Editor
from tests.helpers.mcp_child import build_toy_workspace, copy_workspace, ivy_lsp_root

pytestmark = pytest.mark.unit

# What the extra names, and what only its packages bring. PyYAML is a dependency of
# the package itself too.
_ONLY_IN_THE_EXTRA = (
    "anyio docker httpx httpx_sse jsonschema mcp multipart pydantic pydantic_core "
    "pydantic_settings python_multipart requests sse_starlette starlette uvicorn"
).split()

_SITECUSTOMIZE = f"""\
import sys


class _WithoutTheExtra:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in {_ONLY_IN_THE_EXTRA!r}:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
        return None


sys.meta_path.insert(0, _WithoutTheExtra())
"""

_PROTOCOLS = ("alpha", "beta")
_WITHIN = 90.0


@pytest.fixture
def child_env(tmp_path) -> dict[str, str]:
    """An environment without the extra, and without what steers this process."""
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(
            ("IVY", "CLAUDE", "COV_CORE_", "COVERAGE_", "PYTHON", "MCP_")
        )
    }
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(_SITECUSTOMIZE)
    (tmp_path / "tmp").mkdir()
    return env | {
        "PYTHONPATH": os.pathsep.join((str(site), ivy_lsp_root())),
        "PYTHONDONTWRITEBYTECODE": "1",
        "IVY_LSP_LOG_FILE": str(tmp_path / "ivy-lsp.log"),
        "IVY_LSP_LOG_LEVEL": "INFO",
        "IVY_OBSERVABILITY_DIR": str(tmp_path / "obs"),
        "IVY_LSP_RUNTIME_DIR": str(tmp_path / "rt"),
        "IVY_LSP_CACHE_DIR": str(tmp_path / "cache"),
        "IVY_SESSION_ID": "without-the-extra",
        "TMPDIR": str(tmp_path / "tmp"),
    }


@pytest.fixture(scope="module")
def indexed(tmp_path_factory) -> Path:
    """Two protocols with current indexes."""
    return build_toy_workspace(tmp_path_factory.mktemp("built") / "ws", _PROTOCOLS)


@pytest.fixture(params=["current", "old", "none"])
def workspace(request, indexed, tmp_path) -> tuple[Path, str]:
    """A copy of it with its indexes as they are, of an older format, or without any."""
    root = copy_workspace(indexed, tmp_path / "ws")
    for protocol in _PROTOCOLS:
        index = root / "protocol-testing" / protocol / ".ivy-index"
        if request.param == "none":
            shutil.rmtree(index)
        elif request.param == "old":
            manifest = json.loads((index / "manifest.json").read_text())
            manifest["version"] -= 1
            (index / "manifest.json").write_text(json.dumps(manifest))
    return root, request.param


def _run(env: dict[str, str], cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=_WITHIN,
    )


def _printed(text: str) -> list[dict]:
    """Every JSON object that the command printed, one after the other."""
    found, decoder = [], json.JSONDecoder()
    while text := text.lstrip():
        value, end = decoder.raw_decode(text)
        found.append(value)
        text = text[end:]
    return found


@pytest.mark.parametrize("package", ["mcp", "anyio", "pydantic", "uvicorn"])
def test_the_child_has_no_package_of_the_extra(child_env, tmp_path, package):
    done = _run(child_env, tmp_path, "-c", f"import {package}")
    assert f"No module named '{package}'" in done.stderr


def _imports_at_run_time(tree: ast.AST) -> set[str]:
    """The modules a file names in its imports, those for a type checker left out."""
    found: set[str] = set()
    waiting: list[ast.AST] = [tree]
    while waiting:
        node = waiting.pop()
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            waiting.extend(node.orelse)
            continue
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.add(node.module or "")
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
        waiting.extend(ast.iter_child_nodes(node))
    return found


def test_only_the_mcp_server_imports_the_tools():
    """The tools need the extra, so nothing that works without it may ask them.

    ``model_builder`` is the one module beside the server that the Language Server
    asks for more than a port or a name.
    """
    package = Path(ivy_lsp_root()) / "ivy_lsp"
    files = [
        path
        for path in package.rglob("*.py")
        if path.relative_to(package).parts[0] != "mcp"
    ]
    asking = [
        str(path.relative_to(package))
        for path in [*files, package / "mcp" / "model_builder.py"]
        if any(
            f"{name}.".startswith("ivy_lsp.mcp.tools.")
            for name in _imports_at_run_time(ast.parse(path.read_text("utf-8")))
        )
    ]
    assert asking == []


def test_the_status_of_every_index_is_told(workspace, child_env):
    root, index = workspace
    done = _run(child_env, root, "-m", "ivy_lsp", "index", "--status", "--all")

    assert done.returncode == 0, done.stderr
    statuses = _printed(done.stdout)
    expected = "fresh" if index == "current" else "stale_major"
    assert [(s["protocol"], s["status"]) for s in statuses] == [
        (protocol, expected) for protocol in _PROTOCOLS
    ]
    if index == "old":
        assert statuses[0]["rebuild_with"].startswith('ivy_index(protocol="alpha")')


@pytest.mark.parametrize("flags", [["--all"], ["--all", "--fast"]])
def test_every_index_is_built(workspace, child_env, flags):
    root, index = workspace
    if "--fast" in flags:
        flags = [*flags, "--allow-tier-downgrade"]
    done = _run(child_env, root, "-m", "ivy_lsp", "index", *flags)

    assert done.returncode == 0, done.stderr
    expected = "skipped_fresh" if index == "current" else "ok"
    assert [(s["protocol"], s["status"]) for s in _printed(done.stdout)] == [
        (protocol, expected) for protocol in _PROTOCOLS
    ]


def test_an_editor_works_on_the_workspace(workspace, child_env, tmp_path):
    root, _index = workspace
    model = root / "protocol-testing" / "alpha" / "types.ivy"
    uri = model.resolve().as_uri()
    editor = Editor([sys.executable, "-m", "ivy_lsp"], child_env, root, tmp_path)
    try:
        editor.open(root, model)
        editor.wait_for("ivy/modelReady")
        # The model holds symbols from here on, and the parser is there too.
        broken = model.read_text() + "after init {\n"
        editor.notify(
            "textDocument/didChange",
            {
                "textDocument": {"uri": uri, "version": 2},
                "contentChanges": [{"text": broken}],
            },
        )
        editor.wait_for(
            "textDocument/publishDiagnostics",
            saying="unexpected end of input",
            uri=uri,
            version=2,
        )
        summary = editor.ask(
            "ivy/modelSummaryTable", {"testFile": "protocol-testing/alpha/types.ivy"}
        )
        assert {row["protocol"] for row in summary["rows"]} == {"alpha"}
        symbols = editor.ask(
            "textDocument/documentSymbol", {"textDocument": {"uri": uri}}
        )
        assert "packet" in {symbol["name"] for symbol in symbols}
    finally:
        editor.close()
    # One line says that the engine serves no MCP tools; nothing else misses the extra.
    log = editor.log.read_text()
    missing = [line for line in log.splitlines() if "No module named" in line]
    assert ["MCP sidecar not available" in line for line in missing] == [True], log
    assert "Traceback" not in log, log
