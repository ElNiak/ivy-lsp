"""An installed mcp the engine cannot use is told apart from a missing one.

mcp 2 removed ``mcp.server.fastmcp``, and its release ships a stub that raises
``ModuleNotFoundError`` with that module's name. The check reads the error's ``name``:
``mcp`` when the package is absent, a name under ``mcp.`` when the installed release
lacks its own module. Any other failure passes on exactly as the import raised it.

An installed release that lacks the module is faked the way CPython documents:
``sys.modules[name] = None`` makes the next import of ``name`` raise
``ModuleNotFoundError`` with that ``name``. An absent mcp is faked by a finder that
finds no module under ``mcp``, because ``sys.modules["mcp"] = None`` fails the import on
``mcp.server`` instead, as a broken install would, unless an earlier test imported it.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import sys
import types
import uuid
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version

import pytest

from ivy_lsp.mcp import sdk_requirement
from ivy_lsp.mcp.sdk_requirement import UnusableMcpError, require_mcp_sdk

pytestmark = pytest.mark.unit

FASTMCP = "mcp.server.fastmcp"
OTHER = "pydantic_settings"
UNUSABLE_TEXT = (
    "MCP mode cannot use the installed 'mcp' 2.3.0: ivy-lsp needs mcp>=1.26.0,<2. "
    "Install with: pip install 'ivy-lsp[mcp]'"
)
MISSING_TEXT = (
    "MCP mode requires the 'mcp' package. Install with: pip install ivy-lsp[mcp]"
)


def _free_port() -> int:
    """A port the system picks, clear of the range live sidecars hold."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _FailsOnAnotherModule:
    """A finder that fails the SDK module's import on a dependency outside mcp."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == FASTMCP:
            raise ModuleNotFoundError(f"No module named '{OTHER}'", name=OTHER)
        return None


class _McpNotInstalled:
    """A finder that finds no module under ``mcp``, as when it is not installed."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mcp" or fullname.startswith("mcp."):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None


@pytest.fixture
def mcp_absent(monkeypatch):
    for name in [n for n in sys.modules if n == "mcp" or n.startswith("mcp.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_McpNotInstalled(), *sys.meta_path])


@pytest.fixture
def mcp_lacks_its_module(monkeypatch):
    """An installed mcp 2.3.0: its record names the version, the module is gone."""
    monkeypatch.setitem(sys.modules, FASTMCP, None)
    monkeypatch.setattr(sdk_requirement, "version", lambda _name: "2.3.0")


@pytest.fixture
def another_module_missing(monkeypatch):
    monkeypatch.delitem(sys.modules, FASTMCP, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_FailsOnAnotherModule(), *sys.meta_path])


class TestRequireMcpSdk:
    def test_an_installed_mcp_with_the_module_passes(self):
        assert require_mcp_sdk() is None

    def test_an_installed_mcp_without_the_module_is_unusable(
        self, mcp_lacks_its_module
    ):
        with pytest.raises(UnusableMcpError) as info:
            require_mcp_sdk()

        assert str(info.value) == UNUSABLE_TEXT
        assert info.value.installed_version == "2.3.0"
        assert isinstance(info.value, ImportError)
        cause = info.value.__cause__
        assert isinstance(cause, ModuleNotFoundError)
        assert cause.name == FASTMCP

    def test_a_missing_mcp_passes_its_import_error_on(self, mcp_absent):
        with pytest.raises(ImportError) as info:
            require_mcp_sdk()

        assert not isinstance(info.value, UnusableMcpError)
        assert info.value.name == "mcp"

    def test_another_missing_module_passes_its_import_error_on(
        self, another_module_missing
    ):
        with pytest.raises(ImportError) as info:
            require_mcp_sdk()

        assert not isinstance(info.value, UnusableMcpError)
        assert info.value.name == OTHER

    def test_an_mcp_with_no_package_record_passes_its_import_error_on(
        self, monkeypatch
    ):
        def _no_record(name):
            raise PackageNotFoundError(name)

        monkeypatch.setitem(sys.modules, FASTMCP, None)
        monkeypatch.setattr(sdk_requirement, "version", _no_record)

        with pytest.raises(ImportError) as info:
            require_mcp_sdk()

        assert not isinstance(info.value, UnusableMcpError)
        assert info.value.name == FASTMCP


class TestStandaloneStart:
    """``start_mcp`` checks the SDK before it touches the workspace."""

    @staticmethod
    def _start(tmp_path):
        from ivy_lsp.mcp.startup import start_mcp

        return start_mcp(workspace_root=str(tmp_path), _return_app=True)

    def test_a_missing_mcp_keeps_the_missing_package_text(self, mcp_absent, tmp_path):
        with pytest.raises(ImportError) as info:
            self._start(tmp_path)

        assert not isinstance(info.value, UnusableMcpError)
        assert str(info.value) == MISSING_TEXT

    def test_an_unusable_mcp_says_so(self, mcp_lacks_its_module, tmp_path):
        with pytest.raises(UnusableMcpError) as info:
            self._start(tmp_path)

        assert str(info.value) == UNUSABLE_TEXT

    def test_another_missing_module_is_named_as_it_is(
        self, another_module_missing, tmp_path
    ):
        with pytest.raises(ImportError) as info:
            self._start(tmp_path)

        assert not isinstance(info.value, UnusableMcpError)
        assert info.value.name == OTHER
        assert str(info.value) == f"No module named '{OTHER}'"


# The child runs the real entry point in MCP mode, with mcp not installed or with
# the named modules blocked.
_CHILD_SCRIPT = r"""
import json
import sys

cfg = json.loads(sys.argv[1])


class _McpNotInstalled:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mcp" or fullname.startswith("mcp."):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None


if cfg["mcp_absent"]:
    sys.meta_path.insert(0, _McpNotInstalled())
for name in cfg["blocked"]:
    sys.modules[name] = None
sys.argv = cfg["argv"]

import ivy_lsp.__main__ as entry

entry.main()
"""


def _ivy_lsp_root() -> str:
    """The checkout the test process imports ``ivy_lsp`` from."""
    import ivy_lsp

    return os.path.dirname(os.path.dirname(os.path.abspath(ivy_lsp.__file__)))


def _run_mcp_mode(tmp_path, *, mcp_absent=False, blocked=()):
    """Run ``python -m ivy_lsp --mcp`` in a child with mcp absent or modules blocked.

    Every path the child writes is under *tmp_path*, its session id is its own, and
    no variable of the session running the suite reaches it.

    Args:
        tmp_path: Directory for every file the child reads or writes.
        mcp_absent: Make every import under ``mcp`` fail as an absent package's does.
        blocked: Module names set to None in ``sys.modules`` before the import.

    Returns:
        The completed process.
    """
    workspace = tmp_path / "ws"
    workspace.mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE", "IVY"))
    }
    env.update(
        {
            "IVY_LSP_LOG_FILE": str(tmp_path / "ivy-lsp.log"),
            "IVY_LSP_RUNTIME_DIR": str(tmp_path / "run"),
            "IVY_OBSERVABILITY_DIR": str(tmp_path / "obs"),
            "IVY_WORKSPACE_ROOT": str(workspace),
            "IVY_SESSION_ID": f"mcp-sdk-test-{uuid.uuid4().hex}",
            "TMPDIR": str(tmp_path),
            "PYTHONPATH": os.pathsep.join(
                p for p in (_ivy_lsp_root(), env.get("PYTHONPATH")) if p
            ),
        }
    )
    cfg = {
        "mcp_absent": mcp_absent,
        "blocked": list(blocked),
        "argv": ["ivy_lsp", "--mcp", "--workspace", str(workspace)],
    }
    return subprocess.run(
        [sys.executable, "-c", _CHILD_SCRIPT, json.dumps(cfg)],
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )


class TestEntryPoint:
    def test_an_unusable_mcp_prints_its_text_once(self, tmp_path):
        proc = _run_mcp_mode(tmp_path, blocked=[FASTMCP])
        expected = UNUSABLE_TEXT.replace("2.3.0", installed_version("mcp"))

        assert proc.returncode == 1, proc.stderr[-2000:]
        assert proc.stderr.count("[MCP-FATAL]") == 1, proc.stderr[-2000:]
        assert f"[MCP-FATAL] {expected}\n" in proc.stderr
        assert "Missing dependency" not in proc.stderr
        assert proc.stderr.count("Install with:") == 1

    def test_a_missing_mcp_prints_the_missing_dependency_lines(self, tmp_path):
        proc = _run_mcp_mode(tmp_path, mcp_absent=True)

        assert proc.returncode == 1, proc.stderr[-2000:]
        assert (
            f"[MCP-FATAL] Missing dependency: {MISSING_TEXT}\n"
            "Install with: pip install ivy-lsp[mcp]\n"
        ) in proc.stderr


class TestSidecarStart:
    """A Language Server's sidecar says the same, and the server starts without it."""

    @pytest.fixture
    def sidecar_without_a_bind(self, monkeypatch):
        """``start_mcp_http_thread`` up to the server class, with no port bound."""
        import ivy_lsp.mcp.context as context_mod
        from ivy_lsp.mcp import sidecar

        monkeypatch.setattr(
            context_mod.ToolContext,
            "from_lsp_server",
            staticmethod(lambda _server: types.SimpleNamespace(root="/no-such-root")),
        )
        return sidecar

    def test_an_unusable_mcp_stops_the_sidecar_start_with_its_error(
        self, sidecar_without_a_bind, mcp_lacks_its_module
    ):
        with pytest.raises(UnusableMcpError) as info:
            sidecar_without_a_bind.start_mcp_http_thread(object())

        assert str(info.value) == UNUSABLE_TEXT

    def test_a_missing_mcp_stops_it_with_the_import_error(
        self, sidecar_without_a_bind, mcp_absent
    ):
        with pytest.raises(ImportError) as info:
            sidecar_without_a_bind.start_mcp_http_thread(object())

        assert not isinstance(info.value, UnusableMcpError)
        assert info.value.name == "mcp"

    @staticmethod
    def _server_lines(monkeypatch, caplog, error):
        """Start a server's sidecar whose start raises *error*; return its lines."""
        from ivy_lsp.lsp.server import IvyLanguageServer

        def _failing_start(lsp_server, port=0):
            raise error

        monkeypatch.setattr("ivy_lsp.mcp.sidecar.start_mcp_http_thread", _failing_start)
        caplog.set_level(logging.INFO, logger="ivy_lsp.lsp.server")
        server = IvyLanguageServer()

        server.start_mcp_sidecar()

        assert server.mcp_sidecar_port_file is None
        return [
            r.getMessage() for r in caplog.records if r.name == "ivy_lsp.lsp.server"
        ]

    def test_the_server_names_an_unusable_mcp(self, monkeypatch, caplog):
        lines = self._server_lines(monkeypatch, caplog, UnusableMcpError("2.3.0"))

        assert (
            f"MCP sidecar not available ({UNUSABLE_TEXT}) — "
            "MCP tools will not be served via HTTP"
        ) in lines
        assert not any("missing dependency" in line for line in lines)

    def test_the_server_keeps_its_line_for_a_missing_mcp(self, monkeypatch, caplog):
        error = ModuleNotFoundError("No module named 'mcp'", name="mcp")

        lines = self._server_lines(monkeypatch, caplog, error)

        assert (
            "MCP sidecar not available (missing dependency: No module named 'mcp') — "
            "MCP tools will not be served via HTTP"
        ) in lines

    @staticmethod
    def _fastmcp_without_streamable_http(sse_calls):
        """A FastMCP with ``sse_app()`` and no ``streamable_http_app()``."""

        class _SseOnly:
            def sse_app(self):
                sse_calls.append(True)
                return object()

        return _SseOnly()

    @staticmethod
    def _no_server(monkeypatch):
        """Make ``uvicorn.Config`` raise, so no serve can bind a port."""
        import uvicorn

        class _Configured(Exception):
            """Raised where a server would be configured."""

        def _config(*_args, **_kwargs):
            raise _Configured

        monkeypatch.setattr(uvicorn, "Config", _config)

    async def test_a_fastmcp_without_streamable_http_stops_the_serve(self, monkeypatch):
        from ivy_lsp.mcp import sidecar

        self._no_server(monkeypatch)
        sse_calls: list[bool] = []

        with pytest.raises(AttributeError, match="streamable_http_app"):
            await sidecar._serve_mcp_http(
                self._fastmcp_without_streamable_http(sse_calls), None, "/no-such-root"
            )

        assert sse_calls == []

    def test_the_start_reports_it_as_the_sidecar_crashing(self, monkeypatch, caplog):
        import ivy_lsp.mcp.context as context_mod
        import ivy_lsp.mcp.server as server_mod
        from ivy_lsp.mcp import sidecar

        self._no_server(monkeypatch)
        sse_calls: list[bool] = []
        monkeypatch.setattr(
            context_mod.ToolContext,
            "from_lsp_server",
            staticmethod(lambda _server: types.SimpleNamespace(root="/no-such-root")),
        )
        monkeypatch.setattr(
            server_mod,
            "create_mcp_app",
            lambda _ctx: self._fastmcp_without_streamable_http(sse_calls),
        )
        monkeypatch.setattr(sidecar, "_confirmed_claude_parent", lambda: None)
        written: list[int] = []
        monkeypatch.setattr(
            sidecar, "_write_port_file", lambda _root, port: written.append(port)
        )
        monkeypatch.setattr(sidecar, "_reap_session_slots", lambda _root, _keep: None)
        caplog.set_level(logging.ERROR, logger="ivy_lsp.mcp.sidecar")

        with pytest.raises(sidecar.SidecarNotServingError):
            sidecar.start_mcp_http_thread(object(), port=_free_port())

        [crash] = [
            r for r in caplog.records if r.getMessage() == "MCP HTTP sidecar crashed"
        ]
        assert crash.exc_info[0] is AttributeError
        assert sse_calls == []
        assert written == []
