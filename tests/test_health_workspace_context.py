"""Engine Landing ticket 06: health reports ``workspace_context``; silent handlers warn.

Map #9 ticket 27 ruling 2 and Engine Landing ticket 44 ruling 1: the three
``WorkspaceContext.load`` sites (sidecar, ``_return_app``, standalone prewarm) log at
WARNING with the exception and record the failure on ``ToolContext``;
``ivy_status(mode="health")`` reports ``loaded`` / ``unavailable (<ExcType>: <msg>)`` /
``unavailable (not loaded)`` at top-level ``workspace_context``. ``format_tool_result``'s two
fallbacks log at WARNING before falling back. Ticket 16 ruling 1 pins that no silent broad
handler remains in the six touched files.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from unittest.mock import MagicMock

import pytest
from _silent_handlers import find_silent_broad_handlers

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState, create_mcp_app
from ivy_lsp.mcp.tools import formatters
from ivy_lsp.mcp.tools.formatters import format_tool_result
from ivy_lsp.mcp.tools.formatters.visualization import _format_ivy_health_check
from tests.helpers.mcp_helpers import extract_text

pytestmark = pytest.mark.unit

_LOAD = "ivy_lsp.core.workspace.context.WorkspaceContext.load"


def _boom(*_args, **_kwargs):
    raise RuntimeError("boom")


async def _health(app) -> dict:
    result = await app.call_tool("ivy_status", {"mode": "health"})
    return json.loads(extract_text(result))


def _assert_warned_with_runtime_error(caplog) -> None:
    hits = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING
        and r.exc_info is not None
        and isinstance(r.exc_info[1], RuntimeError)
        and str(r.exc_info[1]) == "boom"
    ]
    assert hits, [(r.levelname, r.getMessage()) for r in caplog.records]


def _sidecar_ctx(tmp_path) -> ToolContext:
    server = MagicMock()
    server._workspace_context = None
    server._indexer._workspace_root = str(tmp_path)
    return ToolContext.from_lsp_server(server)


class TestLoadFailureIsWarnedAndReported:
    async def test_sidecar(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr(_LOAD, _boom)
        with caplog.at_level(logging.WARNING):
            ctx = _sidecar_ctx(tmp_path)
        _assert_warned_with_runtime_error(caplog)
        health = await _health(create_mcp_app(ctx))
        assert health["workspace_context"] == "unavailable (RuntimeError: boom)"

    async def test_return_app(self, tmp_path, monkeypatch, caplog):
        from ivy_lsp.mcp.startup import start_mcp

        monkeypatch.setattr(_LOAD, _boom)
        with caplog.at_level(logging.WARNING):
            app = start_mcp(workspace_root=str(tmp_path), _return_app=True)
        _assert_warned_with_runtime_error(caplog)
        health = await _health(app)
        assert health["workspace_context"] == "unavailable (RuntimeError: boom)"

    async def test_standalone_prewarm(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr(_LOAD, _boom)
        monkeypatch.setenv("IVY_LSP_PREWARM_MODEL", "0")
        monkeypatch.setenv("IVY_LSP_PREWARM_GRAPH", "0")
        reset_config()
        state = McpServerState(root=str(tmp_path))
        ctx = ToolContext(
            root=str(tmp_path), staging_dir=None, executor=None, base_path=None
        )
        try:
            with caplog.at_level(logging.WARNING, logger="ivy_lsp.mcp.server"):
                state.prewarm(tool_context=ctx)
                for thread in threading.enumerate():
                    if thread.name == "mcp-prewarm":
                        thread.join(timeout=120)
                        assert not thread.is_alive()
            _assert_warned_with_runtime_error(caplog)
            health = await _health(create_mcp_app(ctx))
            assert health["workspace_context"] == "unavailable (RuntimeError: boom)"
        finally:
            state._tool_executor.shutdown(wait=False)
            reset_config()


async def test_loaded_workspace_context_reports_loaded(tmp_path):
    ctx = _sidecar_ctx(
        tmp_path
    )  # unpatched load over a tmp workspace with no .ivy-index/
    assert ctx.workspace_context is not None
    health = await _health(create_mcp_app(ctx))
    assert health["workspace_context"] == "loaded"


async def test_never_loaded_reports_not_loaded(tmp_path):
    ctx = ToolContext(
        root=str(tmp_path), staging_dir=None, executor=None, base_path=None
    )
    assert ctx.workspace_context is None
    health = await _health(create_mcp_app(ctx))
    assert health["workspace_context"] == "unavailable (not loaded)"


class TestFormatToolResultFallbacks:
    def test_per_tool_formatter_failure_warns_and_falls_back_to_generic(
        self, monkeypatch, caplog
    ):
        def exploding_formatter(data):
            raise ValueError("kaput")

        monkeypatch.setitem(formatters._FORMATTERS, "fake_tool", exploding_formatter)
        data = {"a": 1}
        with caplog.at_level(logging.WARNING, logger="ivy_lsp.mcp.tools.formatters"):
            text = format_tool_result("fake_tool", data)
        assert text == formatters._format_generic(data)
        msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any(
            "exploding_formatter" in m and "fake_tool" in m and "ValueError: kaput" in m
            for m in msgs
        ), msgs

    def test_generic_failure_warns_and_falls_back_to_json_block(
        self, monkeypatch, caplog
    ):
        def exploding_formatter(data):
            raise ValueError("kaput")

        def exploding_generic(data):
            raise KeyError("generic-kaput")

        monkeypatch.setitem(formatters._FORMATTERS, "fake_tool", exploding_formatter)
        monkeypatch.setattr(formatters, "_format_generic", exploding_generic)
        data = {"a": 1}
        with caplog.at_level(logging.WARNING, logger="ivy_lsp.mcp.tools.formatters"):
            text = format_tool_result("fake_tool", data)
        assert text == formatters._code_block(json.dumps(data, indent=2), "json")
        msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any(
            "exploding_generic" in m and "generic-kaput" in m for m in msgs
        ), msgs


def test_rendered_health_text_shows_workspace_context():
    text = _format_ivy_health_check(
        {
            "server": {"workspace": "/w"},
            "model_status": {"state": "ready"},
            "workspace_context": "unavailable (RuntimeError: boom)",
        }
    )
    assert "Workspace context" in text
    assert "unavailable (RuntimeError: boom)" in text


class TestNoSilentBroadHandlers:
    """Ticket 16 ruling 1: no silent broad ``except`` in a file ticket 06 touches."""

    @pytest.mark.parametrize(
        "relpath",
        [
            ("mcp", "context.py"),
            ("mcp", "startup.py"),
            ("mcp", "server.py"),
            ("mcp", "tools", "analysis.py"),
            ("mcp", "tools", "formatters", "__init__.py"),
            ("mcp", "tools", "formatters", "visualization.py"),
        ],
        ids=[
            "context.py",
            "startup.py",
            "server.py",
            "analysis.py",
            "formatters/__init__.py",
            "formatters/visualization.py",
        ],
    )
    def test_file_has_no_silent_broad_handlers(self, relpath):
        path = os.path.join(os.path.dirname(__file__), "..", "ivy_lsp", *relpath)
        assert find_silent_broad_handlers(path) == []
