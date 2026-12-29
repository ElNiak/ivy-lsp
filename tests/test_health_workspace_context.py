"""Engine Landing ticket 06: health reports ``workspace_context``; silent handlers warn.

Map #9 ticket 27 ruling 2 and Engine Landing ticket 44 ruling 1: the three
``WorkspaceContext.load`` sites (sidecar, ``_return_app``, standalone prewarm) log at
WARNING with the exception and record the failure on ``ToolContext``;
``ivy_status(mode="health")`` reports ``loaded`` / ``unavailable (<ExcType>: <msg>)`` /
``unavailable (not loaded)`` at top-level ``workspace_context``. ``format_tool_body``'s
two fallbacks log at WARNING before falling back.
"""

from __future__ import annotations

import json
import logging
import threading
from unittest.mock import MagicMock

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState, create_mcp_app
from ivy_lsp.mcp.tools.formatters import format_tool_body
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
    server.workspace_context = None
    server.indexer.workspace_root = str(tmp_path)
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
        ctx = ToolContext(root=str(tmp_path), staging_dir=None)
        try:
            with caplog.at_level(logging.WARNING, logger="ivy_lsp.mcp.server"):
                # With both options off the start defers the load; the first call
                # that needs the stored indexes starts it.
                state.prewarm(tool_context=ctx)
                assert state.start_load_if_deferred()
                for thread in threading.enumerate():
                    if thread.name in ("mcp-prewarm", "mcp-first-use-load"):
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


def test_the_sidecar_takes_the_context_its_server_holds(tmp_path):
    """It loads one of its own from disk only when the server has none."""
    held = object()
    server = MagicMock()
    server.workspace_context = held
    server.indexer.workspace_root = str(tmp_path)
    assert ToolContext.from_lsp_server(server).workspace_context is held


async def test_the_sidecar_reports_its_servers_incremental_analysis(tmp_path):
    ctx = _sidecar_ctx(tmp_path)
    stats = {"incremental_t1t2": True, "files_reanalyzed": 2}
    ctx._lsp_server_ref.incremental_stats = stats
    result = await create_mcp_app(ctx).call_tool("ivy_status", {"mode": "capabilities"})
    assert json.loads(extract_text(result))["incremental_analysis"] == stats


async def test_never_loaded_reports_not_loaded(tmp_path):
    ctx = ToolContext(root=str(tmp_path), staging_dir=None)
    assert ctx.workspace_context is None
    health = await _health(create_mcp_app(ctx))
    assert health["workspace_context"] == "unavailable (not loaded)"


_FORMATTERS_LOGGER = "ivy_lsp.mcp.tools.formatters"


def _warnings_of(caplog) -> list[str]:
    """The warnings of the formatters' logger: a leftover thread may use another."""
    warnings = (r for r in caplog.records if r.levelno == logging.WARNING)
    return [r.getMessage() for r in warnings if r.name == _FORMATTERS_LOGGER]


class TestFormatToolResultFallbacks:
    #: ``ivy_rfc``'s own formatter reads the requirements as a list.
    _BREAKS_ITS_FORMATTER = {"a": 1, "model_information": {"requirements": 5}}
    #: The generic formatter reads two counts out of this field.
    _BREAKS_THE_GENERIC_ONE = {"deep_index_ended_early": 5}

    def test_per_tool_formatter_failure_warns_and_falls_back_to_generic(self, caplog):
        data = self._BREAKS_ITS_FORMATTER
        generic = format_tool_body("a_tool_without_a_formatter", data)
        with caplog.at_level(logging.WARNING, logger=_FORMATTERS_LOGGER):
            text = format_tool_body("ivy_rfc", data)
        assert text == generic
        assert text.startswith("**a**: 1\n")
        (msg,) = _warnings_of(caplog)
        assert "failed for tool ivy_rfc (TypeError: " in msg
        assert "falling back to the generic formatter" in msg

    def test_generic_failure_warns_and_falls_back_to_json_block(self, caplog):
        data = {**self._BREAKS_ITS_FORMATTER, **self._BREAKS_THE_GENERIC_ONE}
        with caplog.at_level(logging.WARNING, logger=_FORMATTERS_LOGGER):
            text = format_tool_body("ivy_rfc", data)
        assert text == "```json\n" + json.dumps(data, indent=2) + "\n```"
        _own, generic = _warnings_of(caplog)
        assert "failed for tool ivy_rfc (TypeError: " in generic
        assert "falling back to a JSON code block" in generic


def test_rendered_health_text_shows_workspace_context():
    text = format_tool_body(
        "ivy_status",
        {
            "mode": "health",
            "server": {"workspace": "/w"},
            "model_status": {"state": "ready"},
            "workspace_context": "unavailable (RuntimeError: boom)",
        },
    )
    assert "Workspace context" in text
    assert "unavailable (RuntimeError: boom)" in text
