"""The sidecar ``/health`` body tells the truth, and the delegator reads it.

Engine Landing 33, slice D: the body carries the model-status exception, the
real registered-tool count and this process's tool budgets; the failing read
logs on change only (61 R4); ``validate_sidecar_workspace`` warns on a budget
skew (33 P2) and on a reported model error (39 #13).
"""

from __future__ import annotations

import json
import logging
import os

import pytest

from ivy_lsp.infra.config import get_config, reset_config
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.sidecar import _health_middleware_factory

pytestmark = pytest.mark.unit

_SIDECAR_LOGGER = "ivy_lsp.mcp.sidecar"
_CLIENT_LOGGER = "ivy_lsp.mcp.client"
_ENV_PREFIXES = ("IVY_LSP_TOOL_TIMEOUT_", "IVY_LSP_SIDECAR_")
_ENV_NAMES = ("IVY_LSP_DELEGATION_MARGIN", "IVY_WORKSPACE_ROOT")


@pytest.fixture(autouse=True)
def cfg_root(monkeypatch, tmp_path):
    """No config file and no budget env, so budgets are the defaults."""
    for name in list(os.environ):
        if name.startswith(_ENV_PREFIXES) or name in _ENV_NAMES:
            monkeypatch.delenv(name, raising=False)
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(root))
    monkeypatch.chdir(tmp_path)
    reset_config()
    yield root
    reset_config()


class _Ctx:
    root = "/tmp/honest-health"

    def __init__(self, *outcomes):
        self._outcomes = list(outcomes)

    def get_model_status(self):
        outcome = (
            self._outcomes.pop(0) if len(self._outcomes) > 1 else self._outcomes[0]
        )
        if isinstance(outcome, Exception):
            raise outcome
        return {"state": outcome}


async def _poll(handler) -> dict:
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        sent.append(message)

    await handler({"type": "http", "path": "/health"}, receive, send)
    return json.loads(sent[-1]["body"])


def _app_with(n: int):
    from mcp.server.fastmcp import FastMCP

    app = FastMCP("t")
    for i in range(n):
        app.tool(name=f"tool_{i}")(lambda: "x")
    return app


# 1. The message -----------------------------------------------------------


async def test_the_body_carries_the_model_status_exception():
    handler = _health_middleware_factory(_Ctx(RuntimeError("boom")), 0.0)
    body = await _poll(handler)
    assert body["model_status"] == "error"
    assert body["model_error"] == "RuntimeError: boom"


async def test_a_healthy_ctx_carries_no_error():
    handler = _health_middleware_factory(_Ctx("ready"), 0.0)
    body = await _poll(handler)
    assert body["model_status"] == "ready"
    assert body.get("model_error") is None


# 2. The real count --------------------------------------------------------


async def test_tools_registered_counts_the_served_app():
    handler = _health_middleware_factory(_Ctx("ready"), 0.0, mcp_app=_app_with(3))
    assert (await _poll(handler))["tools_registered"] == 3


async def test_tools_registered_matches_the_production_app():
    from ivy_lsp.mcp.context import ToolContext
    from ivy_lsp.mcp.server import create_mcp_app

    app = create_mcp_app(ToolContext(root="/tmp/honest-health", executor=None))
    expected = len(await app.list_tools())
    handler = _health_middleware_factory(_Ctx("ready"), 0.0, mcp_app=app)
    assert (await _poll(handler))["tools_registered"] == expected


# 3. R4 levels -------------------------------------------------------------


async def test_a_failing_read_logs_on_change_only(caplog):
    a1, a2 = RuntimeError("A"), RuntimeError("A")
    handler = _health_middleware_factory(
        _Ctx(a1, a2, ValueError("B"), "ready", "ready"), 0.0
    )
    caplog.set_level(logging.DEBUG, logger=_SIDECAR_LOGGER)
    for _ in range(5):
        await _poll(handler)
    records = [r for r in caplog.records if r.name == _SIDECAR_LOGGER]
    assert [r.levelno for r in records] == [
        logging.WARNING,
        logging.DEBUG,
        logging.WARNING,
        logging.INFO,
    ]
    assert records[0].exc_info and records[2].exc_info
    # nothing above DEBUG once healthy
    caplog.clear()
    await _poll(handler)
    assert [r for r in caplog.records if r.levelno > logging.DEBUG] == []


# 4. P2, the body ----------------------------------------------------------


async def test_the_body_carries_this_processs_budgets(monkeypatch):
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
    reset_config()
    cfg = get_config()
    body = await _poll(_health_middleware_factory(_Ctx("ready"), 0.0))
    budgets = body["budgets"]
    assert budgets["tool_timeout_scale"] == cfg.tool_timeout_scale == 2.0
    assert budgets["delegation_margin"] == cfg.delegation_margin
    assert budgets["effective_tool_timeouts"] == cfg.effective_tool_timeouts()
    assert budgets["effective_tool_timeouts"]["ivy_verify"] == 1800


# 5/6. The reader ----------------------------------------------------------


def _serve_body(monkeypatch, body):
    async def fake(port):
        return body

    monkeypatch.setattr(sidecar_client, "_fetch_health", fake)


def _own_body(**extra) -> dict:
    cfg = get_config()
    body = {
        "workspace_root": "/ws",
        "budgets": {
            "tool_timeout_scale": cfg.tool_timeout_scale,
            "delegation_margin": cfg.delegation_margin,
            "effective_tool_timeouts": cfg.effective_tool_timeouts(),
        },
    }
    body.update(extra)
    return body


def _client_records(caplog):
    return [r for r in caplog.records if r.name == _CLIENT_LOGGER]


async def test_a_skewed_body_warns_once_naming_each_value(monkeypatch, caplog):
    body = _own_body()
    body["budgets"]["tool_timeout_scale"] = 3.0
    body["budgets"]["effective_tool_timeouts"] = {
        **body["budgets"]["effective_tool_timeouts"],
        "ivy_verify": 5400.0,
    }
    _serve_body(monkeypatch, body)
    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    assert await sidecar_client.validate_sidecar_workspace(1, "/ws") is True
    warnings = [r for r in _client_records(caplog) if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    text = warnings[0].getMessage()
    assert "tool_timeout_scale" in text and "ivy_verify" in text
    assert "3.0" in text and "5400" in text
    assert "delegation_margin" not in text


async def test_an_equal_body_logs_no_warning(monkeypatch, caplog):
    _serve_body(monkeypatch, _own_body())
    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    assert await sidecar_client.validate_sidecar_workspace(1, "/ws") is True
    assert [r for r in _client_records(caplog) if r.levelno >= logging.WARNING] == []


async def test_a_body_without_budgets_warns_as_a_skew(monkeypatch, caplog):
    _serve_body(monkeypatch, {"workspace_root": "/ws"})
    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    # The missing object does not reject the sidecar; it is reported like a skew.
    assert await sidecar_client.validate_sidecar_workspace(4242, "/ws") is True
    records = _client_records(caplog)
    warnings = [r for r in records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "budgets" in warnings[0].getMessage()
    assert "4242" in warnings[0].getMessage()
    assert [r for r in records if r.levelno == logging.DEBUG] == []


async def test_the_result_still_follows_workspace_root(monkeypatch, caplog):
    body = _own_body(model_status="error", model_error="RuntimeError: boom")
    body["budgets"]["tool_timeout_scale"] = 9.0
    _serve_body(monkeypatch, body)
    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    # A sidecar for another workspace is rejected, and never warned about: the
    # monitor re-polls it every few seconds.
    assert await sidecar_client.validate_sidecar_workspace(1, "/other") is False
    assert [r for r in _client_records(caplog) if r.levelno >= logging.WARNING] == []
    # The same body for our own workspace still warns (model error and skew).
    assert await sidecar_client.validate_sidecar_workspace(1, "/ws") is True
    assert [r for r in _client_records(caplog) if r.levelno == logging.WARNING]


async def test_a_reported_model_error_warns_with_the_message(monkeypatch, caplog):
    _serve_body(
        monkeypatch,
        _own_body(model_status="error", model_error="RuntimeError: boom"),
    )
    caplog.set_level(logging.DEBUG, logger=_CLIENT_LOGGER)
    assert await sidecar_client.validate_sidecar_workspace(4242, "/ws") is True
    warnings = [r for r in _client_records(caplog) if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "RuntimeError: boom" in warnings[0].getMessage()
    assert "4242" in warnings[0].getMessage()


# 7. The silent-handler guard ---------------------------------------------


def test_sidecar_has_no_silent_broad_handler():
    from _silent_handlers import find_silent_broad_handlers

    import ivy_lsp

    path = os.path.join(os.path.dirname(ivy_lsp.__file__), "mcp", "sidecar.py")
    assert find_silent_broad_handlers(path) == []
