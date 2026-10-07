"""Tests for the MCP sidecar /health endpoint."""

import json

import pytest


@pytest.mark.asyncio
async def test_health_response_includes_workspace_root():
    """The /health endpoint must return workspace_root for validation."""
    from ivy_lsp.mcp.sidecar import _health_middleware_factory

    class MockCtx:
        root = "/tmp/test-workspace"

        def get_model_status(self):
            return {"state": "ready"}

    middleware = _health_middleware_factory(MockCtx(), start_time=0.0)

    scope = {"type": "http", "path": "/health"}
    response_body = b""

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        nonlocal response_body
        if message["type"] == "http.response.body":
            response_body = message.get("body", b"")

    await middleware(scope, receive, send)

    body = json.loads(response_body)
    assert body["status"] == "ok"
    assert body["workspace_root"] == "/tmp/test-workspace"
    assert "uptime_seconds" in body


async def _health_body(**factory_kwargs):
    """The decoded body of one ``GET /health`` against a minimal context."""
    from ivy_lsp.mcp.sidecar import _health_middleware_factory

    class MockCtx:
        root = "/tmp/test-workspace"

        def get_model_status(self):
            return {"state": "ready"}

    middleware = _health_middleware_factory(MockCtx(), start_time=0.0, **factory_kwargs)
    sent = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        sent.append(message)

    await middleware({"type": "http", "path": "/health"}, receive, send)
    (body,) = [m["body"] for m in sent if m["type"] == "http.response.body"]
    return json.loads(body)


@pytest.mark.asyncio
async def test_health_names_the_claude_code_process_the_host_serves():
    """A delegator adopts a session slot's port only on this field."""
    body = await _health_body(owner_pid=4242)

    assert body["claude_code_pid"] == 4242


@pytest.mark.asyncio
async def test_health_owner_is_null_for_a_host_that_serves_none():
    body = await _health_body()

    assert "claude_code_pid" in body
    assert body["claude_code_pid"] is None


@pytest.mark.asyncio
async def test_health_keeps_every_field_a_reader_already_parses():
    """The body only grows: the owner is added beside the earlier fields."""
    body = await _health_body(owner_pid=4242)

    assert {
        "status",
        "uptime_seconds",
        "tools_registered",
        "model_status",
        "model_error",
        "workspace_root",
        "budgets",
    } <= set(body)
    assert body["workspace_root"] == "/tmp/test-workspace"
