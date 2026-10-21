"""Tests for the sidecar client — connection, validation, delegation."""

import asyncio
import json
import os
from unittest.mock import AsyncMock, patch

import pytest


def test_read_port_file_returns_port(tmp_path):
    from ivy_lsp.mcp.client import read_port_file

    port_file = tmp_path / "ivy-mcp-abc123.port"
    port_file.write_text("19847")
    assert read_port_file(str(tmp_path), "abc123") == 19847


def test_read_port_file_returns_none_when_missing(tmp_path):
    from ivy_lsp.mcp.client import read_port_file

    assert read_port_file(str(tmp_path), "abc123") is None


def test_read_port_file_returns_none_when_corrupt(tmp_path):
    from ivy_lsp.mcp.client import read_port_file

    port_file = tmp_path / "ivy-mcp-abc123.port"
    port_file.write_text("not-a-number")
    assert read_port_file(str(tmp_path), "abc123") is None


def test_workspace_hash_is_stable():
    from ivy_lsp.infra.observability.session import workspace_hash

    h1 = workspace_hash("/some/path")
    h2 = workspace_hash("/some/path")
    assert h1 == h2
    assert len(h1) == 12


def test_workspace_hash_differs_for_different_paths():
    from ivy_lsp.infra.observability.session import workspace_hash

    assert workspace_hash("/path/a") != workspace_hash("/path/b")


async def test_validate_workspace_rejects_mismatch():
    from ivy_lsp.mcp.client import validate_sidecar_workspace

    with patch("ivy_lsp.mcp.client._fetch_health") as mock_fetch:
        mock_fetch.return_value = {"workspace_root": "/other/workspace"}
        result = await validate_sidecar_workspace(19847, "/my/workspace")
        assert result is False


async def test_validate_workspace_accepts_match():
    from ivy_lsp.mcp.client import validate_sidecar_workspace

    with patch("ivy_lsp.mcp.client._fetch_health") as mock_fetch:
        mock_fetch.return_value = {"workspace_root": "/my/workspace"}
        result = await validate_sidecar_workspace(19847, "/my/workspace")
        assert result is True


async def test_validate_workspace_handles_unreachable():
    from ivy_lsp.mcp.client import validate_sidecar_workspace

    with patch("ivy_lsp.mcp.client._fetch_health") as mock_fetch:
        mock_fetch.return_value = None
        result = await validate_sidecar_workspace(19847, "/my/workspace")
        assert result is False


def test_get_set_sidecar_client():
    from ivy_lsp.mcp.client import get_sidecar_client, set_sidecar_client

    # Initially None
    set_sidecar_client(None)
    assert get_sidecar_client() is None

    # Set to a sentinel object
    sentinel = object()
    set_sidecar_client(sentinel)
    assert get_sidecar_client() is sentinel

    # Clean up
    set_sidecar_client(None)


def test_workspace_hash_matches_sidecar_algorithm():
    """Ensure workspace_hash matches _workspace_hash in mcp_sidecar.py."""
    import hashlib

    from ivy_lsp.infra.observability.session import workspace_hash

    path = "/some/workspace/root"
    expected = hashlib.sha256(path.encode()).hexdigest()[:12]
    assert workspace_hash(path) == expected


async def test_validate_workspace_handles_missing_workspace_root():
    from ivy_lsp.mcp.client import validate_sidecar_workspace

    with patch("ivy_lsp.mcp.client._fetch_health") as mock_fetch:
        mock_fetch.return_value = {"status": "ok"}  # no workspace_root key
        result = await validate_sidecar_workspace(19847, "/my/workspace")
        assert result is False


def test_read_port_file_returns_none_when_ws_hash_is_none():
    from ivy_lsp.mcp.client import read_port_file

    assert read_port_file("/tmp") is None


# ---------------------------------------------------------------------------
# Whose sidecar: the owner check and the held route
# ---------------------------------------------------------------------------


async def test_validate_with_an_owner_accepts_the_sidecar_that_serves_it():
    from ivy_lsp.mcp.client import validate_sidecar_workspace

    with patch("ivy_lsp.mcp.client._fetch_health") as mock_fetch:
        mock_fetch.return_value = {
            "workspace_root": "/my/workspace",
            "claude_code_pid": 4242,
        }
        assert await validate_sidecar_workspace(19847, "/my/workspace", 4242) is True


@pytest.mark.parametrize(
    "body",
    [
        {"workspace_root": "/my/workspace", "claude_code_pid": 5151},
        {"workspace_root": "/my/workspace", "claude_code_pid": None},
        {"workspace_root": "/my/workspace"},
    ],
    ids=["another-owner", "no-owner", "a-body-without-the-field"],
)
async def test_validate_with_an_owner_rejects_any_other_sidecar(body):
    """The root alone would accept a peer's host as the session's own."""
    from ivy_lsp.mcp.client import validate_sidecar_workspace

    with patch("ivy_lsp.mcp.client._fetch_health") as mock_fetch:
        mock_fetch.return_value = body
        assert await validate_sidecar_workspace(19847, "/my/workspace", 4242) is False
        # Without an owner the same sidecar still qualifies by its root.
        assert await validate_sidecar_workspace(19847, "/my/workspace") is True


async def test_a_quiet_validation_decides_the_same_and_warns_of_nothing(caplog):
    import logging

    from ivy_lsp.mcp.client import validate_sidecar_workspace

    body = {
        "workspace_root": "/my/workspace",
        "model_status": "error",
        "model_error": "RuntimeError: boom",
        "budgets": {"tool_timeout_scale": 99.0},
    }
    caplog.set_level(logging.DEBUG, logger="ivy_lsp.mcp.client")
    with patch("ivy_lsp.mcp.client._fetch_health") as mock_fetch:
        mock_fetch.return_value = body
        assert await validate_sidecar_workspace(1, "/my/workspace", quiet=True) is True
        quiet_warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert await validate_sidecar_workspace(1, "/my/workspace") is True
        loud_warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]

    assert quiet_warnings == []
    assert len(loud_warnings) == 2  # the model error and the budget skew


@pytest.fixture
def clean_route():
    from ivy_lsp.mcp import client

    old_route = client.get_sidecar_route()
    client.set_sidecar_route(None)
    yield client
    client.set_sidecar_route(old_route)


def test_the_route_is_the_port_and_its_rule(clean_route):
    client = clean_route

    client.set_sidecar_route((19847, client.ROUTE_OWN))

    assert client.get_sidecar_route() == (19847, client.ROUTE_OWN)
    assert client.get_sidecar_port() == 19847
    assert client.sidecar_route_rule(19847) == client.ROUTE_OWN


def test_no_route_is_no_port_and_no_rule(clean_route):
    client = clean_route

    assert client.get_sidecar_route() is None
    assert client.get_sidecar_port() is None
    assert client.sidecar_route_rule(19847) is None


def test_a_rule_is_answered_only_for_the_held_port(clean_route):
    """A caller that read the port before the monitor replaced the route."""
    client = clean_route
    client.set_sidecar_route((19848, client.ROUTE_OWN))

    assert client.sidecar_route_rule(19847) is None


def test_a_port_set_without_a_rule_is_held_as_the_workspace_slots(clean_route):
    client = clean_route

    client.set_sidecar_port(19847)
    assert client.get_sidecar_route() == (19847, client.ROUTE_SLOT)

    client.set_sidecar_port(None)
    assert client.get_sidecar_route() is None


# ---------------------------------------------------------------------------
# The engine code a host's /health reports, kept with its port
# ---------------------------------------------------------------------------

_ENGINE = {"told": True, "mode": "pinned", "commit": "0" * 40, "uncommitted": 0}


@pytest.fixture
def clean_host_engine():
    from ivy_lsp.mcp import client

    client.set_sidecar_host_engine(None, {})
    yield client
    client.set_sidecar_host_engine(None, {})


def test_a_hosts_engine_report_is_kept_with_its_port(clean_host_engine):
    client = clean_host_engine

    client.set_sidecar_host_engine(19847, {"status": "ok", "engine": _ENGINE})

    assert client.sidecar_host_engine(19847) == client.HostEngine(True, _ENGINE)


def test_a_host_not_told_its_engine_is_a_readable_report(clean_host_engine):
    client = clean_host_engine

    client.set_sidecar_host_engine(19847, {"engine": {"told": False}})

    assert client.sidecar_host_engine(19847) == client.HostEngine(True, {"told": False})


def test_a_health_without_the_field_is_not_reported(clean_host_engine):
    client = clean_host_engine

    client.set_sidecar_host_engine(19847, {"status": "ok", "session_id": "s"})

    assert client.sidecar_host_engine(19847) == client.HostEngine(False, None)


@pytest.mark.parametrize(
    "engine",
    [None, "pinned", ["told"], {}, {"told": "yes"}, {"told": 1}, {"mode": "pinned"}],
)
def test_an_unreadable_report_is_reported_with_no_engine(clean_host_engine, engine):
    client = clean_host_engine

    client.set_sidecar_host_engine(19847, {"engine": engine})

    assert client.sidecar_host_engine(19847) == client.HostEngine(True, None)


def test_a_hosts_engine_is_answered_only_for_its_port(clean_host_engine):
    client = clean_host_engine

    client.set_sidecar_host_engine(19847, {"engine": _ENGINE})

    assert client.sidecar_host_engine(19848) is None


def test_no_record_is_no_engine(clean_host_engine):
    assert clean_host_engine.sidecar_host_engine(19847) is None


def test_a_none_port_forgets_the_record(clean_host_engine):
    client = clean_host_engine
    client.set_sidecar_host_engine(19847, {"engine": _ENGINE})

    client.set_sidecar_host_engine(None, {"engine": _ENGINE})

    assert client.sidecar_host_engine(19847) is None
