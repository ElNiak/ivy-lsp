"""Calls whose whole output is kept: the runs behind them, their caller and a host.

``tests/conftest.py`` names this module in ``pytest_plugins``, so every test file sees
its fixture, ``output_caller``.
"""

from __future__ import annotations

import copy
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mcp.types import RequestParams

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability.session import (
    pin_session_id,
    reset_session_logger,
    reset_session_pin,
)
from ivy_lsp.mcp import client as sidecar_client

#: A checker output of 120 lines, well over a 2000-character cut.
LONG_OUTPUT = "\n".join(
    f"    bgp_t.ivy: line {n}: assertion {n:04d} ... PASS" for n in range(120)
)

HOST_PORT = 19847
CALLER_SESSION = "caller-session"


@pytest.fixture
def output_caller(monkeypatch, tmp_path):
    """A session whose Session folder is under *tmp_path*, and no sidecar."""
    for name in list(os.environ):
        if name.startswith(("IVY_LSP_FULL_OUTPUT_", "IVY_LSP_SIDECAR_")) or name in (
            "IVY_LSP_MAX_RAW_OUTPUT_LENGTH",
            "IVY_WORKSPACE_ROOT",
            "IVY_SESSION_ID",
        ):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    monkeypatch.setenv("IVY_LSP_FULL_OUTPUT_MAX_FILE_BYTES", "1000000")
    monkeypatch.setenv("IVY_LSP_FULL_OUTPUT_TOTAL_BYTES", "10000000")
    old_port = sidecar_client.get_sidecar_port()
    old_route = sidecar_client.get_sidecar_route()
    sidecar_client.set_sidecar_port(None)
    sidecar_client.set_sidecar_route(None)
    # The host on HOST_PORT holds no workspace, as the caller does: a call is sent.
    sidecar_client.set_sidecar_host_selection(HOST_PORT, {"group": None, "layers": []})
    reset_config()
    reset_session_logger()
    reset_session_pin()
    pin_session_id(CALLER_SESSION)
    yield tmp_path
    sidecar_client.set_sidecar_route(old_route)
    sidecar_client.set_sidecar_port(old_port)
    sidecar_client.set_sidecar_host_selection(None, None)
    reset_config()
    reset_session_logger()
    reset_session_pin()


def run_with_output(raw: str) -> dict:
    """A clean check's result, its fields parsed from *raw* as a run parses them.

    Args:
        raw: The checker's whole output.

    Returns:
        The result ``IvyRunner.check`` returns.
    """
    from ivy_lsp.infra.utils.ivy_output import (
        extract_error_summary,
        parse_check_results,
        parse_ivy_output,
    )

    diagnostics = parse_ivy_output(raw)
    check_results = parse_check_results(raw)
    return {
        "success": True,
        "diagnostics": diagnostics,
        "diagnostic_count": len(diagnostics),
        "error_summary": extract_error_summary(raw, diagnostics, check_results),
        "check_results": check_results,
        "raw_output": raw,
        "duration_seconds": 0.1,
        "timed_out": False,
        "cannot_run": False,
    }


def copies_of(run: dict) -> AsyncMock:
    """A stub that answers its own copy of *run* at each call.

    Args:
        run: A run's result.

    Returns:
        The stub.
    """

    async def _one(**kwargs):
        return copy.deepcopy(run)

    return AsyncMock(side_effect=_one)


def hold_host() -> None:
    """Route calls to a sidecar of this session, on ``HOST_PORT``, with a session."""
    sidecar_client.set_sidecar_route((HOST_PORT, sidecar_client.ROUTE_OWN))
    sidecar_client.set_sidecar_host_session(HOST_PORT, "host-session")


def call_context(meta: dict | None, *, over_http: bool) -> SimpleNamespace:
    """An ``mcp_ctx`` for a call that carries *meta*.

    Args:
        meta: The request's ``_meta``; None sends none.
        over_http: Whether the call arrived over HTTP, or on stdio.

    Returns:
        The context.
    """
    params = None if meta is None else RequestParams.Meta.model_validate(meta)
    request = object() if over_http else None
    return SimpleNamespace(
        request_context=SimpleNamespace(meta=params, request=request),
        report_progress=AsyncMock(),
    )
