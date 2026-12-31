"""Engine Landing 19, part 2: what a process does with its Ivy install record.

Part 1 (``tests/test_ivy_install_detection.py``) records which Ivy each process
imported. This module pins what the MCP surface does with that record:

- one gate in ``safe_tool``, driven by ``_TOOL_METADATA["install_gate"]``:
  ``"refuse"`` tools (ivy_verify, ivy_compile, ivy_iut_test, ivy_assumptions)
  return ERROR ``ivy_install_mismatch`` when ``ivy_install.refuse_on_mismatch``
  is on; with the flag off they run and carry a ``warnings`` entry, as the
  ``"warn"`` tool (ivy_model_info) does in both flag states;
- the gate sits after the sidecar-delegation branch, so a delegated call is
  gated by the sidecar's own record, never by the delegating process's;
- ``ivy_status(health).ivy_install`` reports the answering process's record;
- ivy_verify, ivy_compile and ivy_model_info gate on ``ivy.<module>`` being
  importable by this interpreter, not on a console script being on PATH;
- ``ivy_install_mismatch`` is an ERROR reason in both homes of the vocabulary.

No test relies on live detection: the worktree venv imports a frozen Ivy copy,
so every record here is constructed.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import sys
from unittest.mock import AsyncMock, patch

import pytest
from mcp.types import CallToolResult, TextContent

from ivy_lsp.core import environment as ivy_environment
from ivy_lsp.core.environment import IvyInstall
from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools import full_output, get_tool_metadata, safe_tool, verification
from ivy_lsp.mcp.tools.workflow_state import _EVENT_VALUE_ENUMS
from tests.helpers.ivy_install import record_install
from tests.helpers.leaving_ivy import payload
from tests.helpers.mcp_helpers import CapturingMcp, extract_text
from tests.helpers.reply import app_payload, http_ctx, reply_header, reply_text
from tests.helpers.scripted_interpreter import ScriptedInterpreter

pytestmark = pytest.mark.unit

_ORIGIN = "/elsewhere/site-packages/ivy/ivy_check.py"
_ROOT = "/work/panther_ivy"

_MISMATCH = IvyInstall(
    origin=_ORIGIN,
    stdlib="/elsewhere/site-packages/ivy/include/1.7",
    canonical_root=_ROOT,
    match=False,
    process="mcp",
)
_UNKNOWN = IvyInstall(
    origin=None, stdlib=None, canonical_root=_ROOT, match=None, process="mcp"
)
_MATCHED = IvyInstall(
    origin=f"{_ROOT}/ivy/ivy_check.py",
    stdlib=f"{_ROOT}/ivy/include/1.7",
    canonical_root=_ROOT,
    match=True,
    process="mcp",
)

_WARNING = "ivy_install_mismatch: " + _MISMATCH.mismatch_message()

_REFUSE_TOOLS = ("ivy_verify", "ivy_compile", "ivy_iut_test", "ivy_assumptions")


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No config file, no inherited flag, no sidecar; a fresh config.

    The config file is read from ``IVY_WORKSPACE_ROOT`` or the working
    directory, so the variable is cleared and the directory is a fresh
    one. The process record itself is reset around every test by the autouse
    ``_reset_ivy_install_record`` fixture in ``tests/conftest.py``.
    """
    for name in (
        "IVY_LSP_REFUSE_ON_MISMATCH",
        "IVY_WORKSPACE_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    old_port = sidecar_client.get_sidecar_port()
    sidecar_client.set_sidecar_port(None)
    # The host on 19847 holds no workspace, as the caller does: a call is sent.
    sidecar_client.set_sidecar_host_selection(19847, {"group": None, "layers": []})
    reset_config()
    yield
    sidecar_client.set_sidecar_port(old_port)
    sidecar_client.set_sidecar_host_selection(None, None)
    reset_config()


def _flag(monkeypatch, on: bool) -> None:
    """Set ``ivy_install.refuse_on_mismatch`` explicitly, in either state."""
    monkeypatch.setenv("IVY_LSP_REFUSE_ON_MISMATCH", "1" if on else "0")
    reset_config()


def _named(name: str, body):
    """*body* wrapped by ``safe_tool`` under the tool name *name*."""
    body.__name__ = name
    body.__qualname__ = name
    return safe_tool(body)


def _tool(name: str, calls: list, result: dict | None = None):
    """A ``safe_tool``-wrapped handler named *name* that records each call."""

    async def body():
        calls.append(name)
        return dict(result if result is not None else {"success": True})

    return _named(name, body)


async def _call(handler, **kwargs):
    # Awaited on pytest-asyncio's loop, never asyncio.run: asyncio.run clears
    # the current loop, and a later get_event_loop() would find none.
    return await handler(**kwargs)


# ---------------------------------------------------------------------------
# Metadata and vocabulary
# ---------------------------------------------------------------------------


def test_install_gate_metadata_names_exactly_the_five_tools():
    gates = {
        name: meta["install_gate"]
        for name, meta in get_tool_metadata().items()
        if "install_gate" in meta
    }
    assert gates == {
        "ivy_verify": "refuse",
        "ivy_compile": "refuse",
        "ivy_iut_test": "refuse",
        "ivy_assumptions": "refuse",
        "ivy_model_info": "warn",
    }


def test_ivy_install_mismatch_is_an_error_reason_and_never_partial():
    assert "ivy_install_mismatch" in oc.REASONS_BY_STATUS[oc.ERROR]
    assert oc.is_partial("ivy_install_mismatch") is False


def test_journal_reason_vocabulary_mirrors_the_outcome_contract():
    """``workflow_state``'s verify_result reasons are the contract's, all of them."""
    reasons = _EVENT_VALUE_ENUMS["verify_result"]["reason"]
    assert "ivy_install_mismatch" in reasons
    assert reasons == frozenset().union(*oc.REASONS_BY_STATUS.values())


# ---------------------------------------------------------------------------
# The gate in safe_tool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", _REFUSE_TOOLS)
async def test_refuse_tool_with_the_flag_on_is_refused_before_its_body_runs(
    monkeypatch, caplog, name
):
    record_install(monkeypatch, _MISMATCH)
    _flag(monkeypatch, True)
    calls: list = []

    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.tools"):
        result = await _call(_tool(name, calls))
    over_http = await _call(_tool(name, calls), mcp_ctx=http_ctx())

    assert calls == []
    assert isinstance(result, CallToolResult)
    assert result.isError is True
    header = reply_header(result)
    assert header["success"] is False
    assert header["message"] == _MISMATCH.mismatch_message()
    assert _ORIGIN in header["message"] and _ROOT in header["message"]
    assert header["outcome"]["status"] == oc.ERROR
    assert header["outcome"]["reason"] == "ivy_install_mismatch"
    oc.validate(header["outcome"])
    # The refusal names the mismatch in its message; it carries no warning.
    assert "**Warning**" not in reply_text(result)
    data = over_http.structuredContent
    assert data["ivy_install"] == _MISMATCH.as_dict()
    assert "warnings" not in data
    outcome = data["outcome"]
    assert outcome["reason"] == "ivy_install_mismatch"
    assert outcome["tool"] == name
    oc.validate(outcome)
    assert any(
        r.levelno == logging.INFO and "[TOOL-SKIP]" in r.getMessage()
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize("name", _REFUSE_TOOLS)
async def test_refuse_tool_with_the_flag_off_runs_and_carries_a_warning(
    monkeypatch, name
):
    record_install(monkeypatch, _MISMATCH)
    _flag(monkeypatch, False)
    calls: list = []

    data = payload(await _call(_tool(name, calls)))

    assert calls == [name]
    assert data["success"] is True
    assert data["warnings"] == [_WARNING]
    assert data["warnings"][0].startswith("ivy_install_mismatch: ")
    assert _ORIGIN in data["warnings"][0] and _ROOT in data["warnings"][0]


@pytest.mark.parametrize("flag_on", [True, False], ids=["flag_on", "flag_off"])
async def test_model_info_warns_in_both_flag_states_and_is_never_refused(
    monkeypatch, flag_on
):
    record_install(monkeypatch, _MISMATCH)
    _flag(monkeypatch, flag_on)
    calls: list = []

    result = await _call(_tool("ivy_model_info", calls))

    assert calls == ["ivy_model_info"]
    assert not getattr(result, "isError", False)
    assert payload(result)["warnings"] == [_WARNING]


async def test_warning_is_appended_to_a_warnings_list_the_tool_already_set(
    monkeypatch,
):
    record_install(monkeypatch, _MISMATCH)
    _flag(monkeypatch, False)

    data = payload(
        await _call(_tool("ivy_verify", [], {"success": True, "warnings": ["earlier"]}))
    )

    assert data["warnings"] == ["earlier", _WARNING]


async def test_a_non_list_warnings_field_is_left_alone_and_the_skip_is_logged(
    monkeypatch, caplog
):
    """A tool that broke the ``warnings`` shape keeps it; the drop is not silent."""
    record_install(monkeypatch, _MISMATCH)
    _flag(monkeypatch, False)

    with caplog.at_level(logging.WARNING, logger="ivy_lsp.mcp.tools"):
        data = payload(
            await _call(_tool("ivy_verify", [], {"success": True, "warnings": "odd"}))
        )

    assert data["warnings"] == "odd"
    assert any(
        r.levelno == logging.WARNING
        and "ivy_verify" in r.getMessage()
        and "ivy_install_mismatch" in r.getMessage()
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize(
    "result",
    [
        '{"success": true}',
        CallToolResult(content=[TextContent(type="text", text="ok")], isError=False),
    ],
    ids=["str", "CallToolResult"],
)
async def test_a_non_dict_result_keeps_its_shape_and_the_skip_is_logged(
    monkeypatch, caplog, result
):
    """A result the warning cannot be attached to is returned as-is, loudly."""
    record_install(monkeypatch, _MISMATCH)
    _flag(monkeypatch, False)

    async def body():
        return result

    with caplog.at_level(logging.WARNING, logger="ivy_lsp.mcp.tools"):
        returned = await _call(_named("ivy_verify", body))

    assert returned == result
    assert any(
        r.levelno == logging.WARNING
        and "ivy_verify" in r.getMessage()
        and type(result).__name__ in r.getMessage()
        and "ivy_install_mismatch" in r.getMessage()
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


# safe_tool's own envelopes: ruling 5, every mismatched result carries the warning.


@pytest.mark.parametrize(
    "exc, reason",
    [
        (ValueError("boom"), "internal_error"),
        (
            RuntimeError("Attempted to exit a cancel scope that isn't current"),
            "aborted",
        ),
        (asyncio.CancelledError(), "cancelled"),
    ],
    ids=["internal_error", "aborted", "cancelled"],
)
async def test_an_error_envelope_from_safe_tool_carries_the_warning(
    monkeypatch, exc, reason
):
    record_install(monkeypatch, _MISMATCH)
    _flag(monkeypatch, False)

    async def body():
        raise exc

    result = await _call(_named("ivy_verify", body))
    over_http = await _call(_named("ivy_verify", body), mcp_ctx=http_ctx())

    assert isinstance(result, CallToolResult)
    assert result.isError is True
    # The reader on stdio sees the warning in the reply's text.
    assert reply_header(result)["outcome"]["reason"] == reason
    assert reply_text(result).count(_WARNING) == 1
    data = over_http.structuredContent
    assert data["outcome"]["reason"] == reason
    *others, warning = data["warnings"]
    assert warning == _WARNING
    assert warning.startswith("ivy_install_mismatch:")
    # A cancelled verify also says why it wrote no journal row.
    assert len(others) == (1 if reason == "cancelled" else 0)


async def test_the_warning_joins_the_ones_a_cancelled_verify_already_has(
    monkeypatch, tmp_path
):
    record_install(monkeypatch, _MISMATCH)
    _flag(monkeypatch, on=False)

    async def ivy_verify(relative_path: str, protocol: str):
        raise asyncio.CancelledError()

    result = await safe_tool(ivy_verify, ctx=ToolContext(root=str(tmp_path)))(
        relative_path="a.ivy", protocol="nowhere", mcp_ctx=http_ctx()
    )

    not_journalled, mismatch = result.structuredContent["warnings"]
    assert "'nowhere' names no directory" in not_journalled
    assert mismatch == _WARNING


async def test_a_timed_out_call_carries_the_warning(monkeypatch):
    record_install(monkeypatch, _MISMATCH)
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_VERIFY", "1")
    _flag(monkeypatch, False)  # resets the config, so the 1 s budget is read

    async def body():
        await asyncio.sleep(5)
        return {"success": True}

    result = await _call(_named("ivy_verify", body))
    over_http = await _call(_named("ivy_verify", body), mcp_ctx=http_ctx())

    assert isinstance(result, CallToolResult)
    assert reply_header(result)["outcome"]["reason"] == "timeout"
    assert reply_text(result).count(_WARNING) == 1
    data = over_http.structuredContent
    assert data["outcome"]["reason"] == "timeout"
    assert data["warnings"] == [_WARNING]
    assert data["warnings"][0].startswith("ivy_install_mismatch:")


async def test_an_error_envelope_without_a_mismatch_carries_no_warning(monkeypatch):
    record_install(monkeypatch, _MATCHED)
    _flag(monkeypatch, False)

    async def body():
        raise ValueError("boom")

    result = await _call(_named("ivy_verify", body))
    data = (
        await _call(_named("ivy_verify", body), mcp_ctx=http_ctx())
    ).structuredContent

    assert reply_header(result)["outcome"]["reason"] == "internal_error"
    assert "**Warning**" not in reply_text(result)
    assert data["outcome"]["reason"] == "internal_error"
    assert "warnings" not in data


@pytest.mark.parametrize("flag_on", [True, False], ids=["flag_on", "flag_off"])
async def test_a_tool_without_an_install_gate_is_untouched(monkeypatch, flag_on):
    record_install(monkeypatch, _MISMATCH)
    _flag(monkeypatch, flag_on)
    calls: list = []

    data = payload(await _call(_tool("ivy_workspace", calls)))

    assert calls == ["ivy_workspace"]
    assert "warnings" not in data


@pytest.mark.parametrize(
    "install", [None, _UNKNOWN, _MATCHED], ids=["no_record", "match_none", "match"]
)
@pytest.mark.parametrize("name", ["ivy_verify", "ivy_model_info"])
async def test_no_gate_effect_without_a_known_mismatch(monkeypatch, install, name):
    record_install(monkeypatch, install)
    _flag(monkeypatch, True)
    calls: list = []

    data = payload(await _call(_tool(name, calls)))

    assert calls == [name]
    assert "warnings" not in data


@pytest.mark.parametrize("name", ["ivy_verify", "ivy_model_info"])
async def test_a_delegated_call_is_neither_refused_nor_warned_here(monkeypatch, name):
    """The sidecar gates a delegated call by its own record, never this one's."""
    record_install(monkeypatch, _MISMATCH)
    _flag(monkeypatch, True)
    calls: list = []
    delegated = {"success": True, "from": "sidecar"}
    sidecar_client.set_sidecar_port(19847)

    with patch(
        "ivy_lsp.mcp.tools.call_sidecar_once",
        new_callable=AsyncMock,
        return_value=delegated,
    ) as mock_call:
        result = await _call(_tool(name, calls))

    mock_call.assert_awaited_once()
    assert calls == []
    assert result is delegated
    assert result == {"success": True, "from": "sidecar"}


async def test_the_rendered_text_and_the_delegated_dict_both_carry_the_warning(
    monkeypatch,
):
    """On the production formatting path, not the raw-JSON test bypass."""
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    record_install(monkeypatch, _MISMATCH)
    _flag(monkeypatch, False)

    def reply():
        return {"success": True, "diagnostics": [], "warnings": []}

    result = await _call(_tool("ivy_verify", [], reply()))
    over_http = await _call(_tool("ivy_verify", [], reply()), mcp_ctx=http_ctx())

    assert isinstance(result, CallToolResult)
    assert result.isError is False
    assert result.structuredContent is None
    assert _WARNING in result.content[0].text
    assert over_http.structuredContent["warnings"] == [_WARNING]


# ---------------------------------------------------------------------------
# ivy_status: health's ivy_install, and the importability booleans
# ---------------------------------------------------------------------------


async def _status(tmp_path, mode: str) -> dict:
    ctx = ToolContext(root=str(tmp_path), staging_dir=None)
    result = await create_mcp_app(ctx).call_tool("ivy_status", {"mode": mode})
    return json.loads(extract_text(result))


@pytest.mark.parametrize(
    "flag_on, on_mismatch", [(True, "refuse"), (False, "warn")], ids=["on", "off"]
)
async def test_health_reports_this_process_record(
    monkeypatch, tmp_path, flag_on, on_mismatch
):
    record_install(monkeypatch, _MISMATCH)
    _flag(monkeypatch, flag_on)

    health = await _status(tmp_path, "health")

    assert health["success"] is True
    assert health.get("ivy_install") == {
        **_MISMATCH.as_dict(),
        "on_mismatch": on_mismatch,
    }
    assert health["ivy_install"]["match"] is False


async def test_health_says_unavailable_when_this_process_has_no_record(tmp_path):
    health = await _status(tmp_path, "health")

    assert health.get("ivy_install") == "unavailable (not recorded)"


def _origin_without(missing: str):
    """An ``ivy_entry_origin`` stand-in for which only *missing* is absent."""

    def fake(module: str) -> str | None:
        return None if module == missing else f"/src/ivy/{module}.py"

    return fake


@pytest.mark.parametrize("mode", ["capabilities", "health"])
async def test_status_reports_importability_under_the_old_keys(
    monkeypatch, tmp_path, mode
):
    monkeypatch.setattr(
        ivy_environment, "ivy_entry_origin", _origin_without("ivy_to_cpp")
    )

    data = await _status(tmp_path, mode)

    key = "cli_tools" if mode == "capabilities" else "capabilities"
    assert data[key] == {"ivy_check": True, "ivyc": False, "ivy_show": True}


async def test_status_survives_a_broken_ivy_package(monkeypatch, tmp_path, caplog):
    """``ivy_entry_origin`` may raise; the health tool must still answer."""

    def broken(module: str) -> str | None:
        raise SyntaxError("broken ivy/__init__.py")

    monkeypatch.setattr(ivy_environment, "ivy_entry_origin", broken)

    # The shared ivy_entry_importable (core/environment.py) logs the WARNING.
    with caplog.at_level(logging.WARNING, logger="ivy_lsp.core.environment"):
        health = await _status(tmp_path, "health")

    assert health["success"] is True
    assert health["capabilities"] == {
        "ivy_check": False,
        "ivyc": False,
        "ivy_show": False,
    }
    assert any(
        r.levelno == logging.WARNING and "SyntaxError" in r.getMessage()
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


# ---------------------------------------------------------------------------
# Importability gates in the verification tools
# ---------------------------------------------------------------------------


async def _no_graph(timeout: float = 0.0):
    return None


def _verification_tools(tmp_path) -> dict:
    (tmp_path / "model.ivy").write_text("#lang ivy1.7\n")
    ctx = ToolContext(root=str(tmp_path))
    ctx.get_req_graph_or_none = _no_graph
    mcp = CapturingMcp()
    verification.register_verification_tools(mcp, ctx)
    return mcp.tools


@pytest.mark.parametrize(
    "tool, module",
    [
        ("ivy_verify", "ivy_check"),
        ("ivy_compile", "ivy_to_cpp"),
        ("ivy_model_info", "ivy_show"),
    ],
)
async def test_a_tool_whose_ivy_module_is_not_importable_is_environment_missing(
    monkeypatch, tmp_path, tool, module
):
    monkeypatch.setattr(ivy_environment, "ivy_entry_origin", _origin_without(module))
    handler = _verification_tools(tmp_path)[tool]

    data = payload(await handler(relative_path="model.ivy"))

    assert data["success"] is False
    assert data.get("outcome", {}).get("status") == oc.ERROR
    assert data["outcome"]["reason"] == "environment_missing"
    assert data["outcome"]["tool"] == tool
    assert f"ivy.{module}" in data["message"]
    assert sys.executable in data["message"]
    assert data["message"] == (
        f"Ivy cannot run here: ivy.{module} is not importable by this server's "
        f"interpreter ({sys.executable}), and every Ivy run starts in that "
        "interpreter, so Ivy must be installed into it."
    )
    assert "not found on PATH" not in data["message"]
    assert "Docker" not in data["message"]


@pytest.mark.parametrize(
    "exc",
    [
        ImportError("cannot import name 'x' from 'ivy'"),
        SyntaxError("broken ivy/__init__.py"),
        ValueError("ivy.__spec__ is None"),
    ],
    ids=["ImportError", "SyntaxError", "ValueError"],
)
@pytest.mark.parametrize(
    "tool, module",
    [
        ("ivy_verify", "ivy_check"),
        ("ivy_compile", "ivy_to_cpp"),
        ("ivy_model_info", "ivy_show"),
    ],
)
async def test_a_broken_ivy_package_is_environment_missing_not_internal_error(
    monkeypatch, tmp_path, caplog, tool, module, exc
):
    """``find_spec`` raising (not ``ModuleNotFoundError``) reads as not importable."""
    real_find_spec = importlib.util.find_spec

    def broken_find_spec(name, *args, **kwargs):
        if name.startswith("ivy."):
            raise exc
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", broken_find_spec)
    handler = _verification_tools(tmp_path)[tool]

    with caplog.at_level(logging.WARNING, logger="ivy_lsp.core.environment"):
        data = payload(await handler(relative_path="model.ivy"))

    assert data["success"] is False
    assert data["outcome"]["status"] == oc.ERROR
    assert data["outcome"]["reason"] == "environment_missing"
    assert f"ivy.{module}" in data["message"]
    assert any(
        r.levelno == logging.WARNING
        and f"ivy.{module}" in r.getMessage()
        and type(exc).__name__ in r.getMessage()
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


class _IvyMissingOnce(ScriptedInterpreter):
    """*module* imports for the tool's own check, not for its run, then again."""

    def __init__(self, module: str) -> None:
        super().__init__("OK")
        self._answers = {module: [True, False]}

    def importable(self, module: str) -> bool:
        answers = self._answers.get(module)
        return answers.pop(0) if answers else super().importable(module)


@pytest.mark.parametrize(
    "tool, module",
    [
        ("ivy_verify", "ivy_check"),
        ("ivy_compile", "ivy_to_cpp"),
        ("ivy_model_info", "ivy_show"),
    ],
)
async def test_a_refused_run_names_its_module_even_when_ivy_is_back(
    monkeypatch, tmp_path, tool, module
):
    """The sentence is about the reading that refused the run, not a later one."""
    interpreter = _IvyMissingOnce(module)
    monkeypatch.setattr(verification, "ServerInterpreter", lambda: interpreter)
    handler = _verification_tools(tmp_path)[tool]

    data = payload(await handler(relative_path="model.ivy"))

    assert interpreter.calls == []
    assert data["outcome"]["reason"] == "environment_missing"
    assert data["message"] == (
        f"Ivy cannot run here: ivy.{module} is not importable by this server's "
        "interpreter (/scripted/bin/python), and every Ivy run starts in that "
        "interpreter, so Ivy must be installed into it."
    )


async def test_a_verify_whose_run_is_refused_stores_nothing_in_the_cache(
    monkeypatch, tmp_path
):
    cache, lock, in_flight = verification.create_cache()
    monkeypatch.setattr(verification, "create_cache", lambda: (cache, lock, in_flight))
    interpreter = _IvyMissingOnce("ivy_check")
    monkeypatch.setattr(verification, "ServerInterpreter", lambda: interpreter)
    handler = _verification_tools(tmp_path)["ivy_verify"]

    data = payload(await handler(relative_path="model.ivy"))

    assert interpreter.calls == []
    assert data["outcome"]["reason"] == "environment_missing"
    assert cache == {}
    assert in_flight == set()


# ---------------------------------------------------------------------------
# End to end: detection at start, then the gate and health on the real app
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag_on", [False, True], ids=["flag_off", "flag_on"])
async def test_a_started_server_detects_the_mismatch_then_warns_or_refuses(
    monkeypatch, tmp_path, flag_on
):
    """Ticket 25's end-to-end check: nothing but detection's inputs is faked.

    The server records its install in ``start_mcp`` from a PANTHER-shaped root
    and an ``ivy.ivy_check`` that loads from elsewhere; ``ivy_verify`` through
    the real app then warns (flag off) or is refused (flag on), and
    ``ivy_status(health)`` answers either way.
    """
    from ivy_lsp.mcp.startup import start_mcp

    panther = tmp_path / "panther_ivy"
    (panther / "protocol-testing").mkdir(parents=True)
    (panther / "panther_ivy.py").write_text("# marker\n")
    frozen_ivy = tmp_path / "frozen-wheel" / "ivy"
    frozen_ivy.mkdir(parents=True)
    for module in ("ivy_check", "ivy_to_cpp", "ivy_show"):
        (frozen_ivy / f"{module}.py").write_text("# stand-in entry module\n")
    # Detection's inputs only: which ivy.<module> this process would load, and
    # Ivy's stdlib answer. The record itself is computed by start_mcp.
    monkeypatch.setattr(
        ivy_environment,
        "ivy_entry_origin",
        lambda module: str(frozen_ivy / f"{module}.py"),
    )
    monkeypatch.setattr(
        ivy_environment, "ivy_stdlib_dir", lambda: str(frozen_ivy / "include" / "1.7")
    )
    _flag(monkeypatch, flag_on)

    app = start_mcp(workspace_root=str(panther), _return_app=True)

    record = ivy_environment.recorded_ivy_install()
    assert record is not None and record.process == "mcp"
    assert record.match is False
    assert os.path.realpath(record.canonical_root) == os.path.realpath(panther / "ivy")
    assert record.origin == str(frozen_ivy / "ivy_check.py")

    stdio = await app.call_tool("ivy_verify", {"relative_path": "missing.ivy"})
    if flag_on:
        # The refusal as the stdio client reads it, then the delegated hop's dict.
        header = reply_header(stdio)
        assert header is not None
        assert header["success"] is False
        assert header["outcome"]["status"] == oc.ERROR
        assert header["outcome"]["reason"] == "ivy_install_mismatch"
        assert header["message"] == record.mismatch_message()
        with patch.object(
            full_output, "arrived_from_another_process", return_value=True
        ):
            verify = app_payload(
                await app.call_tool("ivy_verify", {"relative_path": "missing.ivy"})
            )
        assert verify["outcome"]["reason"] == "ivy_install_mismatch"
        assert verify["ivy_install"] == record.as_dict()
    else:
        verify = app_payload(stdio)
        # The body ran (a missing file is its own error); the mismatch rides
        # along as a warning.
        assert verify.get("outcome", {}).get("reason") != "ivy_install_mismatch"
        assert "ivy_install_mismatch: " + record.mismatch_message() in verify.get(
            "warnings", []
        )

    health = json.loads(
        extract_text(await app.call_tool("ivy_status", {"mode": "health"}))
    )
    assert health["success"] is True
    assert health["ivy_install"]["match"] is False
    assert health["ivy_install"]["process"] == "mcp"
    assert health["ivy_install"]["on_mismatch"] == ("refuse" if flag_on else "warn")
