"""Tests for session-based observability logging."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace

import pytest
from lsprotocol import types as lsp

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability import (
    get_session_id,
    get_session_id_with_source,
    get_session_logger,
    handlers,
    init_tracer,
    install_session_jsonl_handler,
    pin_session_id,
    pinned_session_id,
    reset_session_jsonl_handler,
    reset_session_logger,
    reset_session_pin,
    resolve_session_log_dir,
    workspace_hash,
)
from ivy_lsp.infra.observability.core import call_context
from ivy_lsp.infra.observability.handlers import (
    ToolTraceContext,
    get_tracer,
    reset_tracer,
    trace_tool,
)
from ivy_lsp.lsp.lsp_log_handler import LspLogHandler
from ivy_lsp.lsp.server_setup import ServerSetupMixin

_ID_SOURCES = ("IVY_SESSION_ID", "CLAUDE_SESSION_ID", "CLAUDE_CODE_SESSION_ID")


@pytest.fixture(autouse=True)
def _reset_observability_state():
    reset_config()
    reset_session_logger()
    reset_session_pin()
    reset_tracer()
    yield
    reset_config()
    reset_session_logger()
    reset_session_pin()
    reset_tracer()


def _no_session_source(monkeypatch) -> None:
    """Close the whole chain: the three variables and the workspace root.

    A suite run from inside a live Claude Code session inherits
    ``CLAUDE_CODE_SESSION_ID``, the third source, so a test of the
    unresolved branch has to blank all three, not only the first two.
    """
    for var in _ID_SOURCES:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)


def _read_events(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_resolve_log_dir_prefers_explicit_observability_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(tmp_path / "workspace"))

    resolved = resolve_session_log_dir("s1")

    assert resolved == tmp_path / "obs" / "sessions" / "s1"


def test_resolve_log_dir_falls_back_to_workspace(monkeypatch, tmp_path):
    monkeypatch.delenv("IVY_OBSERVABILITY_DIR", raising=False)
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(tmp_path / "workspace"))

    resolved = resolve_session_log_dir("s2")

    assert resolved == tmp_path / "workspace" / ".observability" / "sessions" / "s2"


def test_session_logger_writes_mcp_events(monkeypatch, tmp_path):
    monkeypatch.setenv("IVY_LSP_DEBUG_LOG", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    monkeypatch.setenv("IVY_SESSION_ID", "session-123")

    logger = get_session_logger()
    logger.log_event(
        channel="mcp",
        event_type="call_start",
        name="ivy_test_tool",
        status="started",
        call_id="cid-1",
        payload={"args": ["alpha.ivy"], "kwargs": {"limit": 3}},
    )
    logger.log_event(
        channel="mcp",
        event_type="call_end",
        name="ivy_test_tool",
        status="ok",
        call_id="cid-1",
        duration_ms=10.5,
        payload={"result_type": "dict"},
    )

    events_file = tmp_path / "obs" / "sessions" / "session-123" / "events.jsonl"
    assert events_file.exists()

    events = _read_events(events_file)
    assert [event["event_type"] for event in events[-2:]] == [
        "call_start",
        "call_end",
    ]
    assert all(event["channel"] == "mcp" for event in events[-2:])
    assert events[-1]["status"] == "ok"
    assert events[-1]["name"] == "ivy_test_tool"


def test_lsp_trace_writes_session_event(monkeypatch, tmp_path):
    monkeypatch.setenv("IVY_LSP_DEBUG_LOG", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    monkeypatch.setenv("IVY_SESSION_ID", "session-lsp")

    tracer = init_tracer(workspace_root=str(tmp_path / "workspace"))
    tracer.trace_lsp_request(
        method="textDocument/hover",
        filepath=str(tmp_path / "workspace" / "alpha.ivy"),
        position="10:4",
        word="send",
        source="semantic",
        result_summary="Hover content",
    )

    events_file = tmp_path / "obs" / "sessions" / "session-lsp" / "events.jsonl"
    events = _read_events(events_file)
    assert events[-1]["channel"] == "lsp"
    # Never `request`: that name was the dispatch-time row, and the request
    # rows are request_start/request_end (ivy-lsp-performance 14, P1).
    assert events[-1]["event_type"] == "request_trace"
    assert events[-1]["name"] == "textDocument/hover"
    assert events[-1]["status"] == "ok"
    assert events[-1]["payload"]["source"] == "semantic"


def test_reset_tracer_switches_tracing_off_and_closes_its_log_file(
    monkeypatch, tmp_path
):
    """No tracer is left for a later test, and its log file is let go."""
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "0")
    log_file = tmp_path / "trace.log"
    tracer = init_tracer(log_path=str(log_file))
    assert get_tracer() is tracer
    tracer.trace_lsp_request(method="textDocument/hover", filepath="a.ivy")
    written = log_file.read_text(encoding="utf-8")
    [handler] = logging.getLogger("ivy_lsp.debug_trace").handlers
    stream = handler.stream
    assert stream.name == str(log_file) and not stream.closed

    reset_tracer()

    assert get_tracer() is None
    assert stream.closed
    tracer.trace_lsp_request(method="textDocument/hover", filepath="b.ivy")
    assert log_file.read_text(encoding="utf-8") == written


def test_a_second_tracer_closes_the_log_file_of_the_first(tmp_path):
    """The first is out of reach then, so nothing later can close its file."""
    init_tracer(log_path=str(tmp_path / "first.log"))
    [handler] = logging.getLogger("ivy_lsp.debug_trace").handlers
    stream = handler.stream
    assert not stream.closed

    init_tracer(log_path=str(tmp_path / "second.log"))

    assert stream.closed


@pytest.mark.parametrize("session", ["unresolved", "folder-cannot-be-made"])
def test_a_trace_without_a_session_folder_goes_to_one_file_per_workspace(
    monkeypatch, tmp_path, session
):
    """The file's path is fixed, so the trace is found again after a restart."""
    _no_session_source(monkeypatch)
    if session == "folder-cannot-be-made":
        (tmp_path / "a-file").write_text("")
        monkeypatch.setenv("IVY_SESSION_ID", "session-blocked")
        monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "a-file"))
    opened: list[str] = []

    def _open_here(path, **options):
        # The real path is in /tmp, which no test writes to.
        opened.append(path)
        return RotatingFileHandler(tmp_path / "trace.log", **options)

    monkeypatch.setattr(handlers, "PrivateRotatingFileHandler", _open_here)

    roots = ["/w/one", "/w/one", "/w/two"]
    paths = [init_tracer(workspace_root=root).log_path for root in roots]

    assert paths == opened
    assert paths == [
        f"/tmp/ivy-lsp-debug-{hashlib.sha256(root.encode()).hexdigest()[:8]}.log"
        for root in roots
    ]


def _finish(result) -> None:
    assert ToolTraceContext("ivy_status", {}).finish(result) is result


def _trace_tool(result) -> None:
    with trace_tool("ivy_status", {}) as holder:
        holder[0] = result


def _holding_itself() -> dict:
    result: dict = {"name": "loop"}
    result["self"] = result
    return result


@pytest.mark.parametrize("record", [_finish, _trace_tool], ids=["finish", "trace_tool"])
@pytest.mark.parametrize(
    "result, traced",
    [
        ({"path": Path("a.ivy")}, '{"path": "a.ivy"}'),
        ({("a", 1): "x"}, "{('a', 1): 'x'}"),
        (_holding_itself(), "{'name': 'loop', 'self': {...}}"),
        (SimpleNamespace(n=1), "namespace(n=1)"),
        ({"n": 1}, '{"n": 1}'),
        ("text", "text"),
    ],
    ids=["value", "key", "cycle", "no dict", "plain dict", "string"],
)
def test_a_traced_call_survives_a_result_json_does_not_know(
    tmp_path, record, result, traced
):
    """Tracing writes what it can of any result and never fails the call."""
    log_file = tmp_path / "trace.log"
    init_tracer(log_path=str(log_file))

    record(result)

    written = log_file.read_text(encoding="utf-8")
    assert f"Output:   {traced} [" in written


class _Unwritable:
    """A value whose text cannot be made."""

    def __str__(self) -> str:
        raise RuntimeError("no text")

    __repr__ = __str__


def _nested(depth: int) -> dict:
    result: dict = {}
    for _ in range(depth):
        result = {"in": result}
    return result


@pytest.mark.parametrize("record", [_finish, _trace_tool], ids=["finish", "trace_tool"])
@pytest.mark.parametrize(
    "result, type_name",
    [
        (_Unwritable(), "_Unwritable"),
        ({"value": _Unwritable()}, "dict"),
        ({("a", 1): _Unwritable()}, "dict"),
        (_nested(100_000), "dict"),
    ],
    ids=["no dict", "value", "under a tuple key", "too deep"],
)
def test_a_result_whose_text_cannot_be_made_is_named_by_its_type(
    tmp_path, caplog, record, result, type_name
):
    log_file = tmp_path / "trace.log"
    init_tracer(log_path=str(log_file))

    record(result)

    written = log_file.read_text(encoding="utf-8")
    assert f"Output:   <{type_name} that cannot be written> [" in written
    assert f"Trace: no text for a {type_name} (" in caplog.text


def test_an_input_and_an_error_without_a_text_do_not_fail_the_call(tmp_path):
    class _NoText(_Unwritable, Exception):
        pass

    log_file = tmp_path / "trace.log"
    init_tracer(log_path=str(log_file))

    with pytest.raises(_NoText):
        with trace_tool("ivy_status", {"mode": _Unwritable()}):
            raise _NoText

    written = log_file.read_text(encoding="utf-8")
    assert "Input:    <dict that cannot be written>\n" in written
    assert "Error:    _NoText: <_NoText that cannot be written>\n" in written


def test_lsp_trace_inside_a_request_carries_the_requests_call_id(monkeypatch, tmp_path):
    monkeypatch.setenv("IVY_LSP_DEBUG_LOG", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    monkeypatch.setenv("IVY_SESSION_ID", "session-lsp-join")

    tracer = init_tracer(workspace_root=str(tmp_path / "workspace"))
    with call_context("req-textDocument_hover-0123456789"):
        tracer.trace_lsp_request(
            method="textDocument/hover",
            filepath=str(tmp_path / "workspace" / "alpha.ivy"),
            result_summary="Hover content",
        )

    events_file = tmp_path / "obs" / "sessions" / "session-lsp-join" / "events.jsonl"
    events = _read_events(events_file)
    assert events[-1]["call_id"] == "req-textDocument_hover-0123456789"


def test_lsp_trace_persists_status_and_call_id(monkeypatch, tmp_path):
    monkeypatch.setenv("IVY_LSP_DEBUG_LOG", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    monkeypatch.setenv("IVY_SESSION_ID", "session-lsp-status")

    tracer = init_tracer(workspace_root=str(tmp_path / "workspace"))
    tracer.trace_lsp_request(
        method="textDocument/documentSymbol",
        filepath=str(tmp_path / "workspace" / "alpha.ivy"),
        status="degraded",
        call_id="lsp-123",
        result_summary="1 symbols",
    )

    events_file = tmp_path / "obs" / "sessions" / "session-lsp-status" / "events.jsonl"
    events = _read_events(events_file)
    assert events[-1]["status"] == "degraded"
    assert events[-1]["call_id"] == "lsp-123"


# --- Session file resolution tests ---


def testworkspace_hash_matches_shell_convention():
    """Python hash must match: printf '%s' "$path" | shasum -a 256 | cut -c1-12."""
    path = "/Users/test/workspace"
    expected = hashlib.sha256(path.encode()).hexdigest()[:12]
    assert workspace_hash(path) == expected
    assert len(workspace_hash(path)) == 12


def _file_session(session_dir: Path, workspace: str, session_id: str) -> None:
    """File *session_id* for *workspace*, as the SessionStart hook does."""
    ws_hash = hashlib.sha256(workspace.encode()).hexdigest()[:12]
    (session_dir / f"ivy-session-{ws_hash}.id").write_text(f"{session_id}\n")


def test_read_session_file_reads_fresh_every_call(tmp_path, monkeypatch):
    """No cache (journal map ticket 11, ruling 3): a rewrite is seen at once.

    The 5 s TTL that lived here served a per-event re-resolution; a process
    now pins its id once at startup, so the cache had nothing left to serve.
    """
    _no_session_source(monkeypatch)
    ws = str(tmp_path / "workspace")
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", ws)
    _file_session(tmp_path, ws, "first")
    assert get_session_id(session_dir=str(tmp_path)) == "first"

    _file_session(tmp_path, ws, "second")
    assert get_session_id(session_dir=str(tmp_path)) == "second"


def test_read_session_file_never_returns_the_unknown_sentinel(tmp_path, monkeypatch):
    _no_session_source(monkeypatch)
    ws = str(tmp_path / "workspace")
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", ws)
    _file_session(tmp_path, ws, "unknown")
    assert get_session_id(session_dir=str(tmp_path)) is None


def test_read_session_file_per_workspace_isolation(tmp_path, monkeypatch):
    _no_session_source(monkeypatch)
    for name in ("a", "b"):
        _file_session(tmp_path, str(tmp_path / f"workspace-{name}"), f"session-{name}")

    for name in ("a", "b"):
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(tmp_path / f"workspace-{name}"))
        reset_config()
        assert get_session_id(session_dir=str(tmp_path)) == f"session-{name}"


# --- The one written order (journal map ticket 11, ruling 2; landed by 19) ---


def test_get_session_id_prefers_env_var(monkeypatch):
    monkeypatch.setenv("IVY_SESSION_ID", "from-env")
    assert get_session_id() == "from-env"
    assert get_session_id_with_source() == ("from-env", "IVY_SESSION_ID")


def test_get_session_id_falls_back_to_file(tmp_path, monkeypatch):
    _no_session_source(monkeypatch)
    ws = str(tmp_path / "workspace")
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", ws)
    ws_hash = hashlib.sha256(ws.encode()).hexdigest()[:12]
    (tmp_path / f"ivy-session-{ws_hash}.id").write_text("file-session\n")

    assert get_session_id(session_dir=str(tmp_path)) == "file-session"
    assert get_session_id_with_source(session_dir=str(tmp_path)) == (
        "file-session",
        "session file",
    )


def test_get_session_id_returns_none_when_no_source(tmp_path, monkeypatch):
    """Unresolved is ``None``, never the string ``"unknown"`` (ruling 2, line 6)."""
    _no_session_source(monkeypatch)
    assert get_session_id(session_dir=str(tmp_path)) is None
    assert get_session_id_with_source(session_dir=str(tmp_path)) == (
        None,
        "unresolved",
    )


def test_the_literal_unknown_is_never_an_id(tmp_path, monkeypatch):
    """A launcher that exported ``IVY_SESSION_ID=unknown`` resolved nothing."""
    _no_session_source(monkeypatch)
    monkeypatch.setenv("IVY_SESSION_ID", "unknown")
    assert get_session_id(session_dir=str(tmp_path)) is None


def test_get_session_id_falls_back_to_claude_session_id(tmp_path, monkeypatch):
    """CLAUDE_SESSION_ID is used when IVY_SESSION_ID and file are both absent."""
    _no_session_source(monkeypatch)
    monkeypatch.setenv("CLAUDE_SESSION_ID", "claude-abc123")
    assert get_session_id(session_dir=str(tmp_path)) == "claude-abc123"


def test_get_session_id_claude_code_session_id_is_the_third_source(
    tmp_path, monkeypatch
):
    _no_session_source(monkeypatch)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "code-xyz")
    assert get_session_id_with_source(session_dir=str(tmp_path)) == (
        "code-xyz",
        "CLAUDE_CODE_SESSION_ID",
    )
    monkeypatch.setenv("CLAUDE_SESSION_ID", "claude-first")
    assert get_session_id(session_dir=str(tmp_path)) == "claude-first"


def test_get_session_id_ivy_env_wins_over_claude(monkeypatch):
    """IVY_SESSION_ID takes precedence over CLAUDE_SESSION_ID."""
    monkeypatch.setenv("IVY_SESSION_ID", "from-ivy")
    monkeypatch.setenv("CLAUDE_SESSION_ID", "from-claude")
    assert get_session_id() == "from-ivy"


def test_get_session_id_claude_wins_over_file(tmp_path, monkeypatch):
    """This process's environment before a shared file (ruling 2).

    Inverted on 2026-09-22: until then the file outranked CLAUDE_SESSION_ID,
    so a process in a workspace another session had started answered with
    that session's id.
    """
    _no_session_source(monkeypatch)
    monkeypatch.setenv("CLAUDE_SESSION_ID", "from-claude")
    ws = str(tmp_path / "workspace")
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", ws)
    ws_hash = hashlib.sha256(ws.encode()).hexdigest()[:12]
    (tmp_path / f"ivy-session-{ws_hash}.id").write_text("from-file\n")
    assert get_session_id(session_dir=str(tmp_path)) == "from-claude"


def test_the_file_is_keyed_on_the_configured_root_never_the_cwd(tmp_path, monkeypatch):
    """Ruling 6: one key, the resolved workspace root; the cwd is never hashed."""
    _no_session_source(monkeypatch)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    import os

    cwd_hash = hashlib.sha256(os.getcwd().encode()).hexdigest()[:12]
    (tmp_path / f"ivy-session-{cwd_hash}.id").write_text("from-cwd\n")
    assert get_session_id(session_dir=str(tmp_path)) is None

    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(tmp_path / "root"))
    assert get_session_id(session_dir=str(tmp_path)) is None


def test_get_session_id_race_then_resolve(tmp_path, monkeypatch):
    """File absent -> None; file written -> resolves immediately (no TTL wait)."""
    _no_session_source(monkeypatch)
    ws = str(tmp_path / "workspace")
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", ws)

    assert get_session_id(session_dir=str(tmp_path)) is None

    ws_hash = hashlib.sha256(ws.encode()).hexdigest()[:12]
    (tmp_path / f"ivy-session-{ws_hash}.id").write_text("real\n")

    assert get_session_id(session_dir=str(tmp_path)) == "real"


# --- The pin (ruling 3) ---


def test_a_pinned_id_is_returned_without_resolving_again(monkeypatch):
    monkeypatch.setenv("IVY_SESSION_ID", "before-pin")
    assert pinned_session_id() is None
    assert pin_session_id("pinned-id", source="IVY_SESSION_ID") == "pinned-id"
    assert pinned_session_id() == "pinned-id"

    monkeypatch.setenv("IVY_SESSION_ID", "changed-after-pin")
    assert get_session_id() == "pinned-id"
    assert get_session_id_with_source() == ("pinned-id", "IVY_SESSION_ID")

    reset_session_pin()
    assert pinned_session_id() is None
    assert get_session_id() == "changed-after-pin"


def test_pinning_unresolved_stays_unresolved(monkeypatch):
    monkeypatch.setenv("IVY_SESSION_ID", "ambient")
    pin_session_id(None)
    assert pinned_session_id() is None
    assert get_session_id_with_source() == (None, "unresolved")


# --- Unresolved: no directory, one warning (ruling 4) ---


def test_an_unresolved_session_disables_the_logger_and_names_no_directory(
    tmp_path, monkeypatch, caplog
):
    """Inverted on purpose: this used to assert ``sessions/unknown/events.jsonl``.

    An unresolved process now gets a disabled logger and one warning; the
    directory a shared ``unknown`` name produced is gone. Once a source
    appears -- the file, here -- a reset logger is enabled under the real id.
    """
    _no_session_source(monkeypatch)
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    ws = str(tmp_path / "workspace")
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", ws)

    with caplog.at_level(logging.WARNING, logger="ivy_lsp.infra.observability.session"):
        logger1 = get_session_logger(session_dir=str(tmp_path))
        assert logger1.events_file is None
        assert (
            logger1.log_event(channel="mcp", event_type="t", name="t1", status="ok")
            is None
        )
        get_session_logger(session_dir=str(tmp_path))
        get_session_logger(session_dir=str(tmp_path))

    warnings = [r for r in caplog.records if "session unresolved" in r.getMessage()]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
    assert ws in warnings[0].getMessage()
    assert not (tmp_path / "obs").exists()

    ws_hash = hashlib.sha256(ws.encode()).hexdigest()[:12]
    (tmp_path / f"ivy-session-{ws_hash}.id").write_text("real\n")
    reset_session_logger()

    logger2 = get_session_logger(session_dir=str(tmp_path))
    logger2.log_event(channel="mcp", event_type="test", name="t2", status="ok")
    assert (tmp_path / "obs" / "sessions" / "real" / "events.jsonl").exists()
    assert not (tmp_path / "obs" / "sessions" / "unknown").exists()


@pytest.mark.usefixtures("clean_child_env")
def test_a_task_lost_while_the_logger_is_built_is_logged_too(monkeypatch, tmp_path):
    """Python collects it on the thread that builds, and asyncio logs an error then."""
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path))
    monkeypatch.setenv("IVY_SESSION_ID", "session-lost-task")
    script = (
        "import asyncio, gc\n"
        "from ivy_lsp.infra.observability import session\n"
        "resolve = session.resolve_session_log_dir\n"
        "def collect_first(*args, **kwargs):\n"
        "    gc.collect()\n"
        "    return resolve(*args, **kwargs)\n"
        "session.resolve_session_log_dir = collect_first\n"
        "async def waits_for_nothing():\n"
        "    await asyncio.get_running_loop().create_future()\n"
        "async def main():\n"
        "    gc.disable()\n"
        "    asyncio.ensure_future(waits_for_nothing())\n"
        "    await asyncio.sleep(0)\n"
        "    session.get_session_logger().log_event(\n"
        "        channel='mcp', event_type='t', name='a tool', status='ok'\n"
        "    )\n"
        "session.install_session_jsonl_handler()\n"
        "asyncio.run(main())\n"
    )

    subprocess.run([sys.executable, "-c", script], check=True, timeout=20)

    rows = _read_events(tmp_path / "sessions" / "session-lost-task" / "events.jsonl")
    assert [row["name"] for row in rows] == ["asyncio", "a tool"]
    assert "Task was destroyed" in rows[0]["payload"]["message"]


@pytest.mark.usefixtures("clean_child_env")
def test_a_logger_built_while_a_task_is_lost_waits_for_no_thread_that_asks_for_it(
    monkeypatch, tmp_path
):
    """The thread that builds logs; the one that asks holds the log handler's lock."""
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path))
    monkeypatch.setenv("IVY_SESSION_ID", "session-crossed")
    script = (
        "import logging, os, sys, threading\n"
        "from ivy_lsp.infra.observability import session\n"
        "resolve = session.resolve_session_log_dir\n"
        "building, holding = threading.Event(), threading.Event()\n"
        "ended = []\n"
        "class Asking(logging.Handler):\n"
        "    def emit(self, record):\n"
        "        if record.name == 'holder':\n"
        "            holding.set()\n"
        "            ended.append(session.get_session_logger().session_id)\n"
        "def log_first(*args, **kwargs):\n"
        "    if threading.current_thread() is builder:\n"
        "        building.set()\n"
        "        holding.wait()\n"
        "        logging.getLogger('asyncio').error('Task was destroyed')\n"
        "    return resolve(*args, **kwargs)\n"
        "def build():\n"
        "    ended.append(session.get_session_logger().session_id)\n"
        "def hold():\n"
        "    building.wait()\n"
        "    logging.getLogger('holder').warning('asks with the lock held')\n"
        "session.resolve_session_log_dir = log_first\n"
        "logging.getLogger().addHandler(Asking())\n"
        "builder = threading.Thread(target=build, daemon=True)\n"
        "holder = threading.Thread(target=hold, daemon=True)\n"
        "for thread in builder, holder:\n"
        "    thread.start()\n"
        "for thread in builder, holder:\n"
        "    thread.join(timeout=10)\n"
        "print(*ended)\n"
        "sys.stdout.flush()\n"
        "os._exit(0)\n"
    )

    ended = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        timeout=60,
        env=dict(os.environ),
        capture_output=True,
        text=True,
    )

    assert ended.stdout.split() == ["session-crossed"] * 2


# --- The python-log mirror's level (journal map ticket 09 ruling 1, landed by 17)


def _mirror_rows(monkeypatch, tmp_path, *, level_env: str | None) -> list:
    """Install the mirror, log at four levels plus two structured rows, read back.

    The root logger and the logger the four records are written on are opened
    to DEBUG for the duration so the *handler's* level, not a logger's, is
    what decides which records reach the file.
    """
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    monkeypatch.setenv("IVY_SESSION_ID", "session-level")
    if level_env is None:
        monkeypatch.delenv("IVY_OBSERVABILITY_LOG_LEVEL", raising=False)
    else:
        monkeypatch.setenv("IVY_OBSERVABILITY_LOG_LEVEL", level_env)
    reset_config()
    root = logging.getLogger()
    log = logging.getLogger("ivy_lsp.tests.mirror_level")
    previous = root.level, log.level
    root.setLevel(logging.DEBUG)
    log.setLevel(logging.DEBUG)
    try:
        install_session_jsonl_handler()
        log.debug("a debug record")
        log.info("an info record")
        log.warning("a warning record")
        log.error("an error record")
        session = get_session_logger()
        session.log_event(
            channel="analysis", event_type="phase", name="index", status="ok"
        )
        session.log_event(
            channel="mcp", event_type="call_start", name="ivy_status", status="started"
        )
    finally:
        reset_session_jsonl_handler()
        root.setLevel(previous[0])
        log.setLevel(previous[1])
    return _read_events(
        tmp_path / "obs" / "sessions" / "session-level" / "events.jsonl"
    )


def _mirrored(events: list) -> set[str]:
    return {e["status"] for e in events if e["channel"] == "python-log"}


def test_python_log_mirror_writes_warning_and_above_by_default(monkeypatch, tmp_path):
    events = _mirror_rows(monkeypatch, tmp_path, level_env=None)
    assert _mirrored(events) == {"warning", "error"}


def test_python_log_mirror_leaves_the_structured_channels_alone(monkeypatch, tmp_path):
    events = _mirror_rows(monkeypatch, tmp_path, level_env=None)
    structured = {(e["channel"], e["event_type"]) for e in events}
    assert ("analysis", "phase") in structured
    assert ("mcp", "call_start") in structured


def test_python_log_mirror_level_is_the_env_knob(monkeypatch, tmp_path):
    events = _mirror_rows(monkeypatch, tmp_path, level_env="debug")
    assert _mirrored(events) == {"debug", "info", "warning", "error"}


def test_python_log_mirror_level_is_the_env_knob_under_a_raised_package_logger(
    monkeypatch, tmp_path
):
    package_logger = logging.getLogger("ivy_lsp")
    previous = package_logger.level
    package_logger.setLevel(logging.INFO)
    try:
        events = _mirror_rows(monkeypatch, tmp_path, level_env="debug")
    finally:
        package_logger.setLevel(previous)
    assert _mirrored(events) == {"debug", "info", "warning", "error"}


def test_python_log_mirror_falls_back_to_warning_on_an_unknown_level(
    monkeypatch, tmp_path
):
    events = _mirror_rows(monkeypatch, tmp_path, level_env="LOUD")
    assert _mirrored(events) == {"warning", "error"}


def test_describe_logging_config_reports_the_mirror_level(monkeypatch):
    from ivy_lsp.infra.observability.core import describe_logging_config

    monkeypatch.delenv("IVY_OBSERVABILITY_LOG_LEVEL", raising=False)
    reset_config()
    assert describe_logging_config()["observability_log_level"] == "WARNING"
    monkeypatch.setenv("IVY_OBSERVABILITY_LOG_LEVEL", "info")
    reset_config()
    assert describe_logging_config()["observability_log_level"] == "INFO"


# --- Repeated messages in the editor's log ---


class _Editor(ServerSetupMixin):
    """A server that keeps the log messages its editor would show."""

    initializing = False

    def __init__(self) -> None:
        self.shown: list[lsp.LogMessageParams] = []

    def window_log_message(self, params: lsp.LogMessageParams) -> None:
        self.shown.append(params)

    def connect_the_log(self) -> None:
        self._install_lsp_log_handler()

    @property
    def messages(self) -> list[str]:
        return [params.message for params in self.shown]


class _LogFile(logging.Handler):
    """Stands for the log file: it keeps each record's text and level."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[int, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.rows.append((record.levelno, self.format(record)))


@pytest.fixture
def clock(monkeypatch):
    """The monotonic clock, which stands still until a test moves ``now``."""
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    return clock


@pytest.fixture
def editor_log(clock):
    """An editor connected to the root logger, and log files on both its sides."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    levels = [handler.level for handler in handlers]
    editor, before, after = _Editor(), _LogFile(), _LogFile()
    root.handlers[:] = [before]
    root.setLevel(logging.INFO)
    try:
        editor.connect_the_log()
        root.addHandler(after)
        yield SimpleNamespace(editor=editor, files=(before, after))
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)
        for handler, its_level in zip(handlers, levels):
            handler.setLevel(its_level)


_log = logging.getLogger("ivy_lsp.repeats")


def _say(text: str, level: int = logging.INFO) -> None:
    _log.log(level, "%s", text)


def test_the_editor_sees_a_repeated_message_once_and_the_file_sees_all(
    clock, editor_log
):
    for _ in range(5):
        _say("parser busy")
        clock.now += 1

    assert editor_log.editor.messages == ["parser busy"]
    for log_file in editor_log.files:
        assert log_file.rows == [(logging.INFO, "parser busy")] * 5


def test_a_message_that_comes_back_later_shows_again_with_its_repeats(
    clock, editor_log
):
    for _ in range(5):
        _say("parser busy")
        clock.now += 1
    clock.now += 60
    _say("parser busy")
    clock.now += 1
    _say("parser busy")

    assert editor_log.editor.messages == [
        "parser busy",
        'parser busy [hidden: "parser busy" repeated 4 times]',
    ]
    for log_file in editor_log.files:
        assert log_file.rows == [(logging.INFO, "parser busy")] * 7


def test_a_message_repeated_without_a_pause_shows_again_each_period(clock, editor_log):
    for _ in range(7):
        _say("parser busy")
        clock.now += 10

    assert editor_log.editor.messages == [
        "parser busy",
        'parser busy [hidden: "parser busy" repeated 5 times]',
    ]


def test_a_message_the_rate_limit_drops_does_not_end_the_period(clock, editor_log):
    _say("parser busy")
    clock.now += 1
    _say("parser busy")
    clock.now += 58.99
    _say("indexing")
    clock.now += 0.01  # a minute after the first message, too soon after this one
    _say("dropped")
    clock.now += 1
    _say("done")

    assert editor_log.editor.messages[2:] == [
        'done [1 other messages suppressed; hidden: "parser busy" repeated 1 time]'
    ]


def test_dropped_messages_are_told_once(clock, editor_log):
    for text in ["shown", "dropped"]:
        _say(text)
    for text in ["next", "last"]:
        clock.now += 1
        _say(text)

    assert editor_log.editor.messages == [
        "shown",
        "next [1 other messages suppressed]",
        "last",
    ]


def test_a_message_that_comes_back_unrepeated_shows_as_it_is(clock, editor_log):
    _say("parser busy")
    clock.now += 60
    _say("parser busy")

    assert (
        editor_log.editor.shown
        == [lsp.LogMessageParams(type=lsp.MessageType.Info, message="parser busy")] * 2
    )


def test_the_next_message_of_any_kind_tells_the_repeats_at_its_own_level(
    clock, editor_log
):
    _say("disk full", logging.ERROR)
    _say("disk full", logging.ERROR)
    clock.now += 59.9
    _say("still inside the period")
    clock.now += 0.1
    _say("indexing")

    info = lsp.MessageType.Info
    assert editor_log.editor.shown[1:] == [
        lsp.LogMessageParams(type=info, message="still inside the period"),
        lsp.LogMessageParams(
            type=info,
            message='indexing [hidden: "disk full" repeated 1 time]',
        ),
    ]


def test_the_three_most_repeated_messages_are_named(clock, editor_log):
    for text, times in [("a", 2), ("b" * 70, 5), ("c\nc", 4), ("d", 3), ("e", 2)]:
        for _ in range(times):
            _say(text)
            clock.now += 1
    clock.now += 60
    _say("next")

    assert editor_log.editor.messages[-1] == (
        f'next [hidden: "{"b" * 60}..." repeated 4 times, '
        '"c c" repeated 3 times, "d" repeated 2 times, '
        "2 other messages repeated 2 times in all]"
    )


def test_two_messages_that_differ_only_late_are_not_repeats(clock, editor_log):
    """Not even past the length at which a shown message is cut."""
    for ending in "ab":
        _say("x" * 9000 + ending)
        clock.now += 1

    assert len(editor_log.editor.shown) == 2


def _fail(text: str, error: Exception) -> None:
    try:
        raise error
    except Exception:
        _log.warning(text, exc_info=True)


def test_another_exception_under_the_same_words_is_not_a_repeat(clock, editor_log):
    """The second round raises the same three again, each with a longer traceback."""
    for error in [ValueError("line 3"), ValueError("line 4"), OSError("line 4")] * 2:
        _fail("parse failed", error)

    assert [message.splitlines()[-1] for message in editor_log.editor.messages] == [
        "ValueError: line 3",
        "ValueError: line 4",
        "OSError: line 4",
    ]


def test_the_same_words_at_another_level_are_not_a_repeat(clock, editor_log):
    for level in [logging.INFO, logging.ERROR] * 2:
        _say("state", level)
        clock.now += 1

    assert [params.type for params in editor_log.editor.shown] == [
        lsp.MessageType.Info,
        lsp.MessageType.Error,
    ]


@pytest.mark.parametrize(
    "other", [{"lineno": 4}, {"pathname": "b/hover.py"}], ids=["line", "file"]
)
def test_the_same_words_from_another_place_are_not_a_repeat(clock, editor_log, other):
    here = {
        "msg": "state",
        "levelno": logging.WARNING,
        "pathname": "a/hover.py",
        "lineno": 3,
    }
    for place in [here, {**here, **other}] * 2:
        _log.handle(logging.makeLogRecord(place))

    assert editor_log.editor.messages == ["state", "state"]


def test_a_message_the_rate_limit_dropped_does_not_count_as_shown(clock, editor_log):
    _say("first")
    _say("parser busy")
    clock.now += 1
    _say("parser busy")

    assert editor_log.editor.messages == [
        "first",
        "parser busy [1 other messages suppressed]",
    ]


def test_a_hidden_repeat_neither_delays_nor_forgets_other_messages(clock, editor_log):
    """It takes no place in the rate limit, and the drop count waits for a reader."""
    _say("parser busy")
    _say("dropped, so close to the last one")
    clock.now += 1
    _say("parser busy")
    _say("next")

    assert editor_log.editor.messages == [
        "parser busy",
        "next [1 other messages suppressed]",
    ]


def test_dropped_and_repeated_messages_are_told_together(clock, editor_log):
    _say("parser busy", logging.WARNING)
    _say("parser busy", logging.WARNING)
    _say("dropped, so close to the last one")
    clock.now += 60
    _say("next")

    assert editor_log.editor.messages[-1] == (
        'next [1 other messages suppressed; hidden: "parser busy" repeated 1 time]'
    )


def test_a_message_that_tells_repeats_keeps_its_traceback(clock, editor_log):
    _say("parser busy")
    clock.now += 1
    _say("parser busy")
    clock.now += 60
    _fail("parse failed", ValueError("line 3"))

    shown = editor_log.editor.shown[-1]
    assert shown.type == lsp.MessageType.Warning
    assert shown.message.startswith("parse failed\nTraceback (most recent call last):")
    assert shown.message.endswith(
        '\nValueError: line 3 [hidden: "parser busy" repeated 1 time]'
    )


def test_a_message_that_tells_repeats_is_still_cut(clock, editor_log):
    _say("parser busy")
    clock.now += 1
    _say("parser busy")
    clock.now += 60
    _say("x" * 9000)

    assert editor_log.editor.messages[-1] == (
        "x" * 8192 + '... [truncated] [hidden: "parser busy" repeated 1 time]'
    )


def test_an_editor_that_logs_while_it_is_sent_a_message_does_not_block(
    clock, editor_log, monkeypatch
):
    """The library logs each message it sends, on the thread that sends it."""
    editor = editor_log.editor
    send = editor.window_log_message

    def _send(params: lsp.LogMessageParams) -> None:
        _say(f"Sending data: {params.message}")
        send(params)

    monkeypatch.setattr(editor, "window_log_message", _send)

    def _talk() -> None:
        _say("parser busy")
        clock.now += 1
        _say("parser busy")
        clock.now += 60
        _say("parser busy")

    talking = threading.Thread(target=_talk, daemon=True)
    talking.start()
    talking.join(timeout=10)

    assert not talking.is_alive()
    assert editor.messages == [
        "parser busy",
        'parser busy [hidden: "parser busy" repeated 1 time]',
    ]


def test_two_threads_that_log_at_once_lose_no_repeat(clock, editor_log):
    """One thread's message is shown, and every other one is counted.

    A logged record reaches ``emit`` under the lock ``logging`` keeps for each
    handler. The threads call ``emit`` itself, so that the lock ``emit`` takes is
    the only one there is. Each lets the other run between any two lines of the
    count, where a repeat would be lost without that lock.
    """
    root = logging.getLogger()
    [handler] = [h for h in root.handlers if isinstance(h, LspLogHandler)]
    record = _log.makeRecord(
        _log.name, logging.WARNING, __file__, 1, "parser busy", (), None
    )
    threads, times = 2, 50
    start = threading.Barrier(threads)

    def _let_the_other_run(frame, event, _arg):
        if frame.f_code.co_filename != handlers.__file__:
            return None
        if event == "line":
            time.sleep(1e-5)
        return _let_the_other_run

    def _worker() -> None:
        start.wait(timeout=10)
        sys.settrace(_let_the_other_run)
        try:
            for _ in range(times):
                handler.emit(record)
        finally:
            sys.settrace(None)

    workers = [threading.Thread(target=_worker, daemon=True) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)
    assert not any(worker.is_alive() for worker in workers)
    clock.now += 60
    _say("next", logging.WARNING)

    repeated = threads * times - 1
    assert editor_log.editor.messages == [
        "parser busy",
        f'next [hidden: "parser busy" repeated {repeated} times]',
    ]


def test_a_task_lost_while_a_line_is_shown_is_logged_too():
    """Python collects it while the handler works, and asyncio logs an error then."""
    script = (
        "import asyncio, gc, logging\n"
        "from ivy_lsp.lsp.lsp_log_handler import LspLogHandler\n"
        "class Editor:\n"
        "    initializing = False\n"
        "    def window_log_message(self, params):\n"
        "        print(params.message.splitlines()[0])\n"
        "class Line:\n"
        "    def __str__(self):\n"
        "        gc.collect()\n"
        "        return 'a line'\n"
        "async def waits_for_nothing():\n"
        "    await asyncio.get_running_loop().create_future()\n"
        "async def main():\n"
        "    gc.disable()\n"
        "    asyncio.ensure_future(waits_for_nothing())\n"
        "    await asyncio.sleep(0)\n"
        "    logging.warning(Line())\n"
        "logging.getLogger().addHandler(LspLogHandler(Editor()))\n"
        "asyncio.run(main())\n"
    )
    child = subprocess.run(
        [sys.executable, "-c", script], stdout=subprocess.PIPE, text=True, timeout=20
    )
    assert child.stdout == "Task was destroyed but it is pending!\na line\n"


# --- A log message the editor cannot be sent ---


@pytest.fixture
def lone_editor(clock):
    """An editor whose log handler is the only one, and a logger that reaches it."""
    editor = _Editor()
    log = logging.Logger("ivy_lsp.lone_editor", logging.INFO)
    log.addHandler(LspLogHandler(editor))
    return SimpleNamespace(editor=editor, log=log)


@pytest.mark.parametrize("level", [logging.INFO, logging.WARNING])
def test_a_log_call_whose_arguments_do_not_fit_is_reported_not_raised(
    level, lone_editor, capsys
):
    lone_editor.log.log(level, "%d files", "three")
    lone_editor.log.log(level, "%d files", 3)

    reported = capsys.readouterr().err
    assert reported.startswith("--- Logging error ---\n")
    assert reported.count("--- Logging error ---") == 1
    assert "TypeError: " in reported
    assert "Message: '%d files'\nArguments: ('three',)\n" in reported
    assert lone_editor.editor.messages == ["3 files"]


def test_a_log_call_that_exhausts_the_stack_raises(lone_editor, capsys):
    """Python's own handlers let this one error through, too."""

    class _Endless:
        def __str__(self) -> str:
            raise RecursionError

    with pytest.raises(RecursionError):
        lone_editor.log.info("%s", _Endless())
    assert capsys.readouterr().err == ""


def _refuse(monkeypatch, editor: _Editor, refused: str, error: Exception) -> list:
    """Let *editor* fail with *error* on the message *refused*; list every try."""
    tried = []
    send = editor.window_log_message

    def _send(params: lsp.LogMessageParams) -> None:
        tried.append(params.message)
        if params.message == refused:
            raise error
        send(params)

    monkeypatch.setattr(editor, "window_log_message", _send)
    return tried


@pytest.mark.parametrize(
    "error",
    [TypeError("no\nfield"), RecursionError("no\ndepth")],
    ids=["type", "depth"],
)
def test_a_message_that_cannot_be_sent_is_named_and_later_ones_are_shown(
    error, lone_editor, monkeypatch, capsys
):
    _refuse(monkeypatch, lone_editor.editor, "two\nlines", error)

    for text in ("before", "two\nlines", "after"):
        lone_editor.log.warning("%s", text)

    assert lone_editor.editor.messages == ["before", "after"]
    assert capsys.readouterr().err == (
        "[ivy-lsp-fallback] a log message was not sent to the editor "
        f"({error!r}): 'two\\nlines'\n"
    )


@pytest.mark.parametrize(
    "error", [BrokenPipeError(32, "Broken pipe"), OSError(5, "I/O error")], ids=repr
)
def test_a_lost_editor_is_named_once_and_sent_nothing_more(
    error, lone_editor, monkeypatch, capsys
):
    tried = _refuse(monkeypatch, lone_editor.editor, "lost", error)

    for text in ("before", "lost", "after"):
        lone_editor.log.warning("%s", text)

    assert tried == ["before", "lost"]
    assert capsys.readouterr().err == (
        "[ivy-lsp-fallback] a log message was not sent to the editor, and no later "
        f"one will be ({error!r}): 'lost'\n"
    )


@pytest.mark.parametrize("stderr", ["closed", "missing", "full"])
def test_an_unsent_message_raises_nothing_when_stderr_is_gone_too(
    stderr, lone_editor, monkeypatch
):
    """It is no logging error either, which would be tried on stderr again."""

    class _Full(io.StringIO):
        def write(self, text: str) -> int:
            raise OSError(28, "No space left on device")

    closed = io.StringIO()
    closed.close()
    stream = {"closed": closed, "missing": None, "full": _Full()}[stderr]
    _refuse(monkeypatch, lone_editor.editor, "refused", TypeError("no field"))
    monkeypatch.setattr(sys, "stderr", stream)
    [handler] = lone_editor.log.handlers
    logging_errors: list = []
    monkeypatch.setattr(handler, "handleError", logging_errors.append)

    for text in ("refused", "after"):
        lone_editor.log.warning("%s", text)

    assert lone_editor.editor.messages == ["after"]
    assert logging_errors == []
