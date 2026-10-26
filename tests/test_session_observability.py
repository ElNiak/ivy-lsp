"""Tests for session-based observability logging."""

from __future__ import annotations

import hashlib
import json
import logging

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability import (
    _read_session_file,
    get_session_id,
    get_session_id_with_source,
    get_session_logger,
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

_ID_SOURCES = ("IVY_SESSION_ID", "CLAUDE_SESSION_ID", "CLAUDE_CODE_SESSION_ID")


@pytest.fixture(autouse=True)
def _reset_observability_state():
    reset_config()
    reset_session_logger()
    reset_session_pin()
    yield
    reset_config()
    reset_session_logger()
    reset_session_pin()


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


def test_read_session_file_returns_id(tmp_path):
    ws = str(tmp_path / "workspace")
    ws_hash = hashlib.sha256(ws.encode()).hexdigest()[:12]
    session_file = tmp_path / f"ivy-session-{ws_hash}.id"
    session_file.write_text("2026-03-25T1430-abc123\n")

    result = _read_session_file(ws, session_dir=str(tmp_path))
    assert result == "2026-03-25T1430-abc123"


def test_read_session_file_returns_none_when_missing(tmp_path):
    result = _read_session_file("/nonexistent/path", session_dir=str(tmp_path))
    assert result is None


def test_read_session_file_reads_fresh_every_call(tmp_path):
    """No cache (journal map ticket 11, ruling 3): a rewrite is seen at once.

    The 5 s TTL that lived here served a per-event re-resolution; a process
    now pins its id once at startup, so the cache had nothing left to serve.
    """
    ws = str(tmp_path / "workspace")
    ws_hash = hashlib.sha256(ws.encode()).hexdigest()[:12]
    session_file = tmp_path / f"ivy-session-{ws_hash}.id"
    session_file.write_text("first\n")
    assert _read_session_file(ws, session_dir=str(tmp_path)) == "first"

    session_file.write_text("second\n")
    assert _read_session_file(ws, session_dir=str(tmp_path)) == "second"


def test_read_session_file_never_returns_the_unknown_sentinel(tmp_path):
    ws = str(tmp_path / "workspace")
    ws_hash = hashlib.sha256(ws.encode()).hexdigest()[:12]
    (tmp_path / f"ivy-session-{ws_hash}.id").write_text("unknown\n")
    assert _read_session_file(ws, session_dir=str(tmp_path)) is None


def test_read_session_file_per_workspace_isolation(tmp_path):
    ws_a = str(tmp_path / "workspace-a")
    ws_b = str(tmp_path / "workspace-b")
    hash_a = hashlib.sha256(ws_a.encode()).hexdigest()[:12]
    hash_b = hashlib.sha256(ws_b.encode()).hexdigest()[:12]
    (tmp_path / f"ivy-session-{hash_a}.id").write_text("session-a\n")
    (tmp_path / f"ivy-session-{hash_b}.id").write_text("session-b\n")

    assert _read_session_file(ws_a, session_dir=str(tmp_path)) == "session-a"
    assert _read_session_file(ws_b, session_dir=str(tmp_path)) == "session-b"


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
