"""Read the rows a session's ``events.jsonl`` holds, in a test's own folder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability import reset_session_logger, reset_session_pin

SESSION_ID = "rows-under-test"


def enable_session_rows(
    monkeypatch: Any, tmp_path: Path, *, debug_log: bool = False
) -> Path:
    """Turn the session logger on under ``tmp_path`` and return its events file.

    Args:
        monkeypatch: pytest's monkeypatch fixture, which undoes every variable.
        tmp_path: the test's folder; the rows go under ``tmp_path/obs``.
        debug_log: whether ``IVY_LSP_DEBUG_LOG`` is set as well.

    Returns:
        The path of the session's ``events.jsonl``, which need not exist yet.
    """
    for var in ("CLAUDE_SESSION_ID", "CLAUDE_CODE_SESSION_ID"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("IVY_SESSION_ID", SESSION_ID)
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "1")
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    if debug_log:
        monkeypatch.setenv("IVY_LSP_DEBUG_LOG", "1")
    else:
        monkeypatch.delenv("IVY_LSP_DEBUG_LOG", raising=False)
    reset_config()
    reset_session_logger()
    reset_session_pin()
    return tmp_path / "obs" / "sessions" / SESSION_ID / "events.jsonl"


def read_rows(events_file: Path) -> list[dict[str, Any]]:
    """Return every row of ``events_file``, oldest first; none if it is absent."""
    if not events_file.exists():
        return []
    lines = events_file.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def rows_of(
    rows: list[dict[str, Any]], event_type: str, name: str | None = None
) -> list[dict[str, Any]]:
    """Return the rows of one event type, and of one name when given."""
    return [
        row
        for row in rows
        if row.get("event_type") == event_type
        and (name is None or row.get("name") == name)
    ]
