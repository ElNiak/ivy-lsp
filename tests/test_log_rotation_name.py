"""The engine names its own log as the launcher would (journal map ticket 18).

``start-ivy-server.sh`` names the main log ``ivy-<mode>-<ts>-<pid>.log`` and
hands it over as ``IVY_LSP_LOG_FILE``. A spawn with no environment -- Serena's
``IvyLanguageServer`` -- reaches ``_setup_log_rotation``'s fallback, which
used to write ``ivy-lsp.log`` (19 of 24 measured session directories, 33.5
MB). Ticket 10's landing assumption: the fallback uses the launcher's name,
so every session directory reads the same way.
"""

from __future__ import annotations

import logging
import os
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path
from unittest.mock import patch

import pytest

from ivy_lsp.__main__ import _launcher_style_log_name, _setup_log_rotation
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability import reset_session_logger, reset_session_pin

_NAME = re.compile(r"^ivy-(mcp|lsp)-\d{4}-\d{2}-\d{2}T\d{6}-\d+\.log$")


@pytest.fixture(autouse=True)
def _reset():
    reset_config()
    reset_session_logger()
    reset_session_pin()
    yield
    reset_config()
    reset_session_logger()
    reset_session_pin()


def _rotation_handlers() -> list[RotatingFileHandler]:
    return [
        h for h in logging.getLogger().handlers if isinstance(h, RotatingFileHandler)
    ]


def _setup_and_remove(monkeypatch, tmp_path, argv: list[str]) -> str:
    monkeypatch.delenv("IVY_LSP_LOG_FILE", raising=False)
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    monkeypatch.setenv("IVY_SESSION_ID", "session-name")
    before = set(map(id, _rotation_handlers()))
    with patch("sys.argv", argv):
        path = _setup_log_rotation()
    for handler in _rotation_handlers():
        if id(handler) not in before:
            logging.getLogger().removeHandler(handler)
            handler.close()
    return path


def test_the_fallback_name_matches_the_launcher_for_mcp(monkeypatch, tmp_path):
    path = _setup_and_remove(monkeypatch, tmp_path, ["ivy_lsp", "--mcp"])
    session_dir = tmp_path / "obs" / "sessions" / "session-name"
    assert path.startswith(str(session_dir) + "/")
    name = path[len(str(session_dir)) + 1 :]
    assert _NAME.match(name), name
    assert name.startswith("ivy-mcp-")
    assert not (session_dir / "ivy-lsp.log").exists()


def test_the_fallback_name_matches_the_launcher_for_lsp(monkeypatch, tmp_path):
    path = _setup_and_remove(monkeypatch, tmp_path, ["ivy_lsp"])
    name = path.rsplit("/", 1)[1]
    assert _NAME.match(name), name
    assert name.startswith("ivy-lsp-")
    assert name != "ivy-lsp.log"


def test_an_explicit_log_file_still_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("IVY_LSP_LOG_FILE", str(tmp_path / "given.log"))
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    before = set(map(id, _rotation_handlers()))
    with patch("sys.argv", ["ivy_lsp", "--mcp"]):
        path = _setup_log_rotation()
    for handler in _rotation_handlers():
        if id(handler) not in before:
            logging.getLogger().removeHandler(handler)
            handler.close()
    assert path == str(tmp_path / "given.log")


def test_an_unresolved_session_logs_to_the_tempdir_and_names_no_session_dir(
    monkeypatch, tmp_path
):
    """Journal map ticket 11, ruling 4: no ``sessions/unknown/``, ever."""
    import tempfile

    for var in ("IVY_SESSION_ID", "CLAUDE_SESSION_ID", "CLAUDE_CODE_SESSION_ID"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("IVY_LSP_LOG_FILE", raising=False)
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    before = set(map(id, _rotation_handlers()))
    with patch("sys.argv", ["ivy_lsp", "--mcp"]):
        path = _setup_log_rotation()
    for handler in _rotation_handlers():
        if id(handler) not in before:
            logging.getLogger().removeHandler(handler)
            handler.close()
    assert path == str(Path(tempfile.gettempdir()) / f"ivy-lsp-{os.getpid()}.log")
    assert not (tmp_path / "obs").exists()
    Path(path).unlink(missing_ok=True)


def test_the_name_is_the_launchers_format():
    with patch("sys.argv", ["ivy_lsp", "--mcp"]):
        assert _NAME.match(_launcher_style_log_name())
    with patch("sys.argv", ["ivy_lsp", "--lsp-only"]):
        assert _launcher_style_log_name().startswith("ivy-lsp-")
