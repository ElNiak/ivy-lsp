"""The files that a cut reply's whole result is kept in, under the Session folder."""

from __future__ import annotations

import os
from pathlib import Path

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability.session import (
    pin_session_id,
    reset_session_logger,
    reset_session_pin,
)
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.tools import whole_result

_SESSION = "cuts-session"


def session_folder(monkeypatch, tmp_path):
    """The body of a ``session`` fixture: formatted replies, and no sidecar.

    Args:
        monkeypatch: The test's ``monkeypatch``.
        tmp_path: The folder the Session folder is made under.

    Yields:
        *tmp_path*.
    """
    for name in list(os.environ):
        if name.startswith(("IVY_LSP_FULL_OUTPUT_", "IVY_LSP_SIDECAR_")) or name in (
            "IVY_LSP_RAW_JSON",
            "IVY_LSP_NO_CONTEXT_BANNER",
            "IVY_LSP_MAX_RESULT_CHARS",
            "IVY_WORKSPACE_ROOT",
            "IVY_SESSION_ID",
        ):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
    old_port = sidecar_client.get_sidecar_port()
    sidecar_client.set_sidecar_port(None)
    reset_config()
    reset_session_logger()
    reset_session_pin()
    pin_session_id(_SESSION)
    yield tmp_path
    sidecar_client.set_sidecar_port(old_port)
    sidecar_client.set_sidecar_host_selection(None, None)
    reset_config()
    reset_session_logger()
    reset_session_pin()


def session_files(tmp_path: Path) -> Path:
    """Return the Session folder that :func:`session_folder` sets, made or not."""
    return tmp_path / "obs" / "sessions" / _SESSION


def kept_files(tmp_path: Path) -> list[Path]:
    """List the whole results kept in the Session folder.

    Args:
        tmp_path: What :func:`session_folder` was given.

    Returns:
        The files, sorted by name; empty when there is no folder.
    """
    folder = session_files(tmp_path)
    return (
        sorted(folder.glob(f"*{whole_result.FILE_INFIX}*.json"))
        if folder.is_dir()
        else []
    )


def closing_line(text: str) -> str:
    """Return what follows the last rule line of a reply's *text*."""
    return text.rsplit("\n\n---\n", 1)[1]
