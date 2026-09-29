"""Engine Landing ticket 10: the dead stdio bridge and health-state reset are gone.

``ivy_lsp.mcp.bridge`` was a stdio-to-HTTP shim that nothing launches any more,
and ``start_mcp`` reset ``/tmp/ivy-mcp-health-state.json`` on every startup -- a
file no hook writes any more. These tests pin that the module no longer
imports and that startup never touches the health-state path. Ticket 16 ruling
1 pins that ``tool_budgets.py``, whose bridge prose the ticket corrects, holds
no silent broad handler.
"""

from __future__ import annotations

import builtins
import importlib
import os
import sys

import pytest
from _silent_handlers import find_silent_broad_handlers

import ivy_lsp.mcp

pytestmark = pytest.mark.unit

_HEALTH_STATE = "ivy-mcp-health-state"


def test_bridge_module_no_longer_imports(monkeypatch):
    # A cached entry or package attribute would mask the deletion; both are
    # restored at teardown.
    monkeypatch.delitem(sys.modules, "ivy_lsp.mcp.bridge", raising=False)
    monkeypatch.delattr(ivy_lsp.mcp, "bridge", raising=False)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("ivy_lsp.mcp.bridge")


def _recording(original, seen: list[str]):
    """Wrap *original* so its first path-like argument is recorded, then delegate."""

    def recorder(*args, **kwargs):
        if args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.fspath(args[0])
            seen.append(
                path.decode(errors="replace") if isinstance(path, bytes) else path
            )
        return original(*args, **kwargs)

    return recorder


def test_startup_touches_no_health_state_file(tmp_path, monkeypatch):
    from ivy_lsp.mcp.startup import start_mcp

    seen: list[str] = []
    monkeypatch.setattr(os.path, "exists", _recording(os.path.exists, seen))
    monkeypatch.setattr(os.path, "getmtime", _recording(os.path.getmtime, seen))
    monkeypatch.setattr(builtins, "open", _recording(builtins.open, seen))

    start_mcp(workspace_root=str(tmp_path), _return_app=True)

    hits = [p for p in seen if _HEALTH_STATE in p]
    assert not hits, f"start_mcp touched the health-state file: {hits}"


def test_tool_budgets_has_no_silent_broad_handlers():
    path = os.path.join(
        os.path.dirname(__file__), "..", "ivy_lsp", "mcp", "tool_budgets.py"
    )
    findings = find_silent_broad_handlers(path)
    assert findings == [], f"silent broad handlers: {findings}"
