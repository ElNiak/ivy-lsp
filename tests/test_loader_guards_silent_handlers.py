"""Ticket 16 ruling 1 for the files Engine Landing ticket 13 touches.

Whenever a task touches a file, every *silent* broad ``except`` in it becomes a
WARNING with context or a re-raise, and the task's tests assert that none
remain. ``tests/_silent_handlers.py`` is the detector.
"""

from __future__ import annotations

import os

import pytest
from _silent_handlers import find_silent_broad_handlers

pytestmark = pytest.mark.unit

_TOUCHED = [
    ("infra", "utils", "serialization.py"),
    ("lsp", "bulk_orchestrator.py"),
    ("lsp", "index_writer.py"),
    ("mcp", "model_builder.py"),
    ("core", "workspace", "active_workspace.py"),
    ("mcp", "tools", "workflow_state.py"),
    ("core", "workspace", "context.py"),
    ("lsp", "index_builder.py"),
    ("mcp", "tools", "workspace.py"),
    ("mcp", "tools", "analysis.py"),
    ("mcp", "tools", "formatters", "visualization.py"),
]


@pytest.mark.parametrize(
    "relpath", _TOUCHED, ids=["/".join(parts) for parts in _TOUCHED]
)
def test_file_has_no_silent_broad_handlers(relpath):
    path = os.path.join(os.path.dirname(__file__), "..", "ivy_lsp", *relpath)

    assert find_silent_broad_handlers(path) == []
