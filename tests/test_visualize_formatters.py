"""Ticket 16 ruling 1 for engine-landing 55: no silent broad handler in its files.

Every source file 55 touches must hold no *silent* broad ``except`` (one that
neither logs at WARNING or above nor raises; DEBUG-only handlers are exempt).
"""

from __future__ import annotations

import os

import pytest

from tests._silent_handlers import find_silent_broad_handlers


class TestNoSilentBroadHandlers:
    """Ticket 16 ruling 1: no silent broad ``except`` in a file 55 touches."""

    @pytest.mark.parametrize(
        "relpath",
        [
            ("mcp", "tools", "visualization.py"),
            ("lsp", "visualization.py"),
            ("lsp", "viz_graphs.py"),
            ("mcp", "tools", "formatters", "visualization.py"),
            ("mcp", "tools", "formatters", "__init__.py"),
        ],
        ids=[
            "mcp/tools/visualization.py",
            "lsp/visualization.py",
            "lsp/viz_graphs.py",
            "formatters/visualization.py",
            "formatters/__init__.py",
        ],
    )
    def test_file_has_no_silent_broad_handlers(self, relpath):
        path = os.path.join(os.path.dirname(__file__), "..", "ivy_lsp", *relpath)
        assert find_silent_broad_handlers(path) == []
