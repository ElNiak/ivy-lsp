"""The environment a child Ivy process inherits from a test.

``tests/conftest.py`` names this module in ``pytest_plugins``, so every test file sees
its fixture, ``clean_child_env``.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture
def clean_child_env(monkeypatch):
    """Strip the keys that would steer the child.

    The venv's pytest-cov ``.pth`` starts coverage in any child inheriting
    ``COV_CORE_*`` / ``COVERAGE_*``, and the suite's coverage combine then
    raises INTERNALERROR (as ``test_canonical_ivy_entry.py`` records); a
    plugin option from a live session would steer the child engine.
    Production passes ``env=None`` and inherits; only the test's env changes.
    """
    for key in list(os.environ):
        if key.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE_PLUGIN_OPTION_")):
            monkeypatch.delenv(key)
