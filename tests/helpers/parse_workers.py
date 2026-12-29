"""The ``parse_workers`` fixture, which ``tests/conftest.py`` loads for every test."""

from __future__ import annotations

import pytest

from ivy_lsp.infra.config import reset_config


@pytest.fixture
def parse_workers(monkeypatch):
    """Set the deep index's worker count for one test.

    Args:
        monkeypatch: The test's ``monkeypatch``.

    Yields:
        A function that takes the count and sets it.
    """

    def _set(count: int) -> None:
        monkeypatch.setenv("IVY_LSP_PARSE_WORKERS", str(count))
        reset_config()

    yield _set
    monkeypatch.delenv("IVY_LSP_PARSE_WORKERS", raising=False)
    reset_config()
