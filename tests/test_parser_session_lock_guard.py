"""Regression tests for the parser-lock leak in ``ParserSession.__enter__``.

Map #9 ticket 02, defect 2: ``__enter__`` acquires ``_ivy_state_lock`` and then
runs imports and global reads.  If any of those raises, Python never calls
``__exit__``, so the lock stayed held for the life of the process and every
later parse failed with ``TimeoutError``.  These tests induce the failure at
two points and assert the lock is released and a normal parse still works.

Also asserts the ticket 16 ruling 1 rule for ``parser_session.py``: no silent
broad ``except`` handler remains (``_stdlib_path`` logs a WARNING instead).
"""

import logging
import sys
from pathlib import Path

import pytest
from _silent_handlers import find_silent_broad_handlers

from ivy_lsp.core.parsing import parser_session
from ivy_lsp.core.parsing.parser_session import (
    IvyParserWrapper,
    ParserSession,
    _ivy_state_lock,
)

_SOURCE = "#lang ivy1.7\n\ntype cid\n"


@pytest.fixture(autouse=True)
def _release_leaked_lock():
    """Release the lock at teardown if this test leaked it (free at setup)."""
    was_locked = _ivy_state_lock.locked()
    yield
    if _ivy_state_lock.locked() and not was_locked:
        _ivy_state_lock.release()


def _induce_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "ivy.ivy_ast", None)
    return ImportError


def _induce_save(monkeypatch):
    import ivy.ivy_parser as ip

    monkeypatch.delattr(ip, "error_list")
    return AttributeError


@pytest.mark.parametrize(
    "induce", [_induce_import, _induce_save], ids=["import", "save"]
)
def test_enter_failure_releases_lock(monkeypatch, induce):
    with monkeypatch.context() as m:
        exc_type = induce(m)
        with pytest.raises(exc_type):
            with ParserSession(timeout=1.0):
                pytest.fail("__enter__ should have raised")
        assert not _ivy_state_lock.locked()

    result = IvyParserWrapper().parse(_SOURCE, "t.ivy", timeout=1.0)
    assert result.success is True


def test_parser_session_has_no_silent_broad_handlers():
    path = Path(parser_session.__file__).resolve()
    assert find_silent_broad_handlers(str(path)) == []


def test_stdlib_path_logs_warning_on_failure(monkeypatch, caplog):
    import ivy.ivy_utils as iu

    def _boom():
        raise RuntimeError("boom")

    monkeypatch.setattr(iu, "get_std_include_dir", _boom)
    with caplog.at_level(logging.WARNING):
        assert IvyParserWrapper()._stdlib_path("some_module") is None

    def _warnings(logger_name):
        return [
            r.getMessage()
            for r in caplog.records
            if r.name == logger_name and r.levelno == logging.WARNING
        ]

    # The shared helper names the exception; the parser names the module.
    env_text = "\n".join(_warnings("ivy_lsp.core.environment"))
    assert "RuntimeError" in env_text
    assert "boom" in env_text
    assert "some_module" in "\n".join(_warnings(parser_session.logger.name))
