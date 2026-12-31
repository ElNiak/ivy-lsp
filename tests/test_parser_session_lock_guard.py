"""Regression tests for the parser-lock leak in ``ParserSession.__enter__``.

Map #9 ticket 02, defect 2: ``__enter__`` acquires ``_ivy_state_lock`` and then
runs imports and global reads.  If any of those raises, Python never calls
``__exit__``, so the lock stayed held for the life of the process and every
later parse failed with ``TimeoutError``.  These tests induce the failure at
two points and assert the lock is released and a normal parse still works.
"""

import logging
import sys

import pytest

from ivy_lsp.core.parsing import parser_session
from ivy_lsp.core.parsing.parser_session import (
    IvyParserWrapper,
    ParserSession,
    _ivy_state_lock,
    parser_lock_holder,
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
        assert parser_lock_holder() is None

    result = IvyParserWrapper().parse(_SOURCE, "t.ivy", timeout=1.0)
    assert result.success is True


def test_stdlib_path_logs_warning_on_failure(monkeypatch, caplog):
    import ivy.ivy_utils as iu

    def _boom():
        raise RuntimeError("boom")

    monkeypatch.setattr(iu, "get_std_include_dir", _boom)
    with caplog.at_level(logging.WARNING):
        source = "#lang ivy1.7\n\ninclude some_module\n"
        result = IvyParserWrapper().parse(source, "t.ivy")
    assert result.success is False
    assert "module some_module.ivy not found" in str(result.errors[0])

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
