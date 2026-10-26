"""A call's waits are split from its compute, whichever thread its work runs in.

ivy-lsp-performance 14 (its ticket 04's R6 and R13): a context-copying executor runs each
job in its submitter's context and adds the job's queue wait to the submitter's waits; the
parser lock's wait adds to the running scope and every scope around it; a phase's end row
carries its parser-lock wait.
"""

from __future__ import annotations

import logging
import threading
import time

import pytest

from ivy_lsp.core.parsing.parser_session import ParserSession
from ivy_lsp.infra.observability import reset_session_logger, reset_session_pin
from ivy_lsp.infra.observability.core import (
    ContextCopyingExecutor,
    LogCategory,
    call_context,
    get_call_id,
    timed_phase,
    waits_scope,
)
from tests.helpers.session_rows import enable_session_rows, read_rows

_log = logging.getLogger(__name__)
_HELD_S = 0.3


@pytest.fixture(autouse=True)
def _fresh_session_logger():
    yield
    reset_session_logger()
    reset_session_pin()


def _hold_parser_lock_for(seconds: float) -> threading.Thread:
    """Hold the parser lock on another thread for ``seconds``; return once it is held."""
    held = threading.Event()

    def hold() -> None:
        with ParserSession(holder="test-holder"):
            held.set()
            time.sleep(seconds)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait(5)
    return thread


def test_a_job_runs_with_the_call_id_of_the_code_that_submitted_it():
    with ContextCopyingExecutor(max_workers=1) as pool:
        with call_context("call-submitter"):
            seen = pool.submit(get_call_id).result(5)

    assert seen == "call-submitter"


def test_a_jobs_queue_wait_adds_to_its_submitters_executor_wait():
    release = threading.Event()
    with ContextCopyingExecutor(max_workers=1) as pool:
        blocker = pool.submit(release.wait, 5)
        with waits_scope() as waits:
            queued = pool.submit(lambda: None)
            time.sleep(_HELD_S)
            release.set()
            queued.result(5)
        blocker.result(5)

    assert waits.executor_ms >= _HELD_S * 1000 * 0.8


def test_a_parser_lock_wait_adds_to_the_running_scope_and_every_scope_around_it():
    holder = _hold_parser_lock_for(_HELD_S)
    with waits_scope() as outer:
        with waits_scope() as inner:
            with ParserSession(holder="test-waiter"):
                pass
    holder.join(5)

    assert inner.parser_lock_ms >= _HELD_S * 1000 * 0.5
    assert outer.parser_lock_ms == pytest.approx(inner.parser_lock_ms)


def test_a_phase_end_row_carries_its_parser_lock_wait(monkeypatch, tmp_path):
    events = enable_session_rows(monkeypatch, tmp_path)

    holder = _hold_parser_lock_for(_HELD_S)
    with timed_phase(_log, category=LogCategory.PERFORMANCE, phase="p", name="locked"):
        with ParserSession(holder="test-waiter"):
            pass
    holder.join(5)

    end_row = read_rows(events)[-1]
    assert end_row["payload"]["parser_lock_ms"] >= _HELD_S * 1000 * 0.5
