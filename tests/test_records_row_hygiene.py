"""Every events.jsonl row names its writer, and a phase's rows say how it ended.

ivy-lsp-performance 14 (its ticket 04's R3 and R4): a row carries its writer's pid, a
timed phase restores the call id it replaced, and a phase's end row carries the fields
and status its block gave it, with the process's peak resident memory.
"""

from __future__ import annotations

import asyncio
import logging
import os

import pytest

from ivy_lsp.infra.observability import (
    get_session_logger,
    reset_session_logger,
    reset_session_pin,
)
from ivy_lsp.infra.observability.core import (
    LogCategory,
    call_context,
    get_call_id,
    timed_phase,
)
from tests.helpers.session_rows import enable_session_rows, read_rows

_log = logging.getLogger(__name__)


@pytest.fixture(autouse=True)
def _fresh_session_logger():
    yield
    reset_session_logger()
    reset_session_pin()


def test_every_row_names_the_pid_of_the_process_that_wrote_it(monkeypatch, tmp_path):
    events = enable_session_rows(monkeypatch, tmp_path)

    get_session_logger().log_event(
        channel="mcp", event_type="call_start", name="ivy_status", status="started"
    )

    (row,) = read_rows(events)
    assert row["pid"] == os.getpid()


def test_a_phase_leaves_no_call_id_behind_it(monkeypatch, tmp_path):
    events = enable_session_rows(monkeypatch, tmp_path)

    with timed_phase(_log, category=LogCategory.PERFORMANCE, phase="p", name="lone"):
        inside = get_call_id()
    after = get_call_id()

    assert inside is not None and inside.startswith("phase-")
    assert after is None
    assert {row["call_id"] for row in read_rows(events)} == {inside}


def test_a_phase_inside_a_call_keeps_the_calls_id_and_leaves_it_set(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)

    with call_context("call-outer"):
        with timed_phase(
            _log, category=LogCategory.PERFORMANCE, phase="p", name="inner"
        ):
            pass
        after = get_call_id()

    assert after == "call-outer"
    assert {row["call_id"] for row in read_rows(events)} == {"call-outer"}


def test_a_phase_end_row_carries_the_fields_and_status_its_block_gave_it(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)

    with timed_phase(
        _log, category=LogCategory.PERFORMANCE, phase="p", name="deep"
    ) as end:
        end.fields["files_done"] = 3
        end.fields["files_total"] = 7
        end.status = "interrupted"

    start_row, end_row = read_rows(events)
    assert start_row["status"] == "start"
    assert end_row["status"] == "interrupted"
    assert end_row["payload"]["files_done"] == 3
    assert end_row["payload"]["files_total"] == 7


def test_a_phase_end_row_carries_the_processs_peak_resident_memory(
    monkeypatch, tmp_path
):
    events = enable_session_rows(monkeypatch, tmp_path)
    touched = 64 * 2**20

    with timed_phase(_log, category=LogCategory.PERFORMANCE, phase="p", name="alloc"):
        block = bytearray(b"\x01") * touched
        del block

    end_row = read_rows(events)[-1]
    assert end_row["status"] == "ok"
    assert touched <= end_row["payload"]["peak_rss_bytes"] < 2**40


async def test_a_cancelled_phase_writes_its_end_row_and_the_cancel_goes_on(
    monkeypatch, tmp_path
):
    # A start row with no end reads as a hang (04's R1), so a cancel says so.
    events = enable_session_rows(monkeypatch, tmp_path)
    entered = asyncio.Event()

    async def phase_until_cancelled() -> None:
        with timed_phase(
            _log, category=LogCategory.PERFORMANCE, phase="p", name="cut"
        ) as end:
            end.fields["files_done"] = 1
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.ensure_future(phase_until_cancelled())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    end_row = read_rows(events)[-1]
    assert end_row["status"] == "cancelled"
    assert end_row["payload"]["files_done"] == 1
    assert end_row["payload"]["peak_rss_bytes"] > 0
    assert end_row["duration_ms"] >= 0


def test_a_failed_phase_end_row_keeps_its_fields_and_peak_memory(monkeypatch, tmp_path):
    events = enable_session_rows(monkeypatch, tmp_path)

    with pytest.raises(ValueError):
        with timed_phase(
            _log, category=LogCategory.PERFORMANCE, phase="p", name="bad"
        ) as end:
            end.fields["files_done"] = 2
            raise ValueError("boom")

    end_row = read_rows(events)[-1]
    assert end_row["status"] == "error"
    assert end_row["payload"]["error"] == "ValueError"
    assert end_row["payload"]["files_done"] == 2
    assert end_row["payload"]["peak_rss_bytes"] > 0
