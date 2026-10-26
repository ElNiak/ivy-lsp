"""Every engine process records its footprint each minute and once as it ends.

ivy-lsp-performance 14 (its ticket 04's R3 and R14, constraint 1, and the plan-time ruling
P3): a ``footprint`` row carries current and peak resident memory, CPU user and system
seconds, and the summed memory and count of the process's living descendants; the exit path
takes its sample before it kills the children; a normal return writes the exit row too;
without psutil the row says what it lacks and the server runs on.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import subprocess
import sys
import time

import pytest

import ivy_lsp.__main__ as entry
from ivy_lsp.infra.observability import (
    get_session_logger,
    reset_session_logger,
    reset_session_pin,
)
from ivy_lsp.infra.observability.footprint import (
    FootprintSampler,
    reset_footprint_sampler,
    start_footprint_sampler,
)
from tests.helpers.session_rows import (
    SESSION_ID,
    enable_session_rows,
    read_rows,
    rows_of,
)


@pytest.fixture(autouse=True)
def _fresh_sampler():
    yield
    reset_footprint_sampler()
    reset_session_logger()
    reset_session_pin()


@pytest.fixture
def child():
    """A living spawn child of this process, ended after the test."""
    process = multiprocessing.get_context("spawn").Process(
        target=time.sleep, args=(30,)
    )
    process.start()
    yield process
    if process.is_alive():
        process.kill()
    process.join(5)


def test_a_footprint_row_carries_memory_cpu_and_the_living_descendants(
    monkeypatch, tmp_path, child
):
    events = enable_session_rows(monkeypatch, tmp_path)

    FootprintSampler(get_session_logger()).write("interval")

    (row,) = rows_of(read_rows(events), "footprint", "interval")
    payload = row["payload"]
    assert row["channel"] == "process"
    assert payload["rss_bytes"] > 1024 * 1024
    assert payload["peak_rss_bytes"] >= payload["rss_bytes"] * 0.5
    assert payload["cpu_user_s"] > 0
    assert payload["cpu_system_s"] >= 0
    assert payload["children"] >= 1
    assert payload["children_rss_bytes"] > 0


def test_the_sampler_writes_a_row_each_interval(monkeypatch, tmp_path):
    events = enable_session_rows(monkeypatch, tmp_path)

    sampler = FootprintSampler(get_session_logger(), interval_s=0.05).start()
    time.sleep(0.4)
    sampler.stop()

    assert len(rows_of(read_rows(events), "footprint", "interval")) >= 2


class _Exited(Exception):
    pass


class _OsProxy:
    """The real ``os``, except an ``_exit`` that raises instead of ending the run."""

    def _exit(self, code: int) -> None:
        raise _Exited(code)

    def __getattr__(self, name: str):
        return getattr(os, name)


def test_the_exit_path_takes_its_sample_before_it_kills_the_children(
    monkeypatch, tmp_path, child
):
    events = enable_session_rows(monkeypatch, tmp_path)
    start_footprint_sampler(get_session_logger(), interval_s=3600)
    # The test process has other children too (multiprocessing's resource
    # tracker): the exit row must count exactly what lived before the kill.
    alive = FootprintSampler(get_session_logger()).sample()["children"]
    monkeypatch.setattr(entry, "os", _OsProxy())
    monkeypatch.setattr(
        entry, "kill_all_registered", lambda: child.kill() or child.join(5)
    )
    monkeypatch.setattr(entry, "kill_multiprocessing_children", lambda: None)

    with pytest.raises(_Exited):
        entry._cleanup_and_exit([], 0)

    (row,) = rows_of(read_rows(events), "footprint", "exit")
    assert not child.is_alive()
    assert alive >= 1
    assert row["payload"]["children"] == alive


def test_a_process_that_returns_normally_writes_its_exit_row(tmp_path):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CLAUDE_SESSION_ID", "CLAUDE_CODE_SESSION_ID", "SSLKEYLOGFILE")
    }
    env.update(
        IVY_SESSION_ID=SESSION_ID,
        IVY_OBSERVABILITY_ENABLED="1",
        IVY_OBSERVABILITY_DIR=str(tmp_path / "obs"),
    )
    script = (
        "from ivy_lsp.infra.observability import get_session_logger\n"
        "from ivy_lsp.infra.observability.footprint import start_footprint_sampler\n"
        "start_footprint_sampler(get_session_logger(), interval_s=3600)\n"
    )

    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=60)

    events = tmp_path / "obs" / "sessions" / SESSION_ID / "events.jsonl"
    assert [r["name"] for r in rows_of(read_rows(events), "footprint")] == ["exit"]


def test_without_psutil_a_footprint_row_says_what_it_lacks_and_nothing_raises(
    monkeypatch, tmp_path, caplog
):
    events = enable_session_rows(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "psutil", None)

    with caplog.at_level(logging.WARNING):
        sampler = FootprintSampler(get_session_logger())
    sampler.write("interval")

    (row,) = rows_of(read_rows(events), "footprint", "interval")
    payload = row["payload"]
    assert payload["rss_bytes"] is None
    assert payload["children"] is None
    assert payload["children_rss_bytes"] is None
    assert "psutil" in payload["unavailable"]
    assert payload["peak_rss_bytes"] > 0
    assert [r.levelno for r in caplog.records if "[FOOTPRINT]" in r.getMessage()] == [
        logging.WARNING
    ]
