"""A bulk Tier 3 run: its thread, the calls it notifies and the records it logs."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from ivy_lsp.core.semantic import analysis_pipeline as ap
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.infra.observability import LogCategory

BULK_WAIT = 5.0  # seconds: the bound on every wait here


class NotificationLog:
    """Records every notification_callback call."""

    def __init__(self):
        self.calls = []

    def __call__(
        self,
        completed,
        total,
        filepath,
        success,
        *,
        succeeded,
        failed,
        final_counts,
        estimate=None,
        cache_hits=None,
    ):
        self.calls.append(
            SimpleNamespace(
                completed=completed,
                total=total,
                filepath=filepath,
                success=success,
                succeeded=succeeded,
                failed=failed,
                final_counts=final_counts,
                estimate=estimate,
                cache_hits=cache_hits,
            )
        )

    @property
    def finals(self):
        return [c for c in self.calls if c.final_counts is not None]


class AwaitedNotifications:
    """Records every notification_callback call; the finals can be awaited."""

    def __init__(self) -> None:
        self.calls: List[SimpleNamespace] = []
        self._cond = threading.Condition()

    def __call__(
        self,
        completed,
        total,
        filepath,
        success,
        *,
        succeeded,
        failed,
        final_counts,
        estimate,
        cache_hits=None,
    ):
        with self._cond:
            self.calls.append(
                SimpleNamespace(
                    completed=completed,
                    total=total,
                    filepath=filepath,
                    success=success,
                    succeeded=succeeded,
                    failed=failed,
                    final_counts=final_counts,
                    estimate=estimate,
                    cache_hits=cache_hits,
                )
            )
            self._cond.notify_all()

    @property
    def finals(self) -> List[SimpleNamespace]:
        with self._cond:
            return [c for c in self.calls if c.final_counts is not None]

    def wait_finals(self, count: int = 1) -> None:
        with self._cond:
            ok = self._cond.wait_for(
                lambda: sum(c.final_counts is not None for c in self.calls) >= count,
                BULK_WAIT,
            )
        assert ok, f"{count} final notification(s) did not arrive within {BULK_WAIT}s"


class BulkSubmitter:
    """Runs ``run_bulk_tier3`` on its own thread, as both callers do."""

    def __init__(self, pipeline: AnalysisPipeline, files: List[str]) -> None:
        self.cancel = threading.Event()
        self.errors: List[BaseException] = []
        self.thread = threading.Thread(
            target=self._run, args=(pipeline, files), name="bulk-submitter"
        )
        self.thread.daemon = True
        self.thread.start()

    def _run(self, pipeline: AnalysisPipeline, files: List[str]) -> None:
        try:
            pipeline.run_bulk_tier3(files, cancel_event=self.cancel)
        except BaseException as exc:  # reported by join()
            self.errors.append(exc)

    def join(self, timeout: float = BULK_WAIT) -> None:
        """Wait for submission to end; a run still submitting fails the test."""
        self.thread.join(timeout)
        if self.thread.is_alive():
            self.cancel.set()
            self.thread.join(BULK_WAIT)
            pytest.fail(f"run_bulk_tier3 was still submitting after {timeout}s")
        assert self.errors == []


def until(predicate, what: str) -> None:
    """Poll until *predicate* holds.

    Args:
        predicate: Asked every 5 ms.
        what: What did not happen, as the failure says it.

    Raises:
        AssertionError: It did not hold in ``BULK_WAIT`` seconds.
    """
    deadline = time.monotonic() + BULK_WAIT
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"{what} within {BULK_WAIT}s")
        time.sleep(0.005)


@contextmanager
def t3_summary_records():
    """Collect the bulk T3 summary records ``log_phase`` receives.

    Yields:
        The records, filled as they are logged.
    """
    records = []
    real = ap.log_phase

    def spy(logger, **kwargs):
        if kwargs.get("phase") == "compile_bulk" and kwargs["message"].startswith(
            "Bulk T3 compilation finished"
        ):
            records.append(kwargs)
        return real(logger, **kwargs)

    with patch.object(ap, "log_phase", side_effect=spy):
        yield records


@contextmanager
def bulk_records():
    """Collect every ``compile_bulk`` record ``log_phase`` receives.

    Yields:
        The records, filled as they are logged.
    """
    records: List[Dict[str, Any]] = []
    real = ap.log_phase

    def spy(logger, **kwargs):
        if kwargs.get("phase") == "compile_bulk":
            records.append(kwargs)
        return real(logger, **kwargs)

    with patch.object(ap, "log_phase", side_effect=spy):
        yield records


def finished_records(records) -> List[Dict[str, Any]]:
    """Return those of *records* that say a run finished."""
    return [
        r for r in records if r["message"].startswith("Bulk T3 compilation finished")
    ]


def assert_rendered(rec):
    """Assert the record's message renders its dict, at the summary level."""
    data = rec["data"]
    assert rec["message"] == ap.render_bulk_t3_summary(data)
    assert rec["category"] == LogCategory.MILESTONE
    assert rec["level"] == (logging.INFO if data["failed"] == 0 else logging.WARNING)
    for key in (
        "attempted",
        "succeeded",
        "failed",
        "cache_hits",
        "by_cause",
        "duration_s",
    ):
        assert key in data
    assert "cancelled" in data and "total" in data
    assert data["failed"] == sum(data["by_cause"].values())
    assert isinstance(data["duration_s"], float)
