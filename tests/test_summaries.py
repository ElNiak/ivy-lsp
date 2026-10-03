"""Tests for the shared summary vocabulary and helpers (Engine Landing 20)."""

from __future__ import annotations

import logging

import pytest
from _silent_handlers import find_silent_broad_handlers

from ivy_lsp.core.semantic.summaries import (
    DEGRADATION_CAUSES,
    format_by_cause,
    summary_level,
)

pytestmark = pytest.mark.unit

COMPILE_CAUSES = ("queue_timeout", "compile_error", "crashed", "timed_out", "stale")


def test_degradation_vocabulary_is_closed_and_ordered():
    assert DEGRADATION_CAUSES == (
        "unresolved_include",
        "parse_error",
        "lock_timeout",
        "unreadable",
        "not_attempted",
    )


def test_format_by_cause_follows_vocabulary_order_and_omits_zero():
    digest = format_by_cause(
        {"compile_error": 50, "queue_timeout": 150, "stale": 0}, COMPILE_CAUSES
    )
    assert digest == "queue_timeout 150, compile_error 50"


def test_format_by_cause_empty_is_empty_string():
    assert format_by_cause({}, COMPILE_CAUSES) == ""


def test_format_by_cause_rejects_a_cause_outside_the_vocabulary():
    with pytest.raises(ValueError, match="bogus"):
        format_by_cause({"bogus": 1}, COMPILE_CAUSES)


def test_format_by_cause_rejects_unknown_cause_even_with_zero_count():
    with pytest.raises(ValueError):
        format_by_cause({"bogus": 0}, DEGRADATION_CAUSES)


def test_summary_level_info_when_nothing_failed_else_warning():
    assert summary_level(0) == logging.INFO
    assert summary_level(1) == logging.WARNING
    assert summary_level(200) == logging.WARNING


def test_summaries_has_no_silent_broad_handlers():
    import ivy_lsp.core.semantic.summaries as mod

    assert find_silent_broad_handlers(mod.__file__) == []
