"""A RuntimeError in tier 1 or 2 is a warning; the detector's strict mode.

The strict mode of ``_silent_handlers`` counts a DEBUG-only broad handler as
silent unless its log message is exempted. ``tests/test_silent_handlers.py``
says which source files are read that way.
"""

from __future__ import annotations

import logging

import pytest
from _silent_handlers import find_silent_broad_handlers_in_source

from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

_SAMPLE = """
import logging

logger = logging.getLogger(__name__)


def a():
    try:
        pass
    except Exception:  # DEBUG-ONLY
        logger.debug("plain debug", exc_info=True)


def b():
    try:
        pass
    except Exception:  # EXEMPT
        logger.debug("exempt me")


def c():
    try:
        pass
    except Exception:  # WARNING
        logger.warning("loud")


def d():
    try:
        pass
    except Exception:  # SILENT
        pass
"""


def _line(tag: str) -> int:
    for i, line in enumerate(_SAMPLE.splitlines(), start=1):
        if f"# {tag}" in line:
            return i
    raise AssertionError(tag)


def _found(**kw) -> set[int]:
    return {n for n, _ in find_silent_broad_handlers_in_source(_SAMPLE, **kw)}


class TestStrictKeyword:
    def test_default_does_not_report_debug_only(self):
        assert _found() == {_line("SILENT")}

    def test_strict_reports_debug_only(self):
        assert _found(strict_debug=True) == {
            _line("DEBUG-ONLY"),
            _line("EXEMPT"),
            _line("SILENT"),
        }

    def test_strict_honours_message_keyed_exemption(self):
        found = _found(strict_debug=True, exempt_debug_messages=("exempt me",))
        assert found == {_line("DEBUG-ONLY"), _line("SILENT")}

    def test_strict_never_reports_warning_handler(self):
        assert _line("WARNING") not in _found(strict_debug=True)

    def test_exemption_without_strict_changes_nothing(self):
        assert _found(exempt_debug_messages=("exempt me",)) == {_line("SILENT")}

    def test_keywords_are_keyword_only(self):
        with pytest.raises(TypeError):
            find_silent_broad_handlers_in_source(  # type: ignore[misc]
                _SAMPLE, "<string>", True
            )


class TestTierFailuresWarn:
    def test_tier1_failure_logs_a_warning(self, caplog, monkeypatch):
        ext = TieredExtractor()

        def boom(*a, **k):
            raise RuntimeError("tier-one-boom")

        monkeypatch.setattr(ext, "_try_parser", boom)
        with caplog.at_level(logging.DEBUG):
            ext.extract("object x\n", "/tmp/broken_a.ivy", force_tier=1)
        recs = [r for r in caplog.records if "tier=1 failed" in r.getMessage()]
        assert recs
        assert all(r.levelno == logging.WARNING for r in recs)
        assert "tier-one-boom" in recs[0].getMessage()
        assert "broken_a.ivy" in recs[0].getMessage()

    def test_tier2_failure_logs_a_warning(self, caplog, monkeypatch):
        ext = TieredExtractor(skip_tier1=True)

        def boom(*a, **k):
            raise RuntimeError("tier-two-boom")

        monkeypatch.setattr(ext, "_try_lexer", boom)
        with caplog.at_level(logging.DEBUG):
            ext.extract("object x\n", "/tmp/broken_b.ivy")
        recs = [r for r in caplog.records if "tier=2 failed" in r.getMessage()]
        assert recs
        assert all(r.levelno == logging.WARNING for r in recs)
        assert "tier-two-boom" in recs[0].getMessage()
