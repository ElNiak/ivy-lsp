"""68 Q10: eight DEBUG-only broad handlers become WARNING; strict silent mode.

The strict mode of ``_silent_handlers`` counts a DEBUG-only broad handler as
silent unless its log message is exempted. Three handlers stay DEBUG by ruling.
"""

from __future__ import annotations

import logging
import os

import pytest
from _silent_handlers import (
    find_silent_broad_handlers,
    find_silent_broad_handlers_in_source,
)

from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 32 ruling 5 / 68 departure on 20 r3 (per-file builder lines), and 68 Q10's
# two named exemptions in mcp/tools/analysis.py.
_EXEMPT_DEBUG_MESSAGES = (
    "Parse raised for %s",
    "WorkspaceContext reload failed",
    "Staging refresh failed",
)

_FIVE_FILES = [
    "ivy_lsp/core/parsing/tiered_extractor.py",
    "ivy_lsp/mcp/model_builder.py",
    "ivy_lsp/lsp/index_builder.py",
    "ivy_lsp/mcp/tools/analysis.py",
    "ivy_lsp/mcp/tools/quality.py",
]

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
            find_silent_broad_handlers_in_source(_SAMPLE, "<string>", True)  # type: ignore[misc]


@pytest.mark.parametrize("rel", _FIVE_FILES)
def test_strict_scan_of_the_five_files_is_clean(rel):
    assert (
        find_silent_broad_handlers(
            os.path.join(_ROOT, rel),
            strict_debug=True,
            exempt_debug_messages=_EXEMPT_DEBUG_MESSAGES,
        )
        == []
    )


@pytest.mark.parametrize("rel", _FIVE_FILES)
def test_default_scan_of_the_five_files_is_clean(rel):
    assert find_silent_broad_handlers(os.path.join(_ROOT, rel)) == []


class TestTierFailuresWarn:
    def test_tier1_failure_logs_a_warning(self, caplog, monkeypatch):
        ext = TieredExtractor()

        def boom(*a, **k):
            raise RuntimeError("tier-one-boom")

        monkeypatch.setattr(ext, "_try_parser", boom)
        with caplog.at_level(logging.DEBUG):
            ext.extract("object x\n", "/tmp/q10_a.ivy", force_tier=1)
        recs = [r for r in caplog.records if "tier=1 failed" in r.getMessage()]
        assert recs
        assert all(r.levelno == logging.WARNING for r in recs)
        assert "tier-one-boom" in recs[0].getMessage()
        assert "q10_a.ivy" in recs[0].getMessage()

    def test_tier2_failure_logs_a_warning(self, caplog, monkeypatch):
        ext = TieredExtractor(skip_tier1=True)

        def boom(*a, **k):
            raise RuntimeError("tier-two-boom")

        monkeypatch.setattr(ext, "_try_lexer", boom)
        with caplog.at_level(logging.DEBUG):
            ext.extract("object x\n", "/tmp/q10_b.ivy")
        recs = [r for r in caplog.records if "tier=2 failed" in r.getMessage()]
        assert recs
        assert all(r.levelno == logging.WARNING for r in recs)
        assert "tier-two-boom" in recs[0].getMessage()
