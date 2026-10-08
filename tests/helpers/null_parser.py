"""A parser stub for tests: every parse fails without parsing."""

from __future__ import annotations

from ivy_lsp.core.parsing.parser_session import ParseResult


class NullParserAdapter:
    """No-op parser that always returns a failed ParseResult."""

    def parse(self, source: str, filename: str) -> ParseResult:
        """Return a failed ParseResult without parsing."""
        return ParseResult(ast=None, errors=[], success=False, filename=filename)
