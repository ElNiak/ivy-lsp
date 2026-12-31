"""One source read by the three requirement producers: Ivy's parser, lexer, pattern.

The parser's reading walks Ivy's syntax tree, the lexer's its lexer's tokens, and the
pattern's a regular expression's tokens, which the light extractor falls back to when
Ivy's lexer refuses the text.
"""

from __future__ import annotations

from types import SimpleNamespace

from ivy_lsp.core.analysis.lexer_requirement_extractor import extract_requirements_lexer
from ivy_lsp.core.analysis.light_mode_extractor import extract_requirements_light
from ivy_lsp.core.analysis.requirement_extractor import extract_requirements_full
from ivy_lsp.core.analysis.requirement_graph import RequirementNode, StateWrite
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

FILENAME = "requirement_tiers.ivy"
TIERS = ("ast", "lexer", "regex")


def requirements_and_writes(
    source: str, tier: str
) -> tuple[list[RequirementNode], list[StateWrite]]:
    """Return the requirements and the assignments one producer reads in *source*.

    Args:
        source: The whole text of an Ivy file.
        tier: ``"ast"``, ``"lexer"`` or ``"regex"``.

    Returns:
        The rows, each stamped with *tier*, and the assignments, in the producer's
        order.

    Raises:
        AssertionError: Ivy's parser refuses the text, or a row carries another tier.
    """
    if tier == "ast":
        result = IvyParserWrapper().parse(source, FILENAME)
        assert result.success, f"Parse failed: {result.errors}"
        rows, writes = extract_requirements_full(result.ast, FILENAME, source)
    elif tier == "lexer":
        rows, writes = extract_requirements_lexer(source, FILENAME)
    else:
        # A token stream that carries a lexer error sends the light extractor to its
        # pattern tokens.
        refused = SimpleNamespace(error_info="refused")
        rows, writes = extract_requirements_light(
            source, FILENAME, token_stream=refused
        )
    assert {row.extraction_tier for row in rows} <= {tier}
    return rows, writes


def requirement_rows(source: str, tier: str) -> list[RequirementNode]:
    """Return the requirements of :func:`requirements_and_writes` alone."""
    return requirements_and_writes(source, tier)[0]
