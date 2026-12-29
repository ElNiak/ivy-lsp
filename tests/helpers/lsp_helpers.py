"""Shared LSP test helpers for Ivy LSP tests."""

from __future__ import annotations

from lsprotocol import types as lsp


def parse_to_symbols(source: str, filename: str = "test.ivy"):
    """Parse Ivy source and return a list of IvySymbol objects.

    Args:
        source: Ivy source code string.
        filename: Virtual filename for the parsed content.

    Returns:
        List of IvySymbol objects extracted from the AST.
    """
    from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    wrapper = IvyParserWrapper()
    result = wrapper.parse(source, filename)
    if not result.success:
        # Fall back to fallback scanner
        from ivy_lsp.core.parsing.fallback_scanner import scan_symbols

        return scan_symbols(source, filename)
    return ast_to_symbols(result.ast, filename, source)


def position(line: int, character: int) -> lsp.Position:
    """Create an LSP Position (0-based)."""
    return lsp.Position(line=line, character=character)


def model_with_an_orphaned_tag(path: str, line: int = 1):
    """Return a semantic model in which one line of *path* holds an orphaned RFC tag.

    The model holds one requirement and, on *line* of *path*, a tag that names
    none, so its diagnostics for *path* include ``ivy.rfc.orphanedTag``.

    Args:
        path: The absolute path of the file the tag is in.
        line: The tag's line.

    Returns:
        The ``SemanticModel``.
    """
    from ivy_lsp.core.semantic.model import SemanticModel
    from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement

    model = SemanticModel()
    model.add_node(
        RfcAnnotation(
            id=f"{path}:{line}:0", file=path, line=line, tags=["rfc9000:99.99"]
        )
    )
    model.add_node(
        RfcRequirement(
            id="rfc9000:4.1",
            rfc="RFC9000",
            section="4.1",
            text="senders MUST NOT...",
            level="MUST",
        )
    )
    return model
