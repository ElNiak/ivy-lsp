"""Shared symbol resolution helpers used by multiple LSP feature handlers.

Extracts common patterns for symbol lookup with dotted fallback and
demand-driven deep parsing that were duplicated across definition.py,
hover.py, call_hierarchy.py, implementation.py, and document_symbols.py.
"""

from __future__ import annotations

from typing import Any, List, Optional


def lookup_with_dotted_fallback(indexer: Any, word: str) -> List[Any]:
    """Look up a symbol with progressive dotted suffix fallback.

    Tries the full word first, then progressively strips leading
    dot-separated components until a match is found.

    Example: "quic.frame.type" tries "quic.frame.type", then
    "frame.type", then "type".
    """
    results = indexer.lookup_symbol(word)
    if not results and "." in word:
        parts = word.split(".")
        for i in range(1, len(parts)):
            suffix = ".".join(parts[i:])
            results = indexer.lookup_symbol(suffix)
            if results:
                break
    return results


def lookup_with_cursor_line(
    indexer: Any, word: str, filepath: str, line: int
) -> List[Any]:
    """Look up *word*, adding the declaration rows of *filepath* on *line*.

    The lookup reads only top-level rows whenever a top-level row of the name
    exists anywhere, so a nested declaration under the cursor can be missing
    from its results. This adds, once each, the declaration rows of the
    cursor's file whose range starts on the cursor's line and whose name is
    *word*, so that ``rank_label_rows`` can put the cursor's own first.

    Args:
        indexer: The workspace indexer; one without ``get_symbols`` adds none.
        word: The word under the cursor.
        filepath: The cursor's file.
        line: The cursor's 0-based line.

    Returns:
        The lookup's results, then the cursor line's declaration rows they lack.
    """
    results = list(lookup_with_dotted_fallback(indexer, word) or [])
    if not hasattr(indexer, "get_symbols"):
        return results

    # Deferred: the indexer module imports far more than this helper needs.
    from ivy_lsp.core.indexer.workspace_indexer import SymbolLocation
    from ivy_lsp.core.parsing.symbols import STATEMENT_KEYWORDS

    known = {id(getattr(r, "symbol", r)) for r in results}
    stack = list(reversed(list(indexer.get_symbols(filepath) or [])))
    while stack:
        sym = stack.pop()
        stack.extend(reversed(sym.children))
        if (
            sym.name == word
            and sym.range[0] == line
            and sym.decl_keyword not in STATEMENT_KEYWORDS
            and id(sym) not in known
        ):
            known.add(id(sym))
            results.append(
                SymbolLocation(
                    symbol=sym, filepath=sym.file_path or filepath, range=sym.range
                )
            )
    return results


def ensure_deep_parsed(indexer: Optional[Any], filepath: str) -> None:
    """Trigger demand-driven deep parse if the indexer supports it.

    No-op if indexer is None or lacks deep_parse_on_demand.
    """
    if indexer is not None and hasattr(indexer, "deep_parse_on_demand"):
        indexer.deep_parse_on_demand(filepath)
