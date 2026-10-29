"""Shared symbol resolution helpers used by multiple LSP feature handlers.

Extracts common patterns for symbol lookup in the file scope and
demand-driven deep parsing that were duplicated across definition.py,
hover.py, call_hierarchy.py, implementation.py, and document_symbols.py.
"""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, Any, FrozenSet, Iterator, List, Optional, Tuple

if TYPE_CHECKING:
    from ivy_lsp.infra.utils.scope_ranking import FileScope


@functools.lru_cache(maxsize=None)
def _reserved_words() -> FrozenSet[str]:
    """Return Ivy's reserved words (``IVY_KEYWORDS``), read once."""
    # Deferred: completion imports the ranking this module's callers use.
    from ivy_lsp.lsp.completion import IVY_KEYWORDS

    return frozenset(IVY_KEYWORDS)


def _candidates(word: str) -> Iterator[str]:
    """Yield *word*, then each suffix left after stripping a leading part."""
    parts = word.split(".")
    for i in range(len(parts)):
        yield ".".join(parts[i:])


def is_reserved(word: str) -> bool:
    """Whether *word* is one of Ivy's reserved words, which name no declaration."""
    return word in _reserved_words()


def _row_key(row: Any) -> Tuple[str, Tuple[int, ...], str]:
    """Return what tells two rows apart: their file, range and name."""
    symbol = getattr(row, "symbol", row)
    return (
        os.path.normpath(getattr(row, "filepath", "") or ""),
        tuple(row.range),
        getattr(symbol, "name", ""),
    )


def _nested_rows(indexer: Any, name: str, scope: "FileScope") -> List[Any]:
    """Return the rows of *name* below the top level of the file scope's files."""
    # Deferred: the indexer module imports far more than this helper needs.
    from ivy_lsp.core.indexer.workspace_indexer import SymbolLocation

    rows: List[Any] = []
    for path in sorted({scope.current, *scope.scope_files}):
        stack = [
            child for top in indexer.get_symbols(path) or [] for child in top.children
        ]
        while stack:
            sym = stack.pop()
            stack.extend(sym.children)
            if sym.name == name:
                rows.append(
                    SymbolLocation(
                        symbol=sym, filepath=sym.file_path or path, range=sym.range
                    )
                )
    return rows


def _cursor_line_rows(indexer: Any, word: str, filepath: str, line: int) -> List[Any]:
    """Return the declaration rows of *filepath* named *word* that start on *line*."""
    # Deferred: the indexer module imports far more than this helper needs.
    from ivy_lsp.core.indexer.workspace_indexer import SymbolLocation
    from ivy_lsp.core.parsing.symbols import STATEMENT_KEYWORDS

    rows: List[Any] = []
    stack = list(reversed(list(indexer.get_symbols(filepath) or [])))
    while stack:
        sym = stack.pop()
        stack.extend(reversed(sym.children))
        if (
            sym.name == word
            and sym.range[0] == line
            and sym.decl_keyword not in STATEMENT_KEYWORDS
        ):
            rows.append(
                SymbolLocation(
                    symbol=sym, filepath=sym.file_path or filepath, range=sym.range
                )
            )
    return rows


def lookup_in_file_scope(
    indexer: Any, word: str, filepath: str, line: int, scope: "FileScope"
) -> List[Any]:
    """Look up *word* for a navigation request, in the file scope first.

    Each candidate name, *word* and then each suffix left after stripping a
    leading part, takes its rows: the indexer's lookup, plus for a plain name
    the rows of that name below the top level of the file scope's files, which
    the lookup leaves out whenever a top-level namesake exists anywhere. A
    reserved word (``IVY_KEYWORDS``) takes no rows. The first candidate with a
    row in the file scope answers with its rows; when none has one, *word*'s
    own rows answer, never a stripped suffix's. The declaration rows of
    *filepath* named *word* that start on *line* are always added, a reserved
    word's included.

    Args:
        indexer: The workspace indexer; one without ``get_symbols`` adds no
            nested or cursor-line rows.
        word: The word under the cursor.
        filepath: The cursor's file.
        line: The cursor's 0-based line.
        scope: The request's file scope.

    Returns:
        The rows, each once by file, range and name.
    """
    reserved = _reserved_words()
    file_rows = hasattr(indexer, "get_symbols")
    own: List[Any] = []
    answer: Optional[List[Any]] = None
    for i, candidate in enumerate(_candidates(word)):
        rows: List[Any] = []
        if candidate not in reserved:
            rows = list(indexer.lookup_symbol(candidate) or [])
            if file_rows and "." not in candidate:
                rows += _nested_rows(indexer, candidate, scope)
        if i == 0:
            own = rows
        if any(scope.contains(r.filepath) for r in rows):
            answer = rows
            break
    rows = own if answer is None else answer
    if file_rows:
        rows = rows + _cursor_line_rows(indexer, word, filepath, line)
    seen = set()
    unique: List[Any] = []
    for row in rows:
        key = _row_key(row)
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def ensure_deep_parsed(indexer: Optional[Any], filepath: str) -> None:
    """Trigger demand-driven deep parse if the indexer supports it.

    No-op if indexer is None or lacks deep_parse_on_demand.
    """
    if indexer is not None and hasattr(indexer, "deep_parse_on_demand"):
        indexer.deep_parse_on_demand(filepath)
