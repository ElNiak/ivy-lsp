"""Lexer-based fallback symbol scanner for Ivy source files.

When the full Ivy parser fails (e.g., on incomplete or broken files), this
module extracts symbol declarations using only PLY lexer tokens.  The result
is a degraded but useful ``List[IvySymbol]`` with correct nesting for
``object`` and ``module`` scopes.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.parsing.token_stream import tokenize_ivy

if TYPE_CHECKING:
    from ivy_lsp.core.parsing.token_stream import TokenStream

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Keyword-to-SymbolKind mapping
# ---------------------------------------------------------------------------
# Keys are the PLY token *type* strings emitted by ivy.ivy_lexer.
# Note: ``instance`` maps to ``INSTANTIATE`` in the Ivy lexer grammar.

_KEYWORD_TO_KIND = {
    "TYPE": SymbolKind.Class,
    "OBJECT": SymbolKind.Module,
    "ACTION": SymbolKind.Method,
    "RELATION": SymbolKind.Function,
    "MODULE": SymbolKind.Module,
    "ISOLATE": SymbolKind.Namespace,
    "PROPERTY": SymbolKind.Property,
    "AXIOM": SymbolKind.Property,
    "CONJECTURE": SymbolKind.Property,
    "ALIAS": SymbolKind.Variable,
    "BEFORE": SymbolKind.Method,
    "AFTER": SymbolKind.Method,
    "INSTANTIATE": SymbolKind.Variable,
    "FUNCTION": SymbolKind.Function,
    "INDIV": SymbolKind.Variable,
    "DEFINITION": SymbolKind.Function,
    "VAR": SymbolKind.Variable,
    "INVARIANT": SymbolKind.Property,
    "PARAMETER": SymbolKind.Variable,
    "IMPLEMENT": SymbolKind.Method,
    "DERIVED": SymbolKind.Function,
    "INTERPRET": SymbolKind.TypeParameter,
    "SCHEMA": SymbolKind.Interface,
    "THEOREM": SymbolKind.Property,
    "EXPORT": SymbolKind.Event,
    "IMPORT": SymbolKind.Event,
    "DESTRUCTOR": SymbolKind.Field,
    "CONSTRUCTOR": SymbolKind.EnumMember,
    "AROUND": SymbolKind.Method,
    "ATTRIBUTE": SymbolKind.Constant,
}

# Keywords that open a brace-delimited scope for child symbols.
_SCOPE_OPENERS = {"OBJECT", "MODULE"}

# Keywords that can use ``[label]`` syntax (e.g. ``property [p1] ...``).
_LABEL_KEYWORDS = {"PROPERTY", "AXIOM", "CONJECTURE"}

# Keywords whose name is a dotted path (e.g. ``before foo.step``,
# ``attribute stream_pos.cardinality = 4``).
_DOTTED_NAME_KEYWORDS = {"BEFORE", "AFTER", "IMPLEMENT", "AROUND", "ATTRIBUTE"}

# Keywords that export or import an action: ``export f``, ``export a.b.c``, and
# ``export action f(...)``, which declares ``f`` too. They give the rows Tier 1
# gives (see ``fallback_scan``).
_EXPORT_KEYWORDS = {"EXPORT", "IMPORT"}


# ---------------------------------------------------------------------------
# Tokenizer helper
# ---------------------------------------------------------------------------


def _tokenize(source: str, filename: str = "<string>") -> Tuple[list, Optional[dict]]:
    """Tokenize *source* using the shared ``tokenize_ivy`` entry point.

    Returns ``(tokens, error_info)`` where *error_info* is ``None`` on
    success or ``{"line": int, "message": str}`` when the lexer fails on
    an illegal character.  The token list is always best-effort (partial
    results are returned on failure).
    """
    stream = tokenize_ivy(source, filename)
    return stream.tokens, stream.error_info


# ---------------------------------------------------------------------------
# Name extraction helpers
# ---------------------------------------------------------------------------


def _is_name_token(tok) -> bool:
    """Return True if *tok* can serve as a symbol name component.

    PRESYMBOL is the standard identifier token.  But inside ``before``/
    ``after`` dotted paths, reserved words like ``init``, ``step`` etc.
    can appear as name parts -- we accept any token whose ``.value`` is
    alphanumeric-ish for that purpose.
    """
    if tok.type == "PRESYMBOL":
        return True
    # Reserved words that got their own token type but are really
    # identifiers in a dotted-name context.
    if tok.value and tok.value.isidentifier():
        return True
    return False


def _read_dotted_name(tokens: list, start: int) -> Tuple[Optional[str], int]:
    """Read a potentially dot-separated name starting at *start*.

    Returns ``(name_string, next_index)`` or ``(None, start)`` if no name
    token is found at the start position.
    """
    if start >= len(tokens) or not _is_name_token(tokens[start]):
        return None, start

    parts = [tokens[start].value]
    i = start + 1
    while i + 1 < len(tokens) and tokens[i].type == "DOT":
        next_tok = tokens[i + 1]
        if _is_name_token(next_tok):
            parts.append(next_tok.value)
            i += 2
        else:
            break

    return ".".join(parts), i


def _line_symbol(
    lines: List[str],
    filename: str,
    name: str,
    kind: SymbolKind,
    line_no: int,
    detail_line: Optional[int] = None,
    fallback: str = "",
) -> IvySymbol:
    """Build a row spanning the whole of 1-based *line_no*.

    Its detail is the stripped source line *detail_line* (default *line_no*), or
    *fallback* when that line is past the end of the source.
    """
    line_idx = max(0, line_no - 1)
    line_len = len(lines[line_idx]) if line_idx < len(lines) else 0
    detail_idx = max(0, (detail_line or line_no) - 1)
    return IvySymbol(
        name=name,
        kind=kind,
        range=(line_idx, 0, line_idx, line_len),
        file_path=filename,
        detail=lines[detail_idx].strip() if detail_idx < len(lines) else fallback,
    )


def _nest_dotted_exports(
    symbols: List[IvySymbol],
    dotted_exports: List[Tuple[IvySymbol, Optional[IvySymbol]]],
) -> None:
    """Move a dotted export's row under the object or module its path names.

    Tier 1 nests ``export frame.ack.handle`` under ``frame.ack`` as ``handle``
    whenever the file declares that object, before the export or after it, so
    this runs once the scan is done. A path to an object declared elsewhere
    keeps the row whole at its own scope.

    Args:
        symbols: The scan's root rows, changed in place.
        dotted_exports: Each dotted export's row with the row of the scope it
            was added to (None at the root).
    """
    containers: Dict[str, IvySymbol] = {}

    def index(rows: List[IvySymbol], prefix: str) -> None:
        for row in rows:
            path = f"{prefix}.{row.name}" if prefix else row.name
            if row.kind == SymbolKind.Module:
                containers.setdefault(path, row)
            index(row.children, path)

    index(symbols, "")
    for row, parent in dotted_exports:
        path, leaf = row.name.rsplit(".", 1)
        target = containers.get(path)
        if target is None:
            continue
        # By identity: two rows can be equal field for field.
        siblings = parent.children if parent is not None else symbols
        siblings[:] = [sym for sym in siblings if sym is not row]
        row.name = leaf
        target.children.append(row)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fallback_scan(
    source: str,
    filename: str = "<string>",
    token_stream: Optional["TokenStream"] = None,
) -> Tuple[List[IvySymbol], Optional[dict]]:
    """Extract symbol declarations from Ivy source using lexer tokens only.

    Parameters
    ----------
    source:
        Raw Ivy source text.
    filename:
        File path to attach to every returned symbol.
    token_stream:
        Optional pre-built ``TokenStream``.  When provided, skips
        tokenization (avoids double-tokenizing when the caller already
        has a stream).

    Returns:
    -------
    A tuple ``(symbols, error_info)`` where *symbols* is a list of
    ``IvySymbol`` instances with correct parent/child nesting for
    ``object`` and ``module`` scopes, and *error_info* is ``None`` on
    success or ``{"line": int, "message": str}`` when the lexer
    encountered an illegal character.  If the source is empty or the
    lexer fails completely, ``([], None)`` is returned.
    """
    if not source or not source.strip():
        return [], None

    if token_stream is not None:
        tokens = token_stream.tokens
        error_info = token_stream.error_info
    else:
        try:
            tokens, error_info = _tokenize(source, filename)
        except Exception:
            logger.warning(
                "Lexer failed entirely for %s, returning empty symbol list",
                filename,
                exc_info=True,
            )
            return [], None

    if not tokens:
        return [], error_info

    lines = source.split("\n")
    symbols: List[IvySymbol] = []
    # Stack of (IvySymbol, brace_depth_when_pushed) for nested scopes.
    scope_stack: List[Tuple[IvySymbol, int]] = []
    # Each dotted export's row and its scope's row, nested once the scan is done.
    dotted_exports: List[Tuple[IvySymbol, Optional[IvySymbol]]] = []
    brace_depth = 0
    i = 0

    def attach(sym: IvySymbol) -> Optional[IvySymbol]:
        """Add *sym* to the current scope and return that scope's row (None at the root)."""
        if scope_stack:
            scope_stack[-1][0].children.append(sym)
            return scope_stack[-1][0]
        symbols.append(sym)
        return None

    while i < len(tokens):
        tok = tokens[i]

        # -- Track brace depth ------------------------------------------
        if tok.type == "LCB":
            brace_depth += 1
            i += 1
            continue

        if tok.type == "RCB":
            brace_depth -= 1
            # Pop any scopes that have closed.
            while scope_stack and scope_stack[-1][1] >= brace_depth:
                scope_stack.pop()
            i += 1
            continue

        # -- INCLUDE (special: not in _KEYWORD_TO_KIND) -----------------
        if tok.type == "INCLUDE":
            if i + 1 < len(tokens) and _is_name_token(tokens[i + 1]):
                name = tokens[i + 1].value or ""
                line_idx = max(0, tok.lineno - 1)
                line_len = len(lines[line_idx]) if line_idx < len(lines) else 0
                sym = IvySymbol(
                    name=name,
                    kind=SymbolKind.File,
                    range=(line_idx, 0, line_idx, line_len),
                    file_path=filename,
                    detail="include",
                )
                symbols.append(sym)
                i += 2
            else:
                i += 1
            continue

        # -- EXPORT / IMPORT: the rows Tier 1 gives ----------------------
        # ``export action f(...)`` declares ``f`` as ``action f(...)`` does (a
        # Method row on the action's line) and exports it (an Event row named
        # ``f``); ``export a.b.c`` gives one Event row named by its whole path.
        # An Event row sits on the line of the name it exports, so a two-line
        # ``export`` / ``action f`` puts both rows on the action's line, as Ivy's
        # parser does, and its detail is the line its statement starts on.
        if tok.type in _EXPORT_KEYWORDS:
            j = i + 1
            if j < len(tokens) and tokens[j].type == "ACTION":
                j += 1
                if j < len(tokens) and _is_name_token(tokens[j]):
                    attach(
                        _line_symbol(
                            lines,
                            filename,
                            tokens[j].value,
                            _KEYWORD_TO_KIND["ACTION"],
                            tokens[j - 1].lineno,
                        )
                    )
            exported, after = _read_dotted_name(tokens, j)
            if exported is None:
                i = j
                continue
            event = _line_symbol(
                lines,
                filename,
                exported,
                SymbolKind.Event,
                tokens[j].lineno,
                detail_line=tok.lineno,
            )
            parent = attach(event)
            if "." in exported:
                dotted_exports.append((event, parent))
            i = after
            continue

        # -- Declaration keywords ---------------------------------------
        if tok.type in _KEYWORD_TO_KIND:
            kind = _KEYWORD_TO_KIND[tok.type]
            keyword_str = tok.type.lower()
            line_no = tok.lineno  # 1-based from PLY
            name: Optional[str] = None

            if tok.type in _DOTTED_NAME_KEYWORDS:
                # BEFORE / AFTER / ATTRIBUTE: read dotted name like ``foo.step``
                name, i = _read_dotted_name(tokens, i + 1)
                # ATTRIBUTE: consume ``= value`` to build a richer detail
                if tok.type == "ATTRIBUTE" and name is not None:
                    if i < len(tokens) and tokens[i].type == "EQ":
                        i += 1  # skip EQ
                        if i < len(tokens) and tokens[i].type in (
                            "PRESYMBOL",
                            "STRING",
                        ):
                            i += 1  # skip value token

            elif tok.type in _LABEL_KEYWORDS:
                # PROPERTY / AXIOM / CONJECTURE: may have ``[label]`` or
                # plain ``PRESYMBOL`` name.
                if (
                    i + 3 < len(tokens)
                    and tokens[i + 1].type == "LB"
                    and _is_name_token(tokens[i + 2])
                    and tokens[i + 3].type == "RB"
                ):
                    name = tokens[i + 2].value
                    i += 4
                elif i + 1 < len(tokens) and _is_name_token(tokens[i + 1]):
                    name = tokens[i + 1].value
                    i += 2
                else:
                    i += 1
                    continue

            elif tok.type == "TYPE":
                # TYPE can be followed by PRESYMBOL *or* THIS (inside objects,
                # ``type this`` is a common pattern where ``this`` is a
                # reserved keyword tokenised as THIS).
                if i + 1 < len(tokens) and (
                    tokens[i + 1].type == "PRESYMBOL" or tokens[i + 1].type == "THIS"
                ):
                    name = tokens[i + 1].value
                    i += 2
                else:
                    i += 1
                    continue

            else:
                # Generic: keyword + PRESYMBOL
                if i + 1 < len(tokens) and _is_name_token(tokens[i + 1]):
                    name = tokens[i + 1].value
                    i += 2
                else:
                    i += 1
                    continue

            if name is None:
                continue

            # A row spanning the keyword's line, in the current scope.
            sym = _line_symbol(
                lines, filename, name, kind, line_no, fallback=keyword_str
            )
            attach(sym)

            # Scope-opening keywords push onto the stack.
            if tok.type in _SCOPE_OPENERS:
                scope_stack.append((sym, brace_depth))

            continue

        # -- Unhandled token: skip --------------------------------------
        i += 1

    if dotted_exports:
        _nest_dotted_exports(symbols, dotted_exports)
    return symbols, error_info
