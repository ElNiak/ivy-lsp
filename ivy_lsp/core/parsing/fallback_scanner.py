"""Lexer-based fallback symbol scanner for Ivy source files.

When the full Ivy parser fails (e.g., on incomplete or broken files), this
module extracts symbol declarations using only PLY lexer tokens.  The result
is a degraded but useful ``List[IvySymbol]`` with correct nesting for
``object`` and ``module`` scopes. A declaration that writes its own name with
dots (``relation a.r``) is named by the whole name and, where Ivy's parser
accepts the form, nested where Ivy's parser nests it; a dotted ``export`` or
``import`` (``import lower.send``) is nested by the same rule. A ``var`` inside an
action's, a monitor's or an ``implement``'s body is a local variable and gets no
row, as Ivy's parser gives it none. A ``variant this of B`` gives the row Ivy's
parser gives its scope's sort, keyword ``variant`` and detail ``of B``, from which
the method calls read each sort's variants
(``reference_extraction.variants_from_rows``); a struct's fields give no row.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.statements import DECLARATION_MODIFIERS
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.parsing.token_stream import closing_bracket, tokenize_ivy
from ivy_lsp.infra.observability import get_logger

if TYPE_CHECKING:
    from ivy_lsp.core.parsing.token_stream import TokenStream

logger = get_logger(__name__)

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

# Keywords of the property family, named by a ``[label]`` (``property [p1] ...``) as
# Ivy's parser names them. Unlabelled, a ``theorem`` is followed by its own name
# (``theorem t = ...``); the other four begin a formula, whose first name declares
# nothing, so they give no row.
_LABEL_KEYWORDS = {"PROPERTY", "AXIOM", "CONJECTURE", "INVARIANT", "THEOREM"}

# Keywords whose declaration may open a body of statements (``action f = {``,
# ``after init {``): a ``var`` inside one is a local variable (see
# ``_opens_statement_body``).
_STATEMENT_BODY_KEYWORDS = {"ACTION", "BEFORE", "AFTER", "AROUND", "IMPLEMENT"}

# Keywords whose name is a dotted path (e.g. ``before foo.step``,
# ``attribute stream_pos.cardinality = 4``).
_DOTTED_NAME_KEYWORDS = {"BEFORE", "AFTER", "IMPLEMENT", "AROUND", "ATTRIBUTE"}

# Keywords that export or import an action: ``export f``, ``export a.b.c``, and
# ``export action f(...)``, which declares ``f`` too. They give the rows Tier 1
# gives (see ``fallback_scan``).
_EXPORT_KEYWORDS = {"EXPORT", "IMPORT"}

# Keywords after which Ivy's parser accepts a dotted declared name (``relation a.r``):
# the scan reads the whole name and nests the row where Ivy's parser does (see
# ``_nest_dotted_rows``). ``instance`` lexes as INSTANTIATE; ``instantiate``
# lexes the same and declares a name where a ``:`` follows (``instantiate a.i : m``);
# elsewhere it names the module it instantiates, so it keeps its first part.
_NESTED_DOTTED_KEYWORDS = {
    "RELATION",
    "FUNCTION",
    "DERIVED",
    "DEFINITION",
    "INSTANTIATE",
    "SCHEMA",
}

# Keywords after which Ivy's parser rejects a dotted name (``action o.c``): the scan
# reads the whole name and keeps the row at its own scope, as the regular-expression
# scan does. ``type`` reads its dotted name in its own branch.
_WHOLE_DOTTED_KEYWORDS = {
    "ACTION",
    "OBJECT",
    "MODULE",
    "ISOLATE",
    "INDIV",
    "PARAMETER",
    "DESTRUCTOR",
    "VAR",
    "ALIAS",
}

# Keywords Ivy's parser lets name several things, a comma between them
# (``individual a, b : t``): each name gets a row. It refuses a list after any other.
# ``instantiate``, the other spelling of ``instance``, lists modules where no ``:``
# follows (``instantiate m(t), n(t)``), so it is no word of these: see
# :func:`declares_names`.
LISTING_WORDS = frozenset(
    "relation function individual var destructor constructor derived instance".split()
)

# Row kinds a dotted name prefers to nest under when several rows share its prefix,
# as Ivy's parser's rows do: an object, module or isolate row over a ``type`` of one
# name.
_CONTAINER_KINDS = {SymbolKind.Module, SymbolKind.Namespace}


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


def _after_parentheses(tokens: list, start: int) -> int:
    """Return the index after the ``)`` that closes the ``(`` at *start*."""
    depth = 0
    for i in range(start, len(tokens)):
        if tokens[i].type == "LPAREN":
            depth += 1
        elif tokens[i].type == "RPAREN":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(tokens)


def _opens_statement_body(tokens: list, start: int) -> bool:
    """Return True if a declaration's header from *start* ends where its body opens.

    The header may hold a parameter list, ``returns (...)`` and ``=``; a body opens
    only at a ``{`` right after them. An action declared with no body
    (``action c(x:t)``) opens none, so a later object's ``{`` is not read as its
    body.

    Args:
        tokens: The file's tokens.
        start: The index of the token after the declared name.

    Returns:
        True when the token after the header is ``{``.
    """
    i = start
    if i < len(tokens) and tokens[i].type == "LPAREN":
        i = _after_parentheses(tokens, i)
    if (
        i + 1 < len(tokens)
        and tokens[i].type == "RETURNS"
        and tokens[i + 1].type == "LPAREN"
    ):
        i = _after_parentheses(tokens, i + 1)
    if i < len(tokens) and tokens[i].type == "EQ":
        i += 1
    return i < len(tokens) and tokens[i].type == "LCB"


def statement_body_spans(stream: "TokenStream") -> List[Tuple[int, int]]:
    """Find the bodies of a file's actions, monitors and implements.

    A ``var`` inside one is a local variable. A body that nothing closes, as in a
    text being typed, runs to the end of the text.

    Args:
        stream: The file's tokens, Ivy's lexer's or those read by pattern.

    Returns:
        For each body, the offset of its ``{`` and of the ``}`` that closes it.
    """
    tokens = stream.tokens
    spans = []
    for i, tok in enumerate(tokens):
        if tok.type not in _STATEMENT_BODY_KEYWORDS:
            continue
        name, after = _read_dotted_name(tokens, i + 1)
        if name is None or not _opens_statement_body(tokens, after):
            continue
        opening = next(j for j in range(after, len(tokens)) if tokens[j].type == "LCB")
        closing = closing_bracket(tokens, opening)
        end = len(stream.source) if closing is None else tokens[closing].lexpos
        spans.append((tokens[opening].lexpos, end))
    return spans


# ---------------------------------------------------------------------------
# Declaration keyword helpers
# ---------------------------------------------------------------------------

# A declaration token's type is its written keyword in capitals, except these.
# ``instance`` and its other spelling ``instantiate`` share one token and one word.
_TOKEN_TYPE_TO_WRITTEN_KEYWORD = {"INDIV": "individual", "INSTANTIATE": "instance"}

# Keywords whose declaration is derived when an ``=`` body follows its signature.
_DEFINABLE_KEYWORDS = frozenset({"RELATION", "FUNCTION"})


def _after_brackets(tokens: list, start: int) -> int:
    """Return the index after the ``]`` that closes the ``[`` at *start*."""
    depth = 0
    for i in range(start, len(tokens)):
        if tokens[i].type == "LB":
            depth += 1
        elif tokens[i].type == "RB":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(tokens)


def _after_sort(tokens: list, start: int) -> int:
    """Return the index after the sort that starts at *start*.

    A sort is a dotted name, each part optionally subscripted (``ip.addr``,
    ``bv[8]``). Two names in a row are never one sort, so a following
    declaration's first name is left unread.
    """
    i = start
    while i < len(tokens) and _is_name_token(tokens[i]):
        i += 1
        if i < len(tokens) and tokens[i].type == "LB":
            i = _after_brackets(tokens, i)
        if i < len(tokens) and tokens[i].type == "DOT":
            i += 1
        else:
            break
    return i


def _has_definition(tokens: list, start: int) -> bool:
    """Return True if an ``=`` follows the signature of the declaration before *start*.

    The signature is an optional parameter list then an optional ``: sort``;
    an ``=`` further on belongs to whatever is declared next.

    Args:
        tokens: The file's tokens.
        start: The index of the token after the declared name.

    Returns:
        True when the token right after the signature is ``=``.
    """
    i = start
    if i < len(tokens) and tokens[i].type == "LPAREN":
        i = _after_parentheses(tokens, i)
    if i < len(tokens) and tokens[i].type == "COLON":
        i = _after_sort(tokens, i + 1)
    return i < len(tokens) and tokens[i].type == "EQ"


# The words that start the next declaration or section, where one with a body ends.
# Ivy reserves each but ``unprovable``, so none is a declared name.
_DECLARATION_WORDS = frozenset(
    {
        _TOKEN_TYPE_TO_WRITTEN_KEYWORD.get(kind, kind.lower())
        for kind in _KEYWORD_TO_KIND
    }
    | {"instantiate", "autoinstance", "variant", "include", "class", "extract"}
    | {"delegate", "method", "concept", "progress", "rely", "mixord", "mixin"}
    | {"init", "update", "macro", "scenario", "proof", "finite", "ghost", "using"}
    | {"specification", "implementation", "private", "assert", "execute"}
    | DECLARATION_MODIFIERS
)


def _after_definition(tokens: list, start: int) -> int:
    """Return the index after the ``=`` body that starts at *start*.

    The body ends at the comma before another name, at a brace, or where the next
    declaration starts. A comma before a capital parts a quantifier's variables
    (``forall X, Y. ...``): Ivy starts no declared name with one.
    """
    depth = 0
    for i in range(start, len(tokens)):
        tok = tokens[i]
        if tok.type in ("LPAREN", "LB"):
            depth += 1
        elif tok.type in ("RPAREN", "RB"):
            depth -= 1
        elif depth:
            continue
        elif tok.type in ("LCB", "RCB") or tok.value in _DECLARATION_WORDS:
            return i
        elif tok.type == "COMMA" and i + 1 < len(tokens):
            if not str(tokens[i + 1].value)[:1].isupper():
                return i
    return len(tokens)


def declares_names(tokens: list, i: int) -> bool:
    """Tell whether the word at *i* declares the names after it, which may be a list.

    Args:
        tokens: The file's tokens, Ivy's lexer's or those read by pattern.
        i: The index of the word.

    Returns:
        True for a word of :data:`LISTING_WORDS`, and for an ``instantiate`` whose
        module has a name for its copy before it (``instantiate i : m(t)``).
    """
    if tokens[i].value != "instantiate":
        return tokens[i].value in LISTING_WORDS
    name, after = _read_dotted_name(tokens, i + 1)
    if after < len(tokens) and tokens[after].type == "LPAREN":
        after = _after_parentheses(tokens, after)
    return name is not None and after < len(tokens) and tokens[after].type == "COLON"


def listed_names(tokens: list, start: int) -> List[Tuple[str, int, int]]:
    """Read the names one keyword declares, a comma between two of them.

    Each may have a parameter list, a ``: sort`` with arguments of its own, as an
    instance's module has, and an ``=`` body: ``a, b(X:t) : u = X, i : m(t)``.

    Args:
        tokens: The file's tokens, Ivy's lexer's or those read by pattern.
        start: The index of the token after the keyword.

    Returns:
        Each name, the index of its first token and the index after the last token of
        its own declaration.
    """
    names: List[Tuple[str, int, int]] = []
    i = start
    while True:
        name, after = _read_dotted_name(tokens, i)
        # After a comma still being typed the next declaration's keyword stands.
        if name is None or (names and name in _DECLARATION_WORDS):
            return names
        first, i = i, after
        if i < len(tokens) and tokens[i].type == "LPAREN":
            i = _after_parentheses(tokens, i)
        if i < len(tokens) and tokens[i].type == "COLON":
            i = _after_sort(tokens, i + 1)
            if i < len(tokens) and tokens[i].type == "LPAREN":
                i = _after_parentheses(tokens, i)
        if i < len(tokens) and tokens[i].type == "EQ":
            i = _after_definition(tokens, i + 1)
        names.append((name, first, i))
        if i >= len(tokens) or tokens[i].type != "COMMA":
            return names
        i += 1


def _declaration_keyword(tok, tokens: list, after_name: int) -> str:
    """Return the word of ``DECL_KEYWORDS`` a declaration token's row stores.

    Args:
        tok: The declaration's keyword token.
        tokens: The file's tokens.
        after_name: The index of the token after the declared name.

    Returns:
        The keyword as written, or ``derived`` for a ``relation`` or
        ``function`` written with an ``=`` body: it defines its value and is
        no state variable.
    """
    if tok.type in _DEFINABLE_KEYWORDS and _has_definition(tokens, after_name):
        return "derived"
    return _TOKEN_TYPE_TO_WRITTEN_KEYWORD.get(tok.type, tok.type.lower())


def _line_symbol(
    lines: List[str],
    filename: str,
    name: str,
    kind: SymbolKind,
    line_no: int,
    decl_keyword: str,
    detail_line: Optional[int] = None,
    fallback: str = "",
) -> IvySymbol:
    """Build a row spanning the whole of 1-based *line_no*.

    Its detail is the stripped source line *detail_line* (default *line_no*), or
    *fallback* when that line is past the end of the source; *decl_keyword* is
    the keyword its declaration is written with.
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
        decl_keyword=decl_keyword,
    )


def _variant_row(
    lines: List[str],
    filename: str,
    tokens: list,
    start: int,
    scope: Optional[IvySymbol],
) -> Tuple[Optional[IvySymbol], int]:
    """Read the ``variant V of B`` declaration whose ``variant`` token is at *start*.

    Its row is the one Ivy's parser gives the type a variant declares: keyword
    ``variant``, detail ``of B`` with ``B`` as written. ``variant this`` declares
    the sort of the scope it is written in, and its row, as a ``type this``'s in
    Ivy's parser's rows, is named by the scope's last name part and nested under
    the scope's row (``frame.ack.ack`` for ``object ack`` in ``object frame``).
    A named ``variant V of B`` is named ``V`` as written, as ``type V`` is.

    Args:
        lines: The source's lines.
        filename: File path to attach to the row.
        tokens: The file's tokens.
        start: The index of the ``variant`` token.
        scope: The innermost open object's or module's row, or None.

    Returns:
        The row, or None when the declaration is not read (``variant this``
        outside every scope, no ``of``, no base), and the index after what was
        read.
    """
    i = start + 1
    if i < len(tokens) and tokens[i].type == "THIS":
        if scope is None:
            return None, i + 1
        name: Optional[str] = scope.name.rsplit(".", 1)[-1]
        i += 1
    else:
        name, i = _read_dotted_name(tokens, i)
        if name is None:
            return None, start + 1
    if i >= len(tokens) or tokens[i].type != "OF":
        return None, i
    base, after = _read_dotted_name(tokens, i + 1)
    if base is None:
        return None, i + 1
    row = _line_symbol(
        lines, filename, name, SymbolKind.Class, tokens[start].lineno, "variant"
    )
    return replace(row, detail=f"of {base}"), after


# A dotted row as the scan recorded it: the row, the rows of the scopes open at it
# (outermost first), and the innermost module row among them (None outside a module).
_DottedRow = Tuple[IvySymbol, List[IvySymbol], Optional[IvySymbol]]


def _nest_dotted_rows(symbols: List[IvySymbol], dotted: List[_DottedRow]) -> None:
    """Move a dotted declaration's or export's row where Ivy's parser puts it.

    Ivy's parser reads ``relation a.r`` declared inside ``o`` as ``o.a.r`` when ``o``
    declares ``a`` and as ``a.r`` otherwise, and places ``import lower.send`` under
    ``lower`` whatever the kind of ``lower``'s row (an instance's included), so the
    whole prefix is looked up from the row's own scope outward to the root, against a
    same-file row of any kind declared before the row or after it; where several rows
    share a path, the first object, module or isolate row wins, else the first row.
    Found, the row nests under that row by its last part. Not found, it keeps its
    whole name at the root, or, inside a module body, whose rows Ivy's parser does
    not give, in the innermost module's own body.

    Args:
        symbols: The scan's root rows, changed in place.
        dotted: Each dotted row as the scan recorded it, with its open scopes' rows
            and its innermost module row.
    """
    by_path: Dict[str, IvySymbol] = {}

    def index(rows: List[IvySymbol], prefix: str) -> None:
        for row in rows:
            path = f"{prefix}.{row.name}" if prefix else row.name
            held = by_path.get(path)
            if row.kind != SymbolKind.File and (
                held is None
                or (row.kind in _CONTAINER_KINDS and held.kind not in _CONTAINER_KINDS)
            ):
                by_path[path] = row
            index(row.children, path)

    index(symbols, "")
    for row, scopes, module in dotted:
        prefix, leaf = row.name.rsplit(".", 1)
        target = None
        for depth in range(len(scopes), -1, -1):
            scope_path = ".".join(scope.name for scope in scopes[:depth])
            target = by_path.get(f"{scope_path}.{prefix}" if scope_path else prefix)
            if target is not None:
                break
        siblings = scopes[-1].children if scopes else symbols
        if target is None:
            home = module.children if module is not None else symbols
            if home is siblings:
                continue
        else:
            home = target.children
            row.name = leaf
        # By identity: two rows can be equal field for field.
        siblings[:] = [sym for sym in siblings if sym is not row]
        home.append(row)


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
    # Stack of (IvySymbol, brace_depth_when_pushed, is_module_body) for nested scopes.
    scope_stack: List[Tuple[IvySymbol, int, bool]] = []
    # Each dotted declaration's and each dotted export's row as recorded, nested once
    # the scan is done: the declarations first, then the exports, whose prefix can
    # name a declaration the first pass moved.
    dotted_declarations: List[_DottedRow] = []
    dotted_exports: List[_DottedRow] = []
    # The brace depth at each open action's, monitor's or implement's body, whose
    # ``var`` is a local variable.
    body_depths: List[int] = []
    brace_depth = 0
    i = 0

    def attach(sym: IvySymbol) -> None:
        """Add *sym* to the current scope."""
        if scope_stack:
            scope_stack[-1][0].children.append(sym)
        else:
            symbols.append(sym)

    def record_dotted(sym: IvySymbol, dotted: List[_DottedRow]) -> None:
        """Record *sym* with its open scopes' rows and innermost module row."""
        modules = [row for row, _, is_module in scope_stack if is_module]
        scopes = [row for row, _, _ in scope_stack]
        dotted.append((sym, scopes, modules[-1] if modules else None))

    while i < len(tokens):
        tok = tokens[i]

        # -- Track brace depth ------------------------------------------
        if tok.type == "LCB":
            brace_depth += 1
            i += 1
            continue

        if tok.type == "RCB":
            brace_depth -= 1
            # Pop any scopes and bodies that have closed.
            while scope_stack and scope_stack[-1][1] >= brace_depth:
                scope_stack.pop()
            while body_depths and body_depths[-1] >= brace_depth:
                body_depths.pop()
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
                    decl_keyword="include",
                )
                symbols.append(sym)
                i += 2
            else:
                i += 1
            continue

        # -- EXPORT / IMPORT: the rows Tier 1 gives ----------------------
        # ``export action f(...)`` declares ``f`` as ``action f(...)`` does (a
        # Method row on the action's line) and exports it (an Event row named
        # ``f``); ``export a.b.c`` gives one Event row, nested once the scan is
        # done as a dotted declaration is (see ``_nest_dotted_rows``).
        # A dotted ``export action a.b(...)``, which Ivy's parser rejects, names
        # its Method row by the whole name, at its own scope.
        # An Event row sits on the line of the name it exports, so a two-line
        # ``export`` / ``action f`` puts both rows on the action's line, as Ivy's
        # parser does, and its detail is the line its statement starts on.
        if tok.type in _EXPORT_KEYWORDS:
            j = i + 1
            declares = j < len(tokens) and tokens[j].type == "ACTION"
            if declares:
                j += 1
            exported, after = _read_dotted_name(tokens, j)
            if exported is None:
                i = j
                continue
            if declares:
                attach(
                    _line_symbol(
                        lines,
                        filename,
                        exported,
                        _KEYWORD_TO_KIND["ACTION"],
                        tokens[j - 1].lineno,
                        decl_keyword=f"{tok.type.lower()} action",
                    )
                )
            event = _line_symbol(
                lines,
                filename,
                exported,
                SymbolKind.Event,
                tokens[j].lineno,
                decl_keyword=tok.type.lower(),
                detail_line=tok.lineno,
            )
            attach(event)
            if "." in exported:
                record_dotted(event, dotted_exports)
            if declares and _opens_statement_body(tokens, after):
                body_depths.append(brace_depth)
            i = after
            continue

        # -- VARIANT: the row of the type a variant declares --------------
        # ``variant this of B`` gives the row Ivy's parser gives its scope's
        # sort (see ``_variant_row``), in the current scope; ``struct {…}``'s
        # fields give none, as no reading below Tier 1 gives a field a row.
        if tok.type == "VARIANT":
            sym, i = _variant_row(
                lines,
                filename,
                tokens,
                i,
                scope_stack[-1][0] if scope_stack else None,
            )
            if sym is not None:
                attach(sym)
            continue

        # -- Declaration keywords ---------------------------------------
        if tok.type in _KEYWORD_TO_KIND:
            kind = _KEYWORD_TO_KIND[tok.type]
            keyword_str = tok.type.lower()
            line_no = tok.lineno  # 1-based from PLY
            name: Optional[str] = None
            listed: List[Tuple[str, int, int]] = []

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
                # The property family: named by its ``[label]``. Unlabelled, a
                # THEOREM is named by the name after it; for the other four that
                # word is the formula's first name, consumed with no row.
                if (
                    i + 3 < len(tokens)
                    and tokens[i + 1].type == "LB"
                    and _is_name_token(tokens[i + 2])
                    and tokens[i + 3].type == "RB"
                ):
                    name = tokens[i + 2].value
                    i += 4
                elif i + 1 < len(tokens) and _is_name_token(tokens[i + 1]):
                    if tok.type != "THEOREM":
                        i += 2
                        continue
                    name = tokens[i + 1].value
                    i += 2
                else:
                    i += 1
                    continue

            elif tok.type == "TYPE":
                # TYPE can be followed by PRESYMBOL *or* THIS (inside objects,
                # ``type this`` is a common pattern where ``this`` is a
                # reserved keyword tokenised as THIS). A dotted ``type a.u``,
                # which Ivy's parser rejects, keeps its whole name.
                if i + 1 < len(tokens) and tokens[i + 1].type == "PRESYMBOL":
                    name, i = _read_dotted_name(tokens, i + 1)
                elif i + 1 < len(tokens) and tokens[i + 1].type == "THIS":
                    name = tokens[i + 1].value
                    i += 2
                else:
                    i += 1
                    continue

            elif declares_names(tokens, i):
                listed = listed_names(tokens, i + 1)
                if not listed:
                    i += 1
                    continue
                name, i = _read_dotted_name(tokens, i + 1)

            else:
                # Generic: keyword + PRESYMBOL, read whole where a dotted name
                # declares the row's own name.
                if i + 1 < len(tokens) and _is_name_token(tokens[i + 1]):
                    if (
                        tok.type in _NESTED_DOTTED_KEYWORDS
                        and tok.value != "instantiate"
                    ) or tok.type in _WHOLE_DOTTED_KEYWORDS:
                        name, i = _read_dotted_name(tokens, i + 1)
                    else:
                        name = tokens[i + 1].value
                        i += 2
                else:
                    i += 1
                    continue

            if name is None:
                continue

            if tok.type == "VAR" and body_depths and brace_depth > body_depths[-1]:
                # A local variable lives for one call and declares nothing, so no
                # reading gives it a row.
                continue

            # A row spanning the keyword's line, in the current scope; each further
            # name of a list has one on its own line, whose detail states the name's
            # own declaration: the keyword, then the text from the name on, as far as
            # the declaration and its line go.
            for row_name, own, end in [(name, None, i), *listed[1:]]:
                after_name = i if own is None else _read_dotted_name(tokens, own)[1]
                sym = _line_symbol(
                    lines,
                    filename,
                    row_name,
                    kind,
                    line_no if own is None else tokens[own].lineno,
                    decl_keyword=_declaration_keyword(tok, tokens, after_name),
                    fallback=keyword_str,
                )
                if own is not None:
                    stop = tokens[end].lexpos if end < len(tokens) else len(source)
                    text = source[tokens[own].lexpos : stop].partition("\n")[0]
                    sym = replace(sym, detail=f"{tok.value} {text.rstrip()}")
                attach(sym)
                if tok.type in _NESTED_DOTTED_KEYWORDS and "." in row_name:
                    record_dotted(sym, dotted_declarations)
            if tok.type in _STATEMENT_BODY_KEYWORDS and _opens_statement_body(
                tokens, i
            ):
                body_depths.append(brace_depth)

            # Scope-opening keywords push onto the stack.
            if tok.type in _SCOPE_OPENERS:
                scope_stack.append((sym, brace_depth, tok.type == "MODULE"))

            continue

        # -- Unhandled token: skip --------------------------------------
        i += 1

    if dotted_declarations:
        _nest_dotted_rows(symbols, dotted_declarations)
    if dotted_exports:
        _nest_dotted_rows(symbols, dotted_exports)
    return symbols, error_info
