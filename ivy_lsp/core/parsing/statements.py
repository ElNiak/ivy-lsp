"""Read a row's detail as its declaration's statement.

For hover, the model converter and the regex call extractor.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from lsprotocol.types import SymbolKind

# Detail prefixes that override the kind-based keyword.
_DETAIL_KEYWORDS = frozenset(
    {
        "type",
        "action",
        "relation",
        "function",
        "object",
        "module",
        "isolate",
        "alias",
        "property",
        "axiom",
        "conjecture",
        "invariant",
        "destructor",
        "constructor",
        "instance",
        "individual",
        "interpret",
    }
)

# Ivy's declaration modifiers, which a statement may begin with
# (``trusted isolate iso = this``, ``explicit axiom [a] x = x``).
DECLARATION_MODIFIERS = frozenset({"trusted", "explicit", "temporal", "unprovable"})

# A detail that states its declaration: modifiers, a keyword, then the rest.
_STATEMENT_RE = re.compile(
    r"\s*(?:(?:{})\s+)*[A-Za-z_]\w*\s+(.*)".format(
        "|".join(sorted(DECLARATION_MODIFIERS))
    ),
    re.DOTALL,
)
_PATH_RE = re.compile(r"[\w.]+")

# The kinds whose statement ends where its body opens: an object or module, an
# isolate, an action, a monitor and an ``implement`` (``object o = {`` reads
# ``object o``). Any other kind drops only a trailing ``{`` or ``= {``.
_BODY_KINDS = frozenset({SymbolKind.Module, SymbolKind.Namespace, SymbolKind.Method})

_BRACKETS = (("(", ")"), ("[", "]"), ("{", "}"))

# Regex to extract params from detail strings like "(x:nat, y:bool)"
_PARAMS_RE = re.compile(r"\(([^)]*)\)")
# Regex to extract return sort from detail strings like "returns (ok:bool)"
_RETURNS_RE = re.compile(r"returns\s*\(([^)]*)\)")


def cut_statement(line: str, kind: SymbolKind) -> str:
    """Cut a declaration's first line to its statement.

    The text from a ``#`` on goes. A row of a kind in ``_BODY_KINDS`` ends before
    its body's ``{``, with an ``=`` left before it (``object frame = { ...`` reads
    ``object frame``); any other kind drops only a trailing ``{`` or ``= {``, so an
    enum keeps its braces (``type c = {red, blue}``).

    Args:
        line: The declaration's first line.
        kind: The row's kind.

    Returns:
        The statement, with no trailing whitespace.
    """
    statement = line.split("#", 1)[0].rstrip()
    if kind in _BODY_KINDS:
        statement = statement.split("{", 1)[0].rstrip()
    elif statement.endswith("{"):
        statement = statement[:-1].rstrip()
    else:
        return statement
    return statement.removesuffix("=").rstrip()


def continues(statement: str) -> bool:
    """Whether a statement's brackets leave it open: it continues on the next line."""
    return any(statement.count(o) != statement.count(c) for o, c in _BRACKETS)


def declaration_statement(name: str, detail: str, kind: SymbolKind) -> Optional[str]:
    """Read a row's detail as its declaration's statement, when it states one.

    A detail states its declaration when, past Ivy's declaration modifiers, a
    keyword is followed by the row's name: whole, as the last part of a dotted path
    (``after o.c`` for ``c``) or as a label (``axiom [ax1] y = y``), then a
    character that cannot continue a name, or nothing. The lexer scan gives every
    row such a detail, its source line; Ivy's parser gives one to a monitor's, an
    ``implement``'s and an attribute's row.

    Args:
        name: The row's name.
        detail: The row's detail.
        kind: The row's kind.

    Returns:
        The statement, its first line followed by `` …`` when it continues, or None
        when the detail states no declaration.
    """
    declaration = _STATEMENT_RE.match(detail)
    if not declaration:
        return None
    rest = declaration.group(1)
    path = _PATH_RE.match(rest)
    if not (
        rest.startswith(f"[{name}]")
        or (path and (path.group() == name or path.group().endswith(f".{name}")))
    ):
        return None
    statement = cut_statement(detail.strip(), kind)
    return f"{statement} …" if continues(statement) else statement


def split_detail_keyword(detail: str) -> Tuple[Optional[str], str]:
    """Split a detail that starts with a declaration keyword (``relation (X:t)``).

    The regular-expression scan writes its pattern's keyword as a row's whole
    detail when it reads nothing more (``module``, ``relation``).

    Args:
        detail: The row's detail.

    Returns:
        The keyword and the rest of the detail, or None and the detail unchanged.
    """
    words = detail.split(maxsplit=1)
    if words and words[0] in _DETAIL_KEYWORDS:
        return words[0], words[1] if len(words) > 1 else ""
    return None, detail


def parse_params(detail: Optional[str]) -> Tuple[List[str], Optional[str]]:
    """Extract parameter list and return sort from a detail string.

    Args:
        detail: A row's detail: ``(x:nat, y:bool) returns (ok:bool)``, or the
            lexer's whole line (``action handle(c:cid) returns (r:cid) = {``).

    Returns:
        ``(params, return_sort)``, where *params* is a list of stripped
        parameter strings and *return_sort* is the text inside ``returns (…)``,
        or ``None``.
    """
    params: List[str] = []
    return_sort: Optional[str] = None

    if not detail:
        return params, return_sort

    # Extract return sort first (so the returns(...) isn't captured as params)
    ret_match = _RETURNS_RE.search(detail)
    if ret_match:
        return_sort = ret_match.group(1).strip()

    # Extract params (first parenthesized group that is NOT the returns clause)
    param_match = _PARAMS_RE.search(detail)
    if param_match:
        raw = param_match.group(1)
        # Make sure this isn't the returns(...) group
        if ret_match and param_match.start() == ret_match.start() + len("returns "):
            pass  # skip, this is the returns group
        elif raw.strip():
            params = [p.strip() for p in raw.split(",") if p.strip()]

    return params, return_sort
