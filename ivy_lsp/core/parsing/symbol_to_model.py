"""Map IvySymbol instances to SemanticModel nodes.

Bridges the ``IvySymbol`` output of ``TieredExtractor`` with the
``SymbolNode`` / ``TypeNode`` nodes consumed by the ``SemanticModel``.

A row that records its declaration keyword (``IvySymbol.decl_keyword``) takes its
node's kind from that keyword: ``relation`` and ``function`` at every arity,
``individual``, ``parameter`` and ``var`` as an individual, ``definition`` and
``derived`` as a function, ``object``, ``module``, ``isolate`` and ``instance`` as
themselves, ``type`` and ``alias`` as a type node. A monitor's (``before``,
``after``, ``around``) or an ``implement``'s own row, named by the action it
watches, makes no node; the action Ivy's parser generates for its body
(``s2[after4]``) is an action node.

The detail is read for parameters, sorts, the return sort and enum variants only,
by the reading that made the rows: the lexer scan's source line with the
declaration patterns of ``ivy_lsp.core.patterns``, when the line states the row's
declaration and only where its brackets close; Ivy's parser's and the
regular-expression scan's shape (``(X:t) : t``) otherwise. A node's arity is the
number of parameters read. A row with no keyword, or one whose keyword makes no
node kind here, converts by its detail as it always has.

A node's id is its row's file, line, qualified name and node class (``symbol`` or
``type``), so two rows of one name on one line, which Ivy's parser makes for a
module instance's members, each keep their own node.

Every node carries the analysis tier ``tier2``, whichever reading made its row:
these are the rows a file's Tier 2 stands for, so a stored row and a live one carry
one label, and a cheaper analysis does not remove them. How a file was read is the
stored index's per-file record (``parse_tier``), a vocabulary of its own.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, List, Literal, NamedTuple, Optional, Tuple

from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.statements import (
    DECLARATION_MODIFIERS,
    continues,
    declaration_statement,
    parse_params,
    split_detail_keyword,
)
from ivy_lsp.core.parsing.symbols import MONITOR_KEYWORDS, iter_qualified_rows
from ivy_lsp.core.patterns import (
    ACTION_SIG_RE,
    ALIAS_RE,
    DEFINITION_RE,
    FUNCTION_RE,
    INDIVIDUAL_RE,
    MIXER_NAME_RE,
    PARAMETER_VAR_RE,
    RELATION_RE,
    TYPE_RE,
)
from ivy_lsp.infra.observability import get_logger

if TYPE_CHECKING:
    from ivy_lsp.core.parsing.symbols import IvySymbol
    from ivy_lsp.core.semantic.model import SemanticModel

logger = get_logger(__name__)

# Detail strings that refine SymbolKind.Function
_FUNCTION_DETAIL_MAP: dict[str, str] = {
    "action": "action",
    "relation": "relation",
    "function": "function",
}

# Detail strings that refine SymbolKind.Module
_MODULE_DETAIL_MAP: dict[str, str] = {
    "object": "object",
    "module": "module",
    "isolate": "isolate",
}

# The node kind each declaration keyword makes; "type" is a ``TypeNode``.
# Navigation reads a row's kind from it too, so a row and its node agree. A
# variant's type row makes its ``TypeNode``; a struct field's row (``field``)
# makes no node.
KEYWORD_KINDS: dict[str, str] = {
    "action": "action",
    "import action": "action",
    "export action": "action",
    "relation": "relation",
    "function": "function",
    "definition": "function",
    "derived": "function",
    "individual": "individual",
    "parameter": "individual",
    "var": "individual",
    "object": "object",
    "module": "module",
    "isolate": "isolate",
    "instance": "instance",
    "type": "type",
    "variant": "type",
    "alias": "type",
}

# An enum's opening on a lexer line: ``type c2 = {``.
_ENUM_OPEN_RE = re.compile(r"=\s*\{")


class _Parts(NamedTuple):
    """What a row's detail says beyond its kind.

    ``sort`` is the text after a declaration's ``:`` (a function's range sort, an
    individual's sort) or an alias's aliased sort; ``returns`` is an action's
    return list as written (``ok:bool``); ``variants`` are an enum's members;
    ``base_sort`` is the sort a variant's type is a variant of (``of B``).
    """

    params: Tuple[str, ...] = ()
    sort: Optional[str] = None
    returns: Optional[str] = None
    is_enum: bool = False
    variants: Tuple[str, ...] = ()
    base_sort: Optional[str] = None


def _node_id(
    filepath: str, line: int, qualified_name: str, node_class: Literal["symbol", "type"]
) -> str:
    """Return a row's node id: its file, line, qualified name and node class."""
    return f"{filepath}:{line}:{qualified_name}:{node_class}"


# The analysis tier of every node made here; never the tier that read the file.
_NODE_TIER: Literal["tier2"] = "tier2"


def _tier_label(tier_used: int) -> Literal["tier1", "tier2", "tier3"]:
    """Name the tier that read the rows, which says how a detail is written."""
    if tier_used == 1:
        return "tier1"
    if tier_used == 2:
        return "tier2"
    return "tier3"


def _split_list(raw: Optional[str]) -> Tuple[str, ...]:
    """Split a bracketed list's inside text on its commas, each part stripped."""
    if not raw:
        return ()
    return tuple(p.strip() for p in raw.split(",") if p.strip())


def _stripped(text: Optional[str]) -> Optional[str]:
    """The text stripped, or None when it is missing or blank."""
    if text is None:
        return None
    return text.strip() or None


def parser_shape_parts(kind: str, detail: Optional[str], tier: str) -> _Parts:
    """Read a detail in Ivy's parser's shape (``(X:t) : t``, ``enum: a, b``, ``of b``).

    The regular-expression scan's details take the same shape, except that one
    which is a declaration keyword alone (``relation``, ``type``) reads as no
    detail. Navigation reads a row's detail with it too, so a row and its node
    agree.

    Args:
        kind: The node kind the row's keyword makes.
        detail: The row's detail.
        tier: The tier label of the reading that made the row.

    Returns:
        The parts the detail gives; none when a bracket is left open.
    """
    if not detail:
        return _Parts()
    if tier == "tier3":
        keyword, rest = split_detail_keyword(detail)
        if keyword is not None:
            detail = rest
    text = detail.strip()
    if not text or continues(text):
        return _Parts()
    if kind == "type":
        if text.startswith("of "):
            return _Parts(base_sort=_stripped(text[len("of ") :]))
        if not text.startswith("enum:"):
            return _Parts()
        return _Parts(is_enum=True, variants=_split_list(text[len("enum:") :]))
    if kind == "action":
        params, returns = parse_params(text)
        return _Parts(params=tuple(params), returns=returns)
    params_read: Tuple[str, ...] = ()
    if text.startswith("("):
        close = text.find(")")
        params_read = _split_list(text[1:close])
        text = text[close + 1 :].strip()
    sort = _stripped(text[1:]) if text.startswith(":") else None
    return _Parts(params=params_read, sort=sort)


def _lexer_line_parts(sym: IvySymbol) -> _Parts:
    """Read a lexer-scan row's detail, its source line, with the declaration patterns.

    The line is read only when it states this row's declaration
    (``declaration_statement``); a row nested on its parent's line reads nothing.
    The pattern is the one of the statement's own first keyword past Ivy's
    modifiers, so a ``derived`` row reads ``RELATION_RE`` or ``FUNCTION_RE`` by its
    line; a keyword with no pattern here (``object``, ``derived``, a monitor's)
    reads nothing. Parameters and variants are read only where their brackets
    close on the line; ``type c2 = {`` is an enum with no variants listed.

    Args:
        sym: The row.

    Returns:
        The parts the line gives.
    """
    if not sym.detail:
        return _Parts()
    # ``export action f(x:t)`` states the action's declaration after its export
    # word, which ``declaration_statement`` would read as the keyword.
    first, _, rest = sym.detail.strip().partition(" ")
    detail = (
        rest
        if first in ("export", "import") and rest.startswith("action ")
        else sym.detail
    )
    statement = declaration_statement(sym.name, detail, sym.kind)
    if statement is None:
        return _Parts()
    words = statement.split()
    while words and words[0] in DECLARATION_MODIFIERS:
        words.pop(0)
    if not words:
        return _Parts()
    line = statement[statement.index(words[0]) :]
    keyword = words[0]
    if keyword in ("export", "import") and words[1:2] == ["action"]:
        keyword = "action"
    is_open = continues(statement)

    def params_of(match: Optional[re.Match[str]]) -> Tuple[str, ...]:
        return () if is_open or not match else _split_list(match.group(2))

    if keyword == "relation":
        return _Parts(params=params_of(RELATION_RE.match(line)))
    if keyword in ("function", "individual"):
        pattern = FUNCTION_RE if keyword == "function" else INDIVIDUAL_RE
        match = pattern.match(line)
        return _Parts(
            params=params_of(match), sort=_stripped(match.group(3)) if match else None
        )
    if keyword in ("parameter", "var"):
        match = PARAMETER_VAR_RE.match(line)
        return _Parts(sort=_stripped(match.group(2)) if match else None)
    if keyword == "definition":
        return _Parts(params=params_of(DEFINITION_RE.match(line)))
    if keyword == "alias":
        match = ALIAS_RE.match(line)
        return _Parts(sort=_stripped(match.group(2)) if match else None)
    if keyword == "type":
        match = TYPE_RE.match(line)
        variants = _split_list(match.group(2)) if match and not is_open else ()
        # The statement drops an unclosed ``= {``; the source line keeps it.
        source = sym.detail.split("#", 1)[0]
        enum_left_open = bool(_ENUM_OPEN_RE.search(source)) and continues(source)
        return _Parts(is_enum=bool(variants) or enum_left_open, variants=variants)
    if keyword == "action":
        match = ACTION_SIG_RE.match(line)
        if not match or is_open:
            return _Parts()
        return _Parts(
            params=_split_list(match.group(2)), returns=_stripped(match.group(3))
        )
    return _Parts()


def populate_model_from_symbols(
    model: SemanticModel,
    symbols: List[IvySymbol],
    filepath: str,
    tier_used: int = 3,
) -> int:
    """Populate a ``SemanticModel`` with nodes derived from ``IvySymbol`` instances.

    A row's node kind comes from its declaration keyword and its detail is read by
    the reading that made the rows, as the module docstring says; a row with no
    keyword converts by its detail as before.

    Parameters
    ----------
    model:
        The semantic model to populate.
    symbols:
        Flat or hierarchical list of ``IvySymbol`` from any extraction tier.
    filepath:
        Absolute path of the source file these symbols came from.
    tier_used:
        Which extraction tier produced these symbols (1, 2, or 3); it says how
        their details are read, and no node carries it.

    Returns:
        The number of nodes added.
    """
    from ivy_lsp.core.semantic.nodes import SymbolNode, TypeNode

    tier = _tier_label(tier_used)
    count = 0
    for qname, sym in iter_qualified_rows(symbols):
        count += _add_symbol_node(
            model,
            sym,
            filepath,
            tier,
            SymbolNode,
            TypeNode,
            qualified_name_override=qname,
        )
    return count


def _add_symbol_node(
    model: SemanticModel,
    sym: IvySymbol,
    filepath: str,
    tier: Literal["tier1", "tier2", "tier3"],
    SymbolNode: type,
    TypeNode: type,
    qualified_name_override: Optional[str] = None,
) -> int:
    """Add a single IvySymbol as the appropriate SemanticModel node.

    A row whose keyword names a node kind, or a monitor's or an ``implement``'s
    row, converts by its keyword; any other row by its detail, as before.

    Returns 1 if a node was added, 0 otherwise.
    """
    keyword = sym.decl_keyword
    kind: Optional[str]
    if keyword in MONITOR_KEYWORDS:
        if not MIXER_NAME_RE.match(sym.name):
            # The block's own row, named by its target: the target keeps its node.
            return 0
        kind = "action"
    else:
        kind = KEYWORD_KINDS.get(keyword) if keyword else None
    if kind is None:
        return _add_node_by_detail(
            model, sym, filepath, SymbolNode, TypeNode, qualified_name_override
        )

    name = sym.name
    qualified_name = qualified_name_override or name
    line = sym.range[0] + 1  # IvySymbol range is 0-based, nodes use 1-based
    if tier == "tier2":
        parts = _lexer_line_parts(sym)
    else:
        parts = parser_shape_parts(kind, sym.detail, tier)

    if kind == "type":
        model.add_node(
            TypeNode(
                id=_node_id(filepath, line, qualified_name, "type"),
                name=name,
                qualified_name=qualified_name,
                file=filepath,
                line=line,
                sort_name=parts.sort if keyword == "alias" else None,
                is_enum=parts.is_enum,
                variants=list(parts.variants),
                tier=_NODE_TIER,
            )
        )
        return 1

    # Each kind keeps the parts its declaration has: a relation's ``bool`` is
    # implied, a function's range sort is its return sort.
    params: Tuple[str, ...] = ()
    return_sort: Optional[str] = None
    sort_name: Optional[str] = None
    if kind == "action":
        params, return_sort = parts.params, parts.returns
    elif kind == "relation":
        params = parts.params
    elif kind == "function":
        params, return_sort = parts.params, parts.sort
    elif kind == "individual":
        params, sort_name = parts.params, parts.sort
    model.add_node(
        SymbolNode(
            id=_node_id(filepath, line, qualified_name, "symbol"),
            name=name,
            qualified_name=qualified_name,
            kind=kind,
            file=filepath,
            line=line,
            sort_name=sort_name,
            arity=len(params),
            params=list(params),
            return_sort=return_sort,
            tier=_NODE_TIER,
        )
    )
    return 1


def _add_node_by_detail(
    model: SemanticModel,
    sym: IvySymbol,
    filepath: str,
    SymbolNode: type,
    TypeNode: type,
    qualified_name_override: Optional[str] = None,
) -> int:
    """Add a row whose keyword is missing or names no node kind, by its detail.

    The kind comes from the row's ``SymbolKind`` refined by its detail's prefix,
    as before readings recorded declaration keywords.

    Returns 1 if a node was added, 0 otherwise.
    """
    name = sym.name
    qualified_name = qualified_name_override or name
    line = sym.range[0] + 1  # IvySymbol range is 0-based, nodes use 1-based
    detail = sym.detail

    # -- TypeNode: SymbolKind.Class -----------------------------------------
    if sym.kind == SymbolKind.Class:
        is_enum = bool(detail and detail.startswith("enum:"))
        variants: List[str] = []
        if is_enum and detail:
            variants_raw = detail[len("enum:") :].strip()
            variants = [v.strip() for v in variants_raw.split(",") if v.strip()]
        model.add_node(
            TypeNode(
                id=_node_id(filepath, line, qualified_name, "type"),
                name=name,
                qualified_name=qualified_name,
                file=filepath,
                line=line,
                is_enum=is_enum,
                variants=variants,
                tier=_NODE_TIER,
            )
        )
        return 1

    # -- SymbolNode: Function-family ----------------------------------------
    if sym.kind in (SymbolKind.Function, SymbolKind.Method):
        # Determine kind from detail string
        kind = "action" if sym.kind == SymbolKind.Method else "function"
        if detail:
            detail_lower = detail.lower().strip()
            for key, mapped_kind in _FUNCTION_DETAIL_MAP.items():
                if detail_lower.startswith(key) or detail_lower.startswith("("):
                    kind = mapped_kind
                    break
            # If detail starts with "(" it's likely a relation with params
            if detail_lower.startswith("(") and ":" not in detail_lower.split(")")[0]:
                kind = "relation"

        params, return_sort = parse_params(detail)
        model.add_node(
            SymbolNode(
                id=_node_id(filepath, line, qualified_name, "symbol"),
                name=name,
                qualified_name=qualified_name,
                kind=kind,
                file=filepath,
                line=line,
                params=params,
                return_sort=return_sort,
                tier=_NODE_TIER,
            )
        )
        return 1

    # -- SymbolNode: Module-family ------------------------------------------
    if sym.kind in (SymbolKind.Module, SymbolKind.Namespace):
        kind = "object"  # default for Module
        if sym.kind == SymbolKind.Namespace:
            kind = "isolate"
        elif detail:
            for key, mapped_kind in _MODULE_DETAIL_MAP.items():
                if key in detail.lower():
                    kind = mapped_kind
                    break
        model.add_node(
            SymbolNode(
                id=_node_id(filepath, line, qualified_name, "symbol"),
                name=name,
                qualified_name=qualified_name,
                kind=kind,
                file=filepath,
                line=line,
                tier=_NODE_TIER,
            )
        )
        return 1

    # -- SymbolNode: Variable (individual, alias, instance) -----------------
    if sym.kind == SymbolKind.Variable:
        sort_name = None
        if detail and detail.startswith(":"):
            sort_name = detail[1:].strip()
        model.add_node(
            SymbolNode(
                id=_node_id(filepath, line, qualified_name, "symbol"),
                name=name,
                qualified_name=qualified_name,
                kind="individual",
                file=filepath,
                line=line,
                sort_name=sort_name,
                tier=_NODE_TIER,
            )
        )
        return 1

    # -- Skip non-model symbols (Property, File/include, Event, etc.) -------
    return 0
