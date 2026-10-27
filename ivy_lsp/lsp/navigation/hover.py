"""Hover information feature for Ivy LSP."""

from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, List, Optional, Tuple

from lsprotocol import types as lsp
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.parsing.tiered_extractor import action_signature
from ivy_lsp.core.patterns import ACTION_SIG_RE, EXPORT_RE, IMPORT_RE
from ivy_lsp.core.semantic.node_filters import first_node_of_type, nodes_of_type
from ivy_lsp.infra.utils import uri_to_path
from ivy_lsp.infra.utils.name_utils import get_last_component
from ivy_lsp.infra.utils.position_utils import word_at_position
from ivy_lsp.infra.utils.symbol_resolver import (
    ensure_deep_parsed,
    lookup_with_dotted_fallback,
)

if TYPE_CHECKING:
    from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup

logger = logging.getLogger(__name__)

# Map SymbolKind back to Ivy keyword for display.
_KIND_TO_KEYWORD = {
    SymbolKind.Class: "type",
    SymbolKind.Function: "function",
    SymbolKind.Method: "action",
    SymbolKind.Module: "object",
    SymbolKind.Variable: "individual",
    SymbolKind.Property: "property",
    SymbolKind.Namespace: "isolate",
    SymbolKind.File: "include",
    SymbolKind.Field: "destructor",
    SymbolKind.EnumMember: "constructor",
    SymbolKind.TypeParameter: "interpret",
    SymbolKind.Interface: "schema",
    SymbolKind.Event: "export",
    SymbolKind.String: "native",
    SymbolKind.Constant: "attribute",
}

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
_DECLARATION_MODIFIERS = frozenset({"trusted", "explicit", "temporal", "unprovable"})

# A detail that states its declaration: modifiers, a keyword, then the rest.
_STATEMENT_RE = re.compile(
    r"\s*(?:(?:{})\s+)*[A-Za-z_]\w*\s+(.*)".format(
        "|".join(sorted(_DECLARATION_MODIFIERS))
    ),
    re.DOTALL,
)
_PATH_RE = re.compile(r"[\w.]+")

# The kinds whose statement ends where its body opens: an object or module, an
# isolate, an action, a monitor and an ``implement`` (``object o = {`` reads
# ``object o``). Any other kind drops only a trailing ``{`` or ``= {``.
_BODY_KINDS = frozenset({SymbolKind.Module, SymbolKind.Namespace, SymbolKind.Method})

_BRACKETS = (("(", ")"), ("[", "]"), ("{", "}"))

# The sort Ivy's parser writes after a relation's parameters (``(X:t) : bool``).
_RELATION_SORT_RE = re.compile(r"\s*:\s*bool$")


def _relative_path(filepath: str) -> str:
    """Shorten an absolute path to a relative one from protocol-testing/ or ivy/include/."""
    for marker in ("protocol-testing/", "ivy/include/"):
        idx = filepath.find(marker)
        if idx != -1:
            return filepath[idx:]
    return os.path.basename(filepath)


def _export_statement(name: str, detail: str) -> str:
    """Read an export's or import's row as its statement: ``export frame.ack.handle``.

    The detail is the statement (``export <name>``; Tier 1 qualifies a name inside
    an object, ``export o.send``) or, from the lexer scan, the source line the
    statement starts on (``import action recv(x:t)``). The keyword is its first
    word and the name is what the export or import pattern reads after it; a
    detail naming none (an ``export`` alone on its line) gives the row's own name.

    Args:
        name: The row's name.
        detail: The row's detail.

    Returns:
        ``export <name>`` or ``import <name>``.
    """
    keyword = "import" if detail.split()[:1] == ["import"] else "export"
    statement = (IMPORT_RE if keyword == "import" else EXPORT_RE).match(detail)
    return f"{keyword} {statement.group(1) if statement else name}"


def _cut_statement(line: str, kind: SymbolKind) -> str:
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


def _continues(statement: str) -> bool:
    """Whether a statement's brackets leave it open: it continues on the next line."""
    return any(statement.count(o) != statement.count(c) for o, c in _BRACKETS)


def _declaration_statement(name: str, detail: str, kind: SymbolKind) -> Optional[str]:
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
    statement = _cut_statement(detail.strip(), kind)
    return f"{statement} …" if _continues(statement) else statement


def _enum_variants(detail: str) -> str:
    """Read an ``enum: red, blue`` detail as its braced variants: ``{red, blue}``."""
    return "{" + detail[len("enum:") :].strip() + "}"


def _split_detail_keyword(detail: str) -> Tuple[Optional[str], str]:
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


def detail_with_keyword(symbol: IvySymbol) -> Optional[str]:
    """Write a row's detail after the keyword its declaration is written with.

    Completion's item detail: ``relation (X:t) : bool``. A detail that already
    states its declaration (the lexer scan's source line; Ivy's parser's monitor,
    ``implement``, attribute, export and import rows) is returned as it is, so the
    keyword is never written twice; an enum reads as hover renders it
    (``type = {red, blue}``); a row with no detail reads its keyword alone. A row
    whose reading recorded no keyword keeps its detail.

    Args:
        symbol: The row.

    Returns:
        The detail to show, or None when the row has neither keyword nor detail.
    """
    keyword = symbol.decl_keyword
    detail = symbol.detail
    if not keyword:
        return detail
    if not detail:
        return keyword
    if _declaration_statement(symbol.name, detail, symbol.kind) is not None:
        return detail
    _, detail = _split_detail_keyword(detail)
    if detail.startswith("enum:"):
        return f"{keyword} = {_enum_variants(detail)}"
    return f"{keyword} {detail}".rstrip()


def _hover_keyword(symbol: IvySymbol) -> str:
    """The keyword hover writes before a row's name.

    The keyword the row's declaration is written with, as its reading recorded
    it; an action's row keeps ``action``, as the export or import of an action has
    a row of its own; a row with no recorded keyword reads its kind's word.
    """
    if symbol.kind == SymbolKind.Method or not symbol.decl_keyword:
        return _KIND_TO_KEYWORD.get(symbol.kind, "")
    return symbol.decl_keyword


def _signature(symbol: IvySymbol) -> str:
    """Read a row as the hover's signature line.

    In order: an export's or import's row reads as its statement; a lexer-scan
    action row reads its parameter and return lists; a row whose detail states its
    declaration reads that statement; any other row reads the keyword its
    declaration is written with, its name and its detail. A relation drops the
    ``: bool`` Ivy's parser writes after it (``relation r(X:t)``).

    Args:
        symbol: The row.

    Returns:
        The signature line.
    """
    if symbol.kind == SymbolKind.Event:
        return _export_statement(symbol.name, symbol.detail or "")

    keyword = _hover_keyword(symbol)
    detail = symbol.detail or ""

    # A lexer-scan action row's detail is its source line (``action f(x:t) = {``,
    # ``export action f(x:t)``): read it as Ivy's parser's detail, the parameter
    # and return lists alone, so the name is not written twice. A line that leaves
    # a list open reads from the action's name on, followed by `` …``.
    if symbol.kind == SymbolKind.Method:
        action = ACTION_SIG_RE.match(detail)
        if action:
            line = _cut_statement(detail[action.start(1) :], symbol.kind)
            if _continues(line):
                return f"action {line} …"
            detail = action_signature(action.group(2), action.group(3))

    statement = _declaration_statement(symbol.name, detail, symbol.kind)
    if statement:
        return statement

    # A detail led by a keyword (the regular-expression scan's ``module``) gives
    # that keyword to a row whose reading recorded none.
    detail_keyword, detail = _split_detail_keyword(detail)
    if detail_keyword and not symbol.decl_keyword:
        keyword = detail_keyword

    if keyword == "relation":
        detail = _RELATION_SORT_RE.sub("", detail)
    if detail.startswith("(") or detail.startswith("returns"):
        return f"{keyword} {symbol.name}{detail}"
    if detail.startswith("enum:"):
        return f"{keyword} {symbol.name} = {_enum_variants(detail)}"
    if detail:
        return f"{keyword} {symbol.name} {detail}".rstrip()
    return f"{keyword} {symbol.name}"


def format_hover_content(symbol: Optional[IvySymbol]) -> Optional[str]:
    """Format an IvySymbol as a Markdown hover string."""
    if symbol is None:
        return None

    lines = [f"```ivy\n{_signature(symbol)}\n```"]

    if symbol.file_path:
        rel_path = _relative_path(symbol.file_path)
        line_num = symbol.range[0] + 1 if symbol.range[0] > 0 else None
        if line_num:
            lines.append(f"\n*Defined in: {rel_path}:{line_num}*")
        else:
            lines.append(f"\n*Defined in: {rel_path}*")

    # Show children count for container symbols (objects, modules)
    if symbol.children:
        n = len(symbol.children)
        lines.append(f"*Members:* {n}")

    return "\n".join(lines)


def _enrich_with_semantic_model(
    content: str,
    symbol_name: str,
    filepath: str,
    position: lsp.Position,
    source_lines: List[str],
    semantic_model,
) -> str:
    """Add SemanticModel info (type details, RFC annotations, xrefs) to hover."""
    if semantic_model is None:
        return content

    from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement, SymbolNode

    extra_parts: List[str] = []

    # Check if cursor line has RFC annotation
    line = position.line
    abs_path = os.path.abspath(filepath)
    annotations = [
        n
        for n in semantic_model.get_nodes_by_type(RfcAnnotation)
        if n.file
        and (
            n.file == abs_path
            or n.file == filepath
            or os.path.abspath(n.file) == abs_path
        )
        and n.line == line
    ]
    if annotations:
        for ann in annotations:
            for tag in ann.tags:
                req = semantic_model.get_node(tag)
                if req and isinstance(req, RfcRequirement):
                    extra_parts.append(
                        f"\n**{req.rfc} {req.section}** ({req.level}): {req.text}"
                    )

    # Enrich with sort/arity from SymbolNode (O(1) name lookup)
    matches = semantic_model.get_nodes_by_name(symbol_name)
    sn = first_node_of_type(matches, SymbolNode)
    if sn is None and "." in symbol_name:
        last = get_last_component(symbol_name)
        matches = semantic_model.get_nodes_by_name(last)
        sn = next(
            (
                n
                for n in matches
                if isinstance(n, SymbolNode) and n.qualified_name == symbol_name
            ),
            None,
        )
    if sn is not None:
        if sn.params:
            param_str = ", ".join(sn.params)
            extra_parts.append(f"\n*Params:* `({param_str})`")
        if sn.return_sort:
            extra_parts.append(f"*Returns:* `{sn.return_sort}`")
        if sn.sort_name and sn.sort_name != "action":
            extra_parts.append(f"*Sort:* `{sn.sort_name}`")

        # Cross-reference summary
        incoming = semantic_model.get_incoming(sn.id)
        outgoing = semantic_model.get_outgoing(sn.id)
        if incoming or outgoing:
            extra_parts.append(
                f"\n*References:* {len(incoming)} incoming, {len(outgoing)} outgoing"
            )

    if extra_parts:
        content += "\n\n---\n" + "\n".join(extra_parts)

    return content


def _hover_from_semantic_model(
    word: str,
    filepath: str,
    position: lsp.Position,
    source_lines: List[str],
    semantic_model,
) -> Optional[lsp.Hover]:
    """Build hover info from the SemanticModel when the indexer has no cache hit.

    Queries SymbolNode entries by name and synthesizes a hover response
    with type details, RFC annotations, and cross-reference counts.
    """
    if semantic_model is None:
        return None

    from ivy_lsp.core.semantic.nodes import SymbolNode, TypeNode

    # Search entries matching the word via O(1) name index
    all_matches = semantic_model.get_nodes_by_name(word)
    matches = nodes_of_type(all_matches, SymbolNode)
    type_matches = nodes_of_type(all_matches, TypeNode)

    if not matches and not type_matches and "." in word:
        last = get_last_component(word)
        all_by_last = semantic_model.get_nodes_by_name(last)
        by_last = nodes_of_type(all_by_last, SymbolNode)
        suffix = [sn for sn in by_last if sn.qualified_name.endswith(word)]
        matches = suffix if suffix else by_last
        if not type_matches:
            type_matches = [
                n
                for n in all_by_last
                if isinstance(n, TypeNode) and n.qualified_name.endswith(word)
            ]

    if not matches and not type_matches:
        return None

    # Build hover content from the semantic model data
    parts: List[str] = []

    if matches:
        sn = matches[0]
        keyword = sn.kind or "symbol"
        param_str = ""
        if sn.params:
            param_str = "(" + ", ".join(sn.params) + ")"
        ret_str = ""
        if sn.return_sort:
            ret_str = f" : {sn.return_sort}"
        sig = f"{keyword} {sn.qualified_name}{param_str}{ret_str}"
        parts.append(f"```ivy\n{sig}\n```")
        if sn.file:
            rel = _relative_path(sn.file)
            parts.append(f"\n*Defined in: {rel}:{sn.line}*")
    elif type_matches:
        tn = type_matches[0]
        if tn.is_enum and tn.variants:
            sig = f"type {tn.qualified_name} = {{{', '.join(tn.variants)}}}"
        else:
            sig = f"type {tn.qualified_name}"
        parts.append(f"```ivy\n{sig}\n```")
        if tn.file:
            rel = _relative_path(tn.file)
            parts.append(f"\n*Defined in: {rel}:{tn.line}*")

    if not parts:
        return None

    content = "\n".join(parts)

    # Enrich with full semantic model details (xrefs, RFC annotations, etc.)
    content = _enrich_with_semantic_model(
        content, word, filepath, position, source_lines, semantic_model
    )

    return lsp.Hover(
        contents=lsp.MarkupContent(
            kind=lsp.MarkupKind.Markdown,
            value=content,
        ),
    )


def _enrich_with_mirror_context(
    content: str,
    symbol_name: str,
    filepath: str,
    indexer,
) -> str:
    """Add endpoint mirror test context to hover content.

    Shows which mirror test scopes contain the symbol's defining file,
    helping the user understand cross-scope visibility.
    """
    if not hasattr(indexer, "get_endpoint_mirrors_for_file"):
        return content

    # Find which mirrors contain the current file
    mirrors = indexer.get_endpoint_mirrors_for_file(filepath)
    if not mirrors:
        return content

    mirror_names = [os.path.basename(m).replace(".ivy", "") for m in mirrors[:20]]
    if len(mirrors) > 20:
        mirror_names.append(f"... +{len(mirrors) - 20} more")

    content += f"\n\n*Endpoint mirrors:* {', '.join(mirror_names)}"
    return content


def _hover_from_library(
    word: str, filepath: str, library: "LibraryLookup"
) -> Optional[lsp.Hover]:
    """Build hover info from the first library declaration *word* names."""
    found = library.find(word, filepath)
    if not found:
        return None
    content = format_hover_content(found[0].symbol)
    if content is None:
        return None
    content += f"\n\n*Library declaration* in `{os.path.basename(found[0].filepath)}`"
    return lsp.Hover(
        contents=lsp.MarkupContent(kind=lsp.MarkupKind.Markdown, value=content)
    )


def get_hover_info(
    indexer,
    filepath: str,
    position: lsp.Position,
    source_lines: List[str],
    semantic_model=None,
    library: Optional["LibraryLookup"] = None,
) -> Optional[lsp.Hover]:
    """Look up the symbol at the cursor and return a formatted Hover.

    The protocol's own declaration answers, else the semantic model's, else a
    library declaration the word names.

    Args:
        indexer: The workspace indexer to query.
        filepath: Absolute path of the file being edited.
        position: The cursor position (0-based line and character).
        source_lines: The source file split into lines.
        semantic_model: Optional SemanticModel for the fallback.
        library: The library declarations to fall back to; None reads none.

    Returns:
        The hover, or None when nothing answers.
    """
    # Demand-driven deep parse for shared modules
    ensure_deep_parsed(indexer, filepath)

    word = word_at_position(source_lines, position)
    if not word:
        return None

    results = lookup_with_dotted_fallback(indexer, word)

    if not results:
        # Fallback: query the SemanticModel directly when the indexer
        # hasn't cached this symbol (e.g., symbols from included files
        # that were indexed but not yet cached by the indexer).
        hover = _hover_from_semantic_model(
            word, filepath, position, source_lines, semantic_model
        )
        if hover is None and library is not None:
            hover = _hover_from_library(word, filepath, library)
        return hover

    from ivy_lsp.infra.utils.scope_ranking import rank_by_scope

    scope_files = set()
    if hasattr(indexer, "get_scope_files_for_file"):
        scope_files = indexer.get_scope_files_for_file(filepath)
    resolver = getattr(indexer, "resolver", None)
    results = rank_by_scope(results, filepath, scope_files, resolver=resolver)
    sym = results[0].symbol
    content = format_hover_content(sym)
    if content is None:
        return None

    content = _enrich_with_semantic_model(
        content, word, filepath, position, source_lines, semantic_model
    )

    # Add endpoint mirror scope context
    content = _enrich_with_mirror_context(content, word, filepath, indexer)

    return lsp.Hover(
        contents=lsp.MarkupContent(
            kind=lsp.MarkupKind.Markdown,
            value=content,
        ),
    )


def register(server) -> None:
    """Register the textDocument/hover feature handler."""
    from ivy_lsp.lsp.navigation._handler import run_navigation_handler
    from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup

    @server.feature(lsp.TEXT_DOCUMENT_HOVER)
    async def hover(params: lsp.HoverParams) -> Optional[lsp.Hover]:
        result = await run_navigation_handler(
            params,
            server,
            lambda ctx: get_hover_info(
                ctx.indexer,
                ctx.filepath,
                ctx.position,
                ctx.lines,
                ctx.model,
                library=LibraryLookup.of_server(ctx.server),
            ),
            track_active_uri=True,
            trace_method="textDocument/hover",
        )
        try:
            from ivy_lsp.infra.observability import get_tracer

            tracer = get_tracer()
            if tracer is not None:
                lines = server.workspace.get_text_document(
                    params.text_document.uri
                ).source.split("\n")
                word = word_at_position(lines, params.position) if lines else None
                content_len = 0
                if result and result.contents:
                    content_len = len(getattr(result.contents, "value", ""))
                tracer.trace_lsp_request(
                    method="textDocument/hover",
                    filepath=uri_to_path(params.text_document.uri),
                    position=f"{params.position.line}:{params.position.character}",
                    word=word,
                    result_summary=(
                        f"Hover content, {content_len} chars" if result else None
                    ),
                )
        except Exception:
            pass
        return result
