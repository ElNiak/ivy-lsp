"""Hover information feature for Ivy LSP."""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING, List, Optional

from lsprotocol import types as lsp
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.statements import (
    continues,
    cut_statement,
    declaration_statement,
    split_detail_keyword,
)
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.parsing.tiered_extractor import action_signature
from ivy_lsp.core.patterns import ACTION_SIG_RE, EXPORT_RE, IMPORT_RE
from ivy_lsp.core.semantic.node_filters import nodes_of_type
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils import uri_to_path
from ivy_lsp.infra.utils.name_utils import get_last_component
from ivy_lsp.infra.utils.position_utils import word_at_position
from ivy_lsp.infra.utils.scope_ranking import FileScope, rank_label_rows
from ivy_lsp.infra.utils.symbol_resolver import (
    ensure_deep_parsed,
    is_reserved,
    lookup_in_file_scope,
)
from ivy_lsp.lsp.navigation.method_call_rows import method_call_rows

if TYPE_CHECKING:
    from ivy_lsp.core.indexer.workspace_indexer import SymbolLocation
    from ivy_lsp.core.semantic.nodes import TypeNode
    from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup

logger = get_logger(__name__)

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

# The sort Ivy's parser writes after a relation's parameters (``(X:t) : bool``).
_RELATION_SORT_RE = re.compile(r"\s*:\s*bool$")

#: The line a hover shows when its declaration lies outside the file scope.
OUTSIDE_FILE_SCOPE = "*Outside this file's scope*"

#: The line a hover shows when a sort's own declaration answers for a member of it
#: that no row declares; ``member`` is the member's name.
NO_DECLARATION_FOUND = (
    "*Member `{member}` of this sort: no declaration of it was found*"
)


def _relative_path(filepath: str) -> str:
    """Shorten an absolute path to one relative to protocol-testing/ or ivy/include/."""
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


def _enum_variants(detail: str) -> str:
    """Read an ``enum: red, blue`` detail as its braced variants: ``{red, blue}``."""
    return "{" + detail[len("enum:") :].strip() + "}"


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
    if declaration_statement(symbol.name, detail, symbol.kind) is not None:
        return detail
    _, detail = split_detail_keyword(detail)
    if detail.startswith("enum:"):
        return f"{keyword} = {_enum_variants(detail)}"
    return f"{keyword} {detail}".rstrip()


def _hover_keyword(symbol: IvySymbol) -> str:
    """The keyword hover writes before a row's name.

    The keyword the row's declaration is written with, as its reading recorded
    it (a struct field's row, written with none, holds ``field``); an action's
    row keeps ``action``, as the export or import of an action has a row of its
    own; a row with no recorded keyword reads its kind's word.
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
            line = cut_statement(detail[action.start(1) :], symbol.kind)
            if continues(line):
                return f"action {line} …"
            detail = action_signature(action.group(2), action.group(3))

    statement = declaration_statement(symbol.name, detail, symbol.kind)
    if statement:
        return statement

    # A detail led by a keyword (the regular-expression scan's ``module``) gives
    # that keyword to a row whose reading recorded none.
    detail_keyword, detail = split_detail_keyword(detail)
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


def format_hover_content(
    symbol: Optional[IvySymbol],
    outside_scope: bool = False,
    missing_member: Optional[str] = None,
) -> Optional[str]:
    """Format an IvySymbol as a Markdown hover string.

    Args:
        symbol: The declaration to show; None gives None.
        outside_scope: Whether to say, after where it is defined, that it lies
            outside the hovered file's scope.
        missing_member: The name of a member of this declaration's sort that the
            hover was asked for and no row declares; None says nothing of one.

    Returns:
        The Markdown text, or None for no symbol.
    """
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
    if outside_scope:
        lines.append(OUTSIDE_FILE_SCOPE)
    if missing_member is not None:
        lines.append(NO_DECLARATION_FOUND.format(member=missing_member))

    # Show children count for container symbols (objects, modules)
    if symbol.children:
        n = len(symbol.children)
        lines.append(f"*Members:* {n}")

    return "\n".join(lines)


def _enrich_with_semantic_model(
    content: str,
    filepath: str,
    position: lsp.Position,
    semantic_model,
) -> str:
    """Add the RFC requirement of an annotation on the cursor's line to hover.

    This is hover's only line from the model: no line is read from a model
    node found by the hovered word's name, which may be another declaration's.
    """
    if semantic_model is None:
        return content

    from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement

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

    if extra_parts:
        content += "\n\n---\n" + "\n".join(extra_parts)

    return content


def _type_signature(tn: TypeNode) -> str:
    """Return a type node's declaration: ``type t``, or ``type t = {a, b}``."""
    if tn.is_enum and tn.variants:
        return f"type {tn.qualified_name} = {{{', '.join(tn.variants)}}}"
    return f"type {tn.qualified_name}"


def _hover_from_semantic_model(
    word: str,
    filepath: str,
    position: lsp.Position,
    semantic_model,
    scope: FileScope,
    outside: bool = False,
) -> Optional[lsp.Hover]:
    """Build hover info from the SemanticModel's nodes of *word*.

    Without *outside*, only nodes in the file scope answer, the nearest first
    (a dotted word falls back to its last part, kept in the file scope). With
    it, only the full name's nodes outside the file scope in a related layer
    answer, and the hover says so. It shows the first symbol node's signature
    and the RFC requirement of an annotation on the cursor's line; after a
    symbol's signature, one type of the symbol's name: the instance's own type
    (``<qualified name>.<name>``) when the model holds it, else the first
    in the file scope.
    """
    if semantic_model is None:
        return None

    from ivy_lsp.core.semantic.nodes import SymbolNode, TypeNode

    def keep(node) -> bool:
        path = getattr(node, "file", None) or ""
        if outside:
            return not scope.contains(path) and scope.related(path)
        return scope.contains(path)

    def nearest(nodes: list) -> list:
        return sorted(
            (n for n in nodes if keep(n)),
            key=lambda n: (scope.score(n.file), scope.normalize(n.file), n.line),
        )

    # Search entries matching the word via O(1) name index
    all_matches = semantic_model.get_nodes_by_name(word)
    matches = nearest(nodes_of_type(all_matches, SymbolNode))
    type_matches = nearest(nodes_of_type(all_matches, TypeNode))

    if not matches and not type_matches and "." in word and not outside:
        last = get_last_component(word)
        all_by_last = semantic_model.get_nodes_by_name(last)
        by_last = nearest(nodes_of_type(all_by_last, SymbolNode))
        suffix = [sn for sn in by_last if sn.qualified_name.endswith(word)]
        matches = suffix if suffix else by_last
        if not type_matches:
            type_matches = [
                n
                for n in nearest(nodes_of_type(all_by_last, TypeNode))
                if n.qualified_name.endswith(word)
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
        # Ivy's syntax per kind: an action's results go in ``returns (...)``,
        # a function's range and an individual's sort after a colon.
        ret_str = ""
        if sn.kind == "action":
            if sn.return_sort:
                ret_str = f" returns ({sn.return_sort})"
        elif sn.kind == "individual":
            if sn.sort_name:
                ret_str = f" : {sn.sort_name}"
        elif sn.return_sort:
            ret_str = f" : {sn.return_sort}"
        sig = f"{keyword} {sn.qualified_name}{param_str}{ret_str}"
        parts.append(f"```ivy\n{sig}\n```")
        if sn.file:
            rel = _relative_path(sn.file)
            parts.append(f"\n*Defined in: {rel}:{sn.line}*")
        if outside:
            parts.append(OUTSIDE_FILE_SCOPE)
        # An instance shares its name with the type its module declares as
        # ``this`` (``idx.idx`` for ``idx``): show that type after the symbol,
        # else the first type of the name in the file scope.
        same_name_types = nodes_of_type(
            semantic_model.get_nodes_by_name(sn.name), TypeNode
        )
        own_qualified_name = f"{sn.qualified_name}.{sn.name}"
        in_scope_types = [
            t for t in same_name_types if scope.contains(getattr(t, "file", None) or "")
        ]
        own_type = next(
            (t for t in same_name_types if t.qualified_name == own_qualified_name),
            in_scope_types[0] if in_scope_types else None,
        )
        if own_type is not None:
            parts.append(f"```ivy\n{_type_signature(own_type)}\n```")
            if own_type.file and (own_type.file, own_type.line) != (sn.file, sn.line):
                rel = _relative_path(own_type.file)
                parts.append(f"\n*Defined in: {rel}:{own_type.line}*")
    elif type_matches:
        tn = type_matches[0]
        parts.append(f"```ivy\n{_type_signature(tn)}\n```")
        if tn.file:
            rel = _relative_path(tn.file)
            parts.append(f"\n*Defined in: {rel}:{tn.line}*")
        if outside:
            parts.append(OUTSIDE_FILE_SCOPE)

    if not parts:
        return None

    content = "\n".join(parts)

    # Add the RFC requirement of an annotation on the cursor's line
    content = _enrich_with_semantic_model(content, filepath, position, semantic_model)

    return lsp.Hover(
        contents=lsp.MarkupContent(
            kind=lsp.MarkupKind.Markdown,
            value=content,
        ),
    )


def _enrich_with_mirror_context(
    content: str,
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
    return _library_hover(found[0])


def _library_hover(declaration: "SymbolLocation") -> Optional[lsp.Hover]:
    """Build one library declaration's hover, with a line naming its library file.

    Args:
        declaration: A library declaration as ``LibraryLookup.find`` gives it, with
            ``symbol`` and ``filepath``.

    Returns:
        The hover, or None when the declaration formats to nothing.
    """
    content = format_hover_content(declaration.symbol)
    if content is None:
        return None
    content += (
        f"\n\n*Library declaration* in `{os.path.basename(declaration.filepath)}`"
    )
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

    A method call through a value (``v.m``, the cursor on ``m`` or on ``v``) shows
    the row of the member of ``v``'s sort, as the ``CALLS`` edges resolve it, the
    sort's own member on a sort with variants (``method_call_rows``). When ``v`` is
    a state variable written with its object path (``st.p.m``, no receiver), the
    cursor on its last written part (``p``) shows the variable's own row instead,
    on its first written part (``st``) the member's, and on a part in between
    (``b`` of ``a.b.p.m``) what the word shows; written unqualified (``p.m`` inside
    ``st``), its one part shows the member's. Through a struct field chain
    (``p.payload.value``) the cursor on a field shows that field's row, and a
    member of a sort Ivy instantiates from the library (``vector[t].append``) the
    protocol's own row of it, else the library's declaration, marked as the
    library's step marks it. Not in a module's body (a stated limitation, D33): the
    edges resolve such a call once per copy, and there the word's own rows answer,
    ranked as any word's. Any other word answers from the file scope first: the
    word's row when any row of the word lies in the file scope; else a
    semantic-model node in the file scope; else a library declaration the word
    names; else a row, then a node, outside the file scope in a related layer, with
    a line saying so. A row or node outside the file scope in an unrelated layer
    never answers, and a reserved word takes none, but for a declaration on the
    cursor's line.

    Where a method call's walk knows the sort it has reached and no row holds the
    next name, the files that declare the sort are parsed first, one after another
    until a member row holds it; those parses are for the walk alone, and the
    index keeps the files' rows as it had them. When no row of any kind holds the
    name even then, the sort's own row is shown, with a line saying that no
    declaration of the member was found (``NO_DECLARATION_FOUND``).

    Args:
        indexer: The workspace indexer to query.
        filepath: Absolute path of the file being edited.
        position: The cursor position (0-based line and character).
        source_lines: The source file split into lines.
        semantic_model: Optional SemanticModel: a later step's source, and the
            RFC requirement of an annotation on the cursor's line.
        library: The library declarations to fall back to; None reads none.

    Returns:
        The hover, or None when nothing answers.
    """
    # Demand-driven deep parse for shared modules
    ensure_deep_parsed(indexer, filepath)

    word = word_at_position(source_lines, position)
    if not word:
        return None

    scope = FileScope.of(indexer, filepath)
    # A method call through a value shows the member of its receiver's sort.
    members = method_call_rows(
        indexer, filepath, position, source_lines, scope, library
    )
    if members.library and members.rows:
        # A library declaration that formats to nothing falls through to the word.
        library_hover = _library_hover(members.rows[0])
        if library_hover is not None:
            return library_hover
    elif members.rows:
        return _row_hover(
            members.rows[0],
            filepath,
            position,
            indexer,
            semantic_model,
            missing_member=members.missing,
        )
    # The declaration on the cursor's line first, then a declaration before a
    # statement, the nearest by scope, the first by place; behind the wall.
    rows = rank_label_rows(
        lookup_in_file_scope(indexer, word, filepath, position.line, scope),
        filepath,
        scope.scope_files,
        resolver=scope.resolver,
        cursor=(filepath, position.line),
        scope=scope,
    )
    if any(scope.contains(r.filepath) for r in rows):
        return _row_hover(rows[0], filepath, position, indexer, semantic_model)
    if is_reserved(word):
        return None

    hover = _hover_from_semantic_model(word, filepath, position, semantic_model, scope)
    if hover is None and library is not None:
        hover = _hover_from_library(word, filepath, library)
    if hover is None and rows:
        hover = _row_hover(
            rows[0], filepath, position, indexer, semantic_model, outside_scope=True
        )
    if hover is None:
        hover = _hover_from_semantic_model(
            word, filepath, position, semantic_model, scope, outside=True
        )
    return hover


def _row_hover(
    row,
    filepath: str,
    position: lsp.Position,
    indexer,
    semantic_model,
    outside_scope: bool = False,
    missing_member: Optional[str] = None,
) -> Optional[lsp.Hover]:
    """Build one row's hover, with the cursor line's RFC requirement and mirrors."""
    content = format_hover_content(
        row.symbol, outside_scope=outside_scope, missing_member=missing_member
    )
    if content is None:
        return None

    content = _enrich_with_semantic_model(content, filepath, position, semantic_model)

    # Add endpoint mirror scope context
    content = _enrich_with_mirror_context(content, filepath, indexer)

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
