"""Go-to-definition feature for Ivy LSP."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Union

from lsprotocol import types as lsp

from ivy_lsp.core.patterns import INCLUDE_RE as _INCLUDE_RE
from ivy_lsp.core.patterns import NAVIGABLE_DECL_KW
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils import uri_to_path
from ivy_lsp.infra.utils.name_utils import get_last_component
from ivy_lsp.infra.utils.position_utils import make_range, word_at_position
from ivy_lsp.infra.utils.scope_ranking import FileScope, jump_list, rank_label_rows
from ivy_lsp.infra.utils.symbol_resolver import (
    ensure_deep_parsed,
    is_reserved,
    lookup_in_file_scope,
)
from ivy_lsp.lsp.navigation.method_call_rows import method_call_rows

if TYPE_CHECKING:
    from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup

logger = get_logger(__name__)
# Keywords from the canonical grammar; anchoring and capture shape are local.
# The `\w+` capture is deliberate and must not become `[\w.]+`: the consumer
# below compares it against `word.split(".")[-1]`.
_DECL_RE = re.compile(rf"^\s*(?:{NAVIGABLE_DECL_KW})\s+(\w+)")


def goto_definition(
    indexer,
    filepath: str,
    position: lsp.Position,
    source_lines: List[str],
    semantic_model: Any = None,
    library: Optional["LibraryLookup"] = None,
) -> Optional[Union[lsp.Location, List[lsp.Location]]]:
    """Find definition(s) of the symbol at the given position.

    A method call through a value (``v.m``, the cursor on ``m`` or on ``v``) lists
    the row of the member of ``v``'s sort, as the ``CALLS`` edges resolve it: the
    sort's own member on a sort with variants (``method_call_rows``). When ``v`` is
    a state variable written with its object path (``st.p.m``, no receiver), the
    cursor on its last written part (``p``) lists the variable's own row instead,
    on its first written part (``st``) the member's, and on a part in between
    (``b`` of ``a.b.p.m``) what :func:`goto_definition_by_word` lists; written
    unqualified (``p.m`` inside ``st``), its one part lists the member's. Through a
    struct field chain (``p.payload.value``) the cursor on a field lists that
    field's row, and a member of a sort Ivy instantiates from the library
    (``vector[t].append``) the protocol's own row of it, else the library's. Not in
    a module's body (a stated limitation, D33): the edges resolve such a call once
    per copy, and there it answers as :func:`goto_definition_by_word` does. Any
    other word answers as :func:`goto_definition_by_word` does.

    Where a method call's walk knows the sort it has reached and no row holds the
    next name, the files that declare the sort are parsed first, one after another
    until a member row holds it; those parses are for the walk alone, and the
    index keeps the files' rows as it had them. When no row of any kind holds the
    name even then, the sort's own rows are listed.

    Args:
        indexer: A :class:`WorkspaceIndexer` instance to query.
        filepath: Absolute path to the file being edited.
        position: The cursor position (0-based line and character).
        source_lines: The source file split into lines.
        semantic_model: Optional SemanticModel, a later step's source.
        library: The library declarations to resolve into when the
            protocol's own do not answer; None reads none.

    Returns:
        A single :class:`lsp.Location` when exactly one definition is found,
        a list of locations when multiple definitions match,
        or ``None`` when no definition can be located.
    """
    # Demand-driven deep parse for shared modules
    ensure_deep_parsed(indexer, filepath)
    scope = FileScope.of(indexer, filepath)
    # A method call through a value lists the member of its receiver's sort; here,
    # not in ``jump_rows`` or the word's lookup, which go-to-implementation shares.
    members = method_call_rows(
        indexer, filepath, position, source_lines, scope, library
    )
    if members.rows:
        return _locations(members.rows)
    return goto_definition_by_word(
        indexer,
        filepath,
        position,
        source_lines,
        semantic_model=semantic_model,
        library=library,
        scope=scope,
    )


def goto_definition_by_word(
    indexer,
    filepath: str,
    position: lsp.Position,
    source_lines: List[str],
    semantic_model: Any = None,
    library: Optional["LibraryLookup"] = None,
    scope: Optional[FileScope] = None,
) -> Optional[Union[lsp.Location, List[lsp.Location]]]:
    """Find definition(s) of the word at the given position, by the word alone.

    This is go-to-definition without its method-call step, and
    go-to-implementation's fallback. It extracts the word under the cursor from
    *source_lines* at *position*, then queries the *indexer* for matching symbol
    definitions across the workspace. On an ``include`` line's file name it
    answers that file.

    The locations come from the first step of ``jump_rows`` that answers: the
    word's rows in the file scope; the semantic model's nodes in the file scope;
    the library declarations the word names; the word's rows outside the file
    scope in a related layer. A dotted name (``frame.ack``) falls back to its
    shorter suffixes only while they find a row in the file scope. With none, a
    cursor on a declaration's name answers that declaration's own line.

    Args:
        indexer: A :class:`WorkspaceIndexer` instance to query.
        filepath: Absolute path to the file being edited.
        position: The cursor position (0-based line and character).
        source_lines: The source file split into lines.
        semantic_model: Optional SemanticModel, a later step's source.
        library: The library declarations to resolve into when the
            protocol's own do not answer; None reads none.
        scope: The request's file scope when the caller has it; None reads it
            from *indexer*.

    Returns:
        A single :class:`lsp.Location` when exactly one definition is found,
        a list of locations when multiple definitions match,
        or ``None`` when no definition can be located.
    """
    # Demand-driven deep parse for shared modules
    ensure_deep_parsed(indexer, filepath)

    # H5: Check if cursor is on an include line
    if position.line < len(source_lines):
        line_text = source_lines[position.line]
        inc_match = _INCLUDE_RE.match(line_text)
        if inc_match:
            include_name = inc_match.group(1)
            col_start = line_text.index(include_name)
            col_end = col_start + len(include_name)
            if col_start <= position.character < col_end:
                resolved = indexer.resolver.resolve(include_name, filepath)
                if resolved:
                    uri = Path(resolved).as_uri()
                    r = lsp.Range(
                        start=lsp.Position(line=0, character=0),
                        end=lsp.Position(line=0, character=0),
                    )
                    return lsp.Location(uri=uri, range=r)
                return None

    word = word_at_position(source_lines, position)
    if not word:
        return None

    if scope is None:
        scope = FileScope.of(indexer, filepath)
    results = jump_rows(
        indexer,
        word,
        filepath,
        position.line,
        scope,
        semantic_model=semantic_model,
        library=library,
    )

    if not results:
        # H6: If cursor is on a declaration keyword, return self-location
        if position.line < len(source_lines):
            line_text = source_lines[position.line]
            decl_match = _DECL_RE.match(line_text)
            if decl_match and decl_match.group(1) == word.split(".")[-1]:
                uri = Path(filepath).as_uri()
                col = line_text.index(decl_match.group(1))
                r = lsp.Range(
                    start=lsp.Position(line=position.line, character=col),
                    end=lsp.Position(
                        line=position.line, character=col + len(decl_match.group(1))
                    ),
                )
                return lsp.Location(uri=uri, range=r)
        return None

    return _locations(results)


def _locations(rows: list) -> Union[lsp.Location, List[lsp.Location]]:
    """Write *rows* (each with ``filepath`` and ``range``) as definition locations.

    One row gives its location, more give the list of them in order.
    """
    locations = []
    for sl in rows:
        uri = Path(sl.filepath).as_uri() if sl.filepath else ""
        r = make_range(*sl.range)
        locations.append(lsp.Location(uri=uri, range=r))

    if len(locations) == 1:
        return locations[0]
    return locations


def jump_rows(
    indexer,
    word: str,
    filepath: str,
    line: int,
    scope: FileScope,
    semantic_model: Any = None,
    library: Optional["LibraryLookup"] = None,
    keep: Optional[Callable[[Any], bool]] = None,
) -> list:
    """Return the rows a jump to *word* lists, from the first step that answers.

    The steps: the word's rows in the file scope (or, when those are all
    statement rows and a related declaration outside it outranks them, those
    declarations: ``jump_list``); the semantic model's nodes in the file scope;
    the library declarations the word names; the word's rows outside the file
    scope in a related layer. A row outside the file scope is never listed
    beside one inside it, and a reserved word answers only by a declaration on
    the cursor's line.

    Args:
        indexer: The workspace indexer to query.
        word: The word under the cursor.
        filepath: The cursor's file.
        line: The cursor's 0-based line.
        scope: The request's file scope.
        semantic_model: Optional SemanticModel, the second step's source.
        library: The library declarations, the third step's source; None
            reads none.
        keep: Which of the indexer's rows may answer; None keeps every row.

    Returns:
        The rows, best first, each with ``filepath`` and ``range``; empty when
        no step answers.
    """
    rows = lookup_in_file_scope(indexer, word, filepath, line, scope)
    if keep is not None:
        rows = [r for r in rows if keep(r)]
    ranked = rank_label_rows(
        rows,
        filepath,
        scope.scope_files,
        resolver=scope.resolver,
        cursor=(filepath, line),
        scope=scope,
    )
    listed = jump_list(ranked, scope)
    if listed:
        return listed
    if is_reserved(word):
        return []
    if semantic_model is not None:
        nodes = _lookup_via_semantic_model(word, semantic_model, scope)
        if nodes:
            return nodes
    if library is not None:
        found = library.find(word, filepath)
        if found:
            return found
    return ranked


class _SemanticSymbolLoc:
    """Lightweight stand-in for an indexer symbol result."""

    __slots__ = ("filepath", "range")

    def __init__(self, filepath: str, line: int):
        self.filepath = filepath
        self.range = (line - 1, 0, line - 1, 0)


def _lookup_via_semantic_model(
    word: str, semantic_model: Any, scope: FileScope
) -> list:
    """Return the SemanticModel's locations of *word* in the file scope.

    It reads the model's O(1) name index; a dotted word whose name finds none
    falls back to its last part's nodes whose qualified name is the word. Each
    file and line is listed once, as an absolute path, in the name index's
    order: an instance and its own type, or two members of one module
    instance, share a line.
    """
    try:
        results = []
        seen = set()

        def add(node) -> None:
            path = getattr(node, "file", None)
            node_line = getattr(node, "line", None)
            if not path or not node_line or not scope.contains(path):
                return
            key = (scope.normalize(path), node_line)
            if key not in seen:
                seen.add(key)
                results.append(_SemanticSymbolLoc(*key))

        for node in semantic_model.get_nodes_by_name(word):
            add(node)
        if not results and "." in word:
            # Fallback: qualified name — try last segment
            last = get_last_component(word)
            for node in semantic_model.get_nodes_by_name(last):
                if getattr(node, "qualified_name", None) == word:
                    add(node)
        return results
    except Exception:
        logger.debug("semantic model lookup failed", exc_info=True)
        return []


def register(server) -> None:
    """Register the ``textDocument/definition`` feature handler."""
    from ivy_lsp.lsp.navigation._handler import run_navigation_handler
    from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup

    @server.feature(lsp.TEXT_DOCUMENT_DEFINITION)
    async def definition(
        params: lsp.DefinitionParams,
    ) -> Optional[Union[lsp.Location, List[lsp.Location]]]:
        """Handle textDocument/definition requests."""
        result = await run_navigation_handler(
            params,
            server,
            lambda ctx: goto_definition(
                ctx.indexer,
                ctx.filepath,
                ctx.position,
                ctx.lines,
                semantic_model=ctx.model,
                library=LibraryLookup.of_server(ctx.server),
            ),
            track_active_uri=True,
            trace_method="textDocument/definition",
        )
        try:
            from ivy_lsp.infra.observability import get_tracer

            tracer = get_tracer()
            if tracer is not None:
                lines = server.workspace.get_text_document(
                    params.text_document.uri
                ).source.split("\n")
                word = word_at_position(lines, params.position) if lines else None
                loc_count = (
                    len(result)
                    if isinstance(result, list)
                    else (1 if result is not None else 0)
                )
                tracer.trace_lsp_request(
                    method="textDocument/definition",
                    filepath=uri_to_path(params.text_document.uri),
                    position=f"{params.position.line}:{params.position.character}",
                    word=word,
                    result_summary=(f"{loc_count} location(s)" if result else None),
                )
        except Exception:
            pass
        return result
