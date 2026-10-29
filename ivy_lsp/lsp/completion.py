"""Completion feature for Ivy LSP."""

from __future__ import annotations

import asyncio
import enum
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from lsprotocol import types as lsp
from lsprotocol.types import SymbolKind

from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.infra.utils import uri_to_path
from ivy_lsp.infra.utils.scope_ranking import label_row_ranker, rank_by_scope
from ivy_lsp.lsp.navigation.hover import detail_with_keyword

MAX_COMPLETIONS = 300

# Load keywords from ivy lexer with frozen fallback.
try:
    from ivy.ivy_lexer import all_reserved

    IVY_KEYWORDS: List[str] = sorted(all_reserved.keys())
except ImportError:
    IVY_KEYWORDS = [
        "action",
        "after",
        "alias",
        "around",
        "assert",
        "assume",
        "attribute",
        "axiom",
        "before",
        "call",
        "class",
        "common",
        "concept",
        "conjecture",
        "constructor",
        "debug",
        "decreases",
        "definition",
        "delegate",
        "derived",
        "destructor",
        "else",
        "ensure",
        "ensures",
        "entry",
        "eventually",
        "execute",
        "exists",
        "explicit",
        "export",
        "extract",
        "false",
        "field",
        "finite",
        "for",
        "forall",
        "forget",
        "fresh",
        "from",
        "function",
        "ghost",
        "global",
        "globally",
        "if",
        "implement",
        "implementation",
        "import",
        "in",
        "include",
        "individual",
        "init",
        "instance",
        "instantiate",
        "interpret",
        "invariant",
        "isa",
        "isolate",
        "let",
        "local",
        "macro",
        "match",
        "maximizing",
        "method",
        "minimizing",
        "mixin",
        "mixord",
        "module",
        "named",
        "null",
        "object",
        "of",
        "old",
        "parameter",
        "params",
        "private",
        "process",
        "progress",
        "proof",
        "property",
        "relation",
        "rely",
        "require",
        "requires",
        "returns",
        "scenario",
        "schema",
        "set",
        "some",
        "specification",
        "state",
        "struct",
        "subclass",
        "tactic",
        "temporal",
        "template",
        "theorem",
        "this",
        "thunk",
        "trigger",
        "true",
        "trusted",
        "type",
        "unfold",
        "unprovable",
        "update",
        "using",
        "var",
        "variant",
        "while",
        "with",
    ]


class CompletionContext(enum.Enum):
    """Context kinds that determine which completion items are offered."""

    DOT_ACCESS = "dot_access"
    INCLUDE = "include"
    AFTER_KEYWORD = "after_keyword"
    GENERAL = "general"


_KIND_TO_COMPLETION = {
    SymbolKind.Class: lsp.CompletionItemKind.Class,
    SymbolKind.Function: lsp.CompletionItemKind.Function,
    SymbolKind.Method: lsp.CompletionItemKind.Method,
    SymbolKind.Module: lsp.CompletionItemKind.Module,
    SymbolKind.Variable: lsp.CompletionItemKind.Variable,
    SymbolKind.Property: lsp.CompletionItemKind.Property,
    SymbolKind.Namespace: lsp.CompletionItemKind.Module,
    SymbolKind.Field: lsp.CompletionItemKind.Field,
    SymbolKind.EnumMember: lsp.CompletionItemKind.EnumMember,
}


def _symbol_kind_to_completion_kind(kind: SymbolKind) -> lsp.CompletionItemKind:
    return _KIND_TO_COMPLETION.get(kind, lsp.CompletionItemKind.Text)


def detect_context(
    line_text: str,
    character: int,
) -> Tuple[CompletionContext, str, str]:
    """Detect completion context from text before cursor.

    Returns (context_type, prefix, scope_name).
    """
    text_before = line_text[:character]

    # 1. Dot access: "identifier." or "identifier.partial"
    dot_match = re.search(r"(\w+(?:\.\w+)*)\.(\w*)$", text_before)
    if dot_match:
        return CompletionContext.DOT_ACCESS, dot_match.group(2), dot_match.group(1)

    # 2. Include
    include_match = re.match(r"^\s*include\s+(\w*)$", text_before)
    if include_match:
        return CompletionContext.INCLUDE, include_match.group(1), ""

    # 3. After keyword (C7)
    kw_match = re.match(
        r"^\s*(type|relation|function|individual|instance|action|var"
        r"|before|after|around|module|object|isolate)\s+(\w*)$",
        text_before,
    )
    if kw_match:
        return CompletionContext.AFTER_KEYWORD, kw_match.group(2), kw_match.group(1)

    # 4. General (extract prefix)
    prefix_match = re.search(r"(\w*)$", text_before)
    prefix = prefix_match.group(1) if prefix_match else ""
    return CompletionContext.GENERAL, prefix, ""


def get_completions(
    indexer,
    filepath: str,
    position: lsp.Position,
    source_lines: List[str],
    requirement_graph: Any = None,
) -> lsp.CompletionList:
    """Compute completion items for the given position.

    A symbol item's detail is its row's alone (``detail_with_keyword``): the
    semantic model adds nothing to it, since a lookup by bare name can reach
    another declaration of the same name. Hover is where the model's facts show.

    Args:
        indexer: The workspace indexer whose rows the items are made from.
        filepath: The file being edited.
        position: The cursor position.
        source_lines: The document's lines.
        requirement_graph: The copy of the requirement graph to read semantic
            completions from, or None.

    Returns:
        The completion items, marked incomplete when a list was cut at
        ``MAX_COMPLETIONS``, so the client asks again as the user types.
    """
    if position.line < 0 or position.line >= len(source_lines):
        return lsp.CompletionList(is_incomplete=False, items=[])

    line_text = source_lines[position.line]
    ctx, prefix, scope_name = detect_context(line_text, position.character)

    if ctx == CompletionContext.DOT_ACCESS:
        items, cut = _dot_access_completions(indexer, filepath, scope_name, prefix)
        return lsp.CompletionList(is_incomplete=cut, items=items)
    elif ctx == CompletionContext.INCLUDE:
        items, cut = _include_completions(indexer, filepath, prefix)
        return lsp.CompletionList(is_incomplete=cut, items=items)
    elif ctx == CompletionContext.AFTER_KEYWORD:
        items = _after_keyword_completions(
            indexer, filepath, prefix, scope_name, requirement_graph
        )
        return lsp.CompletionList(is_incomplete=False, items=items)
    else:
        items, cut = _general_completions(indexer, filepath, prefix)
        # Merge semantic completions when available (C6)
        if requirement_graph is not None:
            block_type = _detect_block_type(source_lines, position.line)
            sem_dicts = compute_semantic_completions(
                requirement_graph,
                filepath,
                position.line,
                block_type,
            )
            kind_map = {
                "variable": lsp.CompletionItemKind.Variable,
                "function": lsp.CompletionItemKind.Function,
                "class": lsp.CompletionItemKind.Class,
            }
            for d in sem_dicts:
                items.append(
                    lsp.CompletionItem(
                        label=d["label"],
                        kind=kind_map.get(
                            d.get("kind", ""), lsp.CompletionItemKind.Text
                        ),
                        detail=d.get("detail"),
                        insert_text=d.get("insertText"),
                        sort_text=d.get("sortText"),
                    )
                )
        return lsp.CompletionList(is_incomplete=cut, items=items)


def _cut(items: List[lsp.CompletionItem]) -> Tuple[List[lsp.CompletionItem], bool]:
    """Return *items* cut at ``MAX_COMPLETIONS``, and whether anything was cut."""
    return items[:MAX_COMPLETIONS], len(items) > MAX_COMPLETIONS


def _label_items(
    indexer, filepath: str, rows_by_label: Dict[str, List[IvySymbol]]
) -> List[lsp.CompletionItem]:
    """Make one item per label, from the row ``rank_label_rows`` puts first.

    A label with one row takes it; the labels keep the order of *rows_by_label*.
    """
    scope_files: set = set()
    if hasattr(indexer, "get_scope_files_for_file"):
        scope_files = indexer.get_scope_files_for_file(filepath)
    rank = label_row_ranker(
        filepath, scope_files, resolver=getattr(indexer, "resolver", None)
    )
    items: List[lsp.CompletionItem] = []
    for label, rows in rows_by_label.items():
        row = rows[0]
        if len(rows) > 1:
            row = rank(rows)[0]
        items.append(
            lsp.CompletionItem(
                label=label,
                kind=_symbol_kind_to_completion_kind(row.kind),
                detail=detail_with_keyword(row),
            )
        )
    return items


def _dot_access_completions(
    indexer, filepath: str, scope_name: str, prefix: str
) -> Tuple[List[lsp.CompletionItem], bool]:
    """Complete children of a named scope (after '.').

    Returns:
        One item per child label, and whether the list was cut.
    """
    symbols = indexer.lookup_qualified_symbols(scope_name)
    if not symbols:
        return [], False

    # Rank parent symbols by layer when duplicates exist across layers
    if len(symbols) > 1 and hasattr(indexer, "get_scope_files_for_file"):
        scope_files = indexer.get_scope_files_for_file(filepath)
        resolver = getattr(indexer, "resolver", None)
        symbols = rank_by_scope(symbols, filepath, scope_files, resolver=resolver)

    rows_by_label: Dict[str, List[IvySymbol]] = {}
    for parent in symbols:
        for child in parent.children:
            if child.synthetic:
                continue
            if prefix and not child.name.lower().startswith(prefix.lower()):
                continue
            rows_by_label.setdefault(child.name, []).append(child)
    return _cut(_label_items(indexer, filepath, rows_by_label))


def _include_completions(
    indexer, filepath: str, prefix: str
) -> Tuple[List[lsp.CompletionItem], bool]:
    """Complete include filenames, scoped to the current file's mirror scope.

    When the file belongs to an endpoint mirror test scope, only files
    within that scope's include closure are offered.  Otherwise falls back
    to all workspace files.
    """
    abs_filepath = os.path.abspath(filepath)

    # Scope filtering: prefer files within the current mirror scope.
    scope_files = None
    if hasattr(indexer, "get_scope_files_for_file"):
        scope_files = indexer.get_scope_files_for_file(filepath)

    all_files = indexer.resolver.find_all_ivy_files()
    items: List[lsp.CompletionItem] = []
    seen: Set[str] = set()
    for fpath in all_files:
        abs_fpath = os.path.abspath(fpath)
        if abs_fpath == abs_filepath:
            continue
        name = os.path.splitext(os.path.basename(fpath))[0]
        if name in seen:
            continue
        if prefix and not name.lower().startswith(prefix.lower()):
            continue
        seen.add(name)

        # Determine if this file is in scope
        in_scope = scope_files is None or abs_fpath in scope_files
        detail = None if in_scope else "out of scope"
        sort_text = f"0{name}" if in_scope else f"1{name}"

        items.append(
            lsp.CompletionItem(
                label=name,
                kind=lsp.CompletionItemKind.File,
                detail=detail,
                sort_text=sort_text,
            )
        )
    return _cut(items)


def _general_completions(
    indexer, filepath: str, prefix: str
) -> Tuple[List[lsp.CompletionItem], bool]:
    """Return one item per label in scope, then the keywords, filtered by prefix.

    The scope's rows come in sorted file order; the labels keep the order in
    which that walk first meets them, so the cut at ``MAX_COMPLETIONS`` is the
    same in every process.

    Returns:
        The items, and whether the list was cut.
    """
    lower_prefix = prefix.lower()
    rows_by_label: Dict[str, List[IvySymbol]] = {}
    for sym in indexer.get_symbols_in_scope(filepath):
        _gather_label_rows(sym, lower_prefix, rows_by_label)
    items = _label_items(indexer, filepath, rows_by_label)
    seen: Set[str] = set(rows_by_label)

    # Keywords
    for kw in IVY_KEYWORDS:
        if kw in seen:
            continue
        if lower_prefix and not kw.startswith(lower_prefix):
            continue
        seen.add(kw)
        items.append(
            lsp.CompletionItem(
                label=kw,
                kind=lsp.CompletionItemKind.Keyword,
            )
        )

    return _cut(items)


def _gather_label_rows(
    sym: IvySymbol,
    lower_prefix: str,
    rows_by_label: Dict[str, List[IvySymbol]],
) -> None:
    """Gather a symbol and its children under their labels, in walk order.

    A synthetic row (a name Ivy's parser invented) is no item; its children
    are still walked.
    """
    if not sym.synthetic and (
        not lower_prefix or sym.name.lower().startswith(lower_prefix)
    ):
        rows_by_label.setdefault(sym.name, []).append(sym)
    for child in sym.children:
        _gather_label_rows(child, lower_prefix, rows_by_label)


def _detect_block_type(source_lines: List[str], line: int) -> str:
    """Scan backwards from *line* to find if cursor is in a before/after/around block."""
    for i in range(line, -1, -1):
        stripped = source_lines[i].strip()
        if re.match(r"^before\s+", stripped):
            return "before"
        elif re.match(r"^after\s+", stripped):
            return "after"
        elif re.match(r"^around\s+", stripped):
            return "around"
        elif re.match(
            r"^(action|type|relation|function|module|object|isolate)\s+", stripped
        ):
            return "body"
    return "body"


def _after_keyword_completions(
    indexer,
    filepath: str,
    prefix: str,
    keyword: str,
    requirement_graph: Any = None,
) -> List[lsp.CompletionItem]:
    """Provide completions after a keyword like 'before', 'after', 'type', etc."""
    items: List[lsp.CompletionItem] = []

    if keyword in ("before", "after", "around"):
        # Suggest the open document's protocol's action names from the graph
        if requirement_graph is not None:
            protocol = requirement_graph.protocol_of(filepath)
            for action in requirement_graph.snapshot().actions.values():
                if action.protocol != protocol:
                    continue
                if not prefix or action.name.lower().startswith(prefix.lower()):
                    items.append(
                        lsp.CompletionItem(
                            label=action.name,
                            kind=lsp.CompletionItemKind.Function,
                            detail=f"action ({keyword} monitor)",
                        )
                    )
    elif keyword in ("type", "relation", "function", "individual", "var"):
        # Suggest sort names from the indexer's symbols
        all_symbols = indexer.get_symbols_in_scope(filepath)
        seen: set = set()
        for sym in all_symbols:
            if sym.kind.name in ("Class",) and sym.name not in seen:
                if not prefix or sym.name.lower().startswith(prefix.lower()):
                    items.append(
                        lsp.CompletionItem(
                            label=sym.name,
                            kind=lsp.CompletionItemKind.Class,
                            detail="sort",
                        )
                    )
                    seen.add(sym.name)

    return items


def compute_semantic_completions(
    graph: Any,
    filepath: str,
    line: int,
    block_type: str,
) -> List[Dict[str, str]]:
    """Compute context-aware completion items from the requirement graph.

    Args:
        graph: RequirementGraph instance (or None), read through one copy of it
            (``snapshot()``)
        filepath: Current file path
        line: Current line number
        block_type: "before", "after", or "body"

    Returns:
        List of dicts with label, detail, kind, insertText, sortText keys.
    """
    if graph is None:
        return []

    from ivy_lsp.core.analysis.requirement_graph import EdgeType

    completions: List[Dict[str, str]] = []

    # Find which action's monitor block we're in; names resolve in the open
    # document's protocol
    snap = graph.snapshot()
    action_name = _find_enclosing_action(snap, filepath, line)
    protocol = graph.protocol_of(filepath)

    if action_name and block_type in ("before", "body"):
        # In before/body blocks: suggest state vars commonly used in require
        reqs = snap.get_requirements_for_action(
            graph.node_id_for(filepath, action_name)
        )
        seen_vars: Set[str] = set()
        for req in reqs:
            for etype, target_id in snap.get_outgoing_edges(req.id):
                if etype == EdgeType.READS:
                    seen_vars.add(target_id)

        # Suggest all the protocol's state vars, prioritizing those already used
        for var_id, var_node in snap.state_vars.items():
            if var_node.protocol != protocol:
                continue
            priority = "high" if var_id in seen_vars else "low"
            completions.append(
                {
                    "label": var_node.name,
                    "detail": f"state var ({priority} relevance)",
                    "kind": "variable",
                    "insertText": var_node.name,
                    "sortText": (
                        "0" + var_node.name
                        if priority == "high"
                        else "1" + var_node.name
                    ),
                }
            )

    elif action_name and block_type == "after":
        # In after blocks: suggest the protocol's state vars commonly written
        written = snap.get_all_state_vars_written()
        for sv in written:
            if sv.protocol != protocol:
                continue
            completions.append(
                {
                    "label": sv.name,
                    "detail": "state var (written by action)",
                    "kind": "variable",
                    "insertText": sv.name,
                    "sortText": "0" + sv.name,
                }
            )

    return completions


def _find_enclosing_action(graph: Any, filepath: str, line: int) -> Optional[str]:
    """Find the action name for the monitor block at the given line.

    Searches requirements in the graph for one whose file matches and
    whose line is within a proximity window (10 lines) of the cursor. The
    caller passes the copy of the graph it reads (``snapshot()``).
    """
    for req in graph.requirements.values():
        if req.file == filepath and abs(req.line - line) <= 10:
            return req.monitor_action
    return None


def register(server) -> None:
    """Register the textDocument/completion feature handler.

    The handler reads the indexer's rows and its requirement graph; it does
    not read the server's semantic model, so each item's detail is its row's.
    """

    @server.feature(
        lsp.TEXT_DOCUMENT_COMPLETION,
        lsp.CompletionOptions(trigger_characters=[".", " "]),
    )
    async def completion(
        params: lsp.CompletionParams,
    ) -> Optional[lsp.CompletionList]:
        uri = params.text_document.uri
        doc = server.workspace.get_text_document(uri)
        if server.indexer is None:
            return None
        lines = doc.source.split("\n") if doc.source else []
        filepath = uri_to_path(uri)
        graph = server.indexer.requirement_graph
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: get_completions(
                server.indexer,
                filepath,
                params.position,
                lines,
                requirement_graph=graph,
            ),
        )
