"""Call hierarchy feature for Ivy LSP.

Provides ``prepareCallHierarchy``, ``incomingCalls``, and ``outgoingCalls``
handlers.

When a :class:`~ivy_lsp.core.semantic.model.SemanticModel` is available the
handlers first query its ``CALLS`` edges:

* **Incoming calls** to action ``foo`` are the actions with a ``CALLS`` edge
  into ``foo``.
* **Outgoing calls** from action ``foo`` are the actions ``foo`` has a
  ``CALLS`` edge to. A ``call`` in a ``before foo`` / ``after foo`` monitor or
  an ``implement foo`` is ``foo``'s own, so it is among ``foo``'s outgoing
  calls; no monitor is ever an incoming caller.

Only when the model path yields no results do the handlers fall back to the
brute-force regex scanning of the source text:

* **Incoming calls** to action ``foo`` are: other actions whose bodies
  reference ``foo``, plus ``before foo`` / ``after foo`` monitor blocks.
* **Outgoing calls** from action ``foo`` are: action names referenced in
  ``foo``'s body and in its associated ``before``/``after`` blocks.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

from lsprotocol import types as lsp

from ivy_lsp.core.parsing.symbols import is_monitor_symbol
from ivy_lsp.core.semantic.node_filters import nodes_of_type
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils import uri_to_path
from ivy_lsp.infra.utils.name_utils import get_last_component
from ivy_lsp.infra.utils.position_utils import make_range, word_at_position
from ivy_lsp.infra.utils.scope_ranking import FileScope, rank_label_rows
from ivy_lsp.infra.utils.symbol_resolver import lookup_in_file_scope
from ivy_lsp.lsp.client_address import at_client_addresses

if TYPE_CHECKING:
    from ivy_lsp.core.semantic.model import SemanticModel

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_containing_symbol(symbols: List, target_line: int):
    """Find the symbol whose range encloses *target_line*.

    Scans a flat list of ``IvySymbol`` (with ``.range`` = (sl, sc, el, ec))
    and returns the one whose start line is closest to *target_line* without
    exceeding it.  This is a best-effort heuristic since Ivy symbols from
    the fallback scanner only have single-line ranges.
    """
    best = None
    best_line = -1
    for sym in symbols:
        sym_line = sym.range[0]  # 0-based start line
        if sym_line <= target_line and sym_line > best_line:
            best = sym
            best_line = sym_line
    return best


def _is_action_symbol(sym) -> bool:
    """Return True if *sym* is an action/relation/function declaration (not a monitor).

    Actions use SymbolKind.Method; pure functions/relations use
    SymbolKind.Function.  Both are callable, so both are eligible for
    call hierarchy.
    """
    from lsprotocol.types import SymbolKind

    if sym.kind not in (SymbolKind.Function, SymbolKind.Method):
        return False
    return not is_monitor_symbol(sym.detail or "")


def _get_action_symbols(indexer) -> Dict[str, List]:
    """Build a name → [IvySymbol] map for all action-like symbols."""
    result: Dict[str, List] = defaultdict(list)
    for sym in indexer.lookup_all_symbols():
        if _is_action_symbol(sym):
            result[sym.name].append(sym)
    return result


# ---------------------------------------------------------------------------
# Semantic-model helpers
# ---------------------------------------------------------------------------


def _find_symbol_node_id(
    model: SemanticModel, name: str, filepath: str, start_line: Optional[int] = None
) -> Optional[str]:
    """Find a :class:`SymbolNode` ID in *model* matching *name* and *file*.

    The node of the name in the file on the item's 0-based *start_line* comes
    first, so of two same-named actions in one file the item's own is found;
    with none there, or no line, the first of the name in the file, then the
    first of the name anywhere.
    """
    from ivy_lsp.core.semantic.nodes import SymbolNode

    last = get_last_component(name)
    candidates = nodes_of_type(model.get_nodes_by_name(last), SymbolNode)
    if start_line is not None:
        # A node's line is 1-based; an item's is 0-based.
        for sn in candidates:
            if (sn.name == last or sn.qualified_name == name) and (
                sn.file == filepath and sn.line == start_line + 1
            ):
                return sn.id
    # Prefer match scoped to the file.
    for sn in candidates:
        if (sn.name == last or sn.qualified_name == name) and (
            not filepath or sn.file == filepath
        ):
            return sn.id
    # Fallback: match by name only.
    for sn in candidates:
        if sn.name == last or sn.qualified_name == name:
            return sn.id
    return None


def _node_to_call_hierarchy_item(
    model: SemanticModel, node_id: str
) -> Optional[lsp.CallHierarchyItem]:
    """Convert a :class:`SymbolNode` to a :class:`CallHierarchyItem`.

    A missing node, or one with no name, gives no item.
    """
    node = model.get_node(node_id)
    if node is None:
        return None
    name = getattr(node, "name", None)
    if not name:
        return None

    from lsprotocol.types import SymbolKind

    filepath = getattr(node, "file", "")
    if filepath:
        p = Path(filepath)
        uri = p.as_uri() if p.is_absolute() else ""
    else:
        uri = ""
    # A node's line is 1-based; an LSP range's is 0-based.
    line = max(getattr(node, "line", 0) - 1, 0)

    r = make_range(line, 0, line, len(name))
    return lsp.CallHierarchyItem(
        name=name,
        kind=SymbolKind.Function,
        uri=uri,
        range=r,
        selection_range=r,
        detail=getattr(node, "kind", ""),
    )


# ---------------------------------------------------------------------------
# prepareCallHierarchy
# ---------------------------------------------------------------------------


def prepare_call_hierarchy(
    indexer,
    filepath: str,
    position: lsp.Position,
    source_lines: List[str],
) -> Optional[List[lsp.CallHierarchyItem]]:
    """Return a CallHierarchyItem for the action/monitor at cursor."""
    word = word_at_position(source_lines, position)
    if not word:
        return None

    scope = FileScope.of(indexer, filepath)
    # Rank results — the declaration on the cursor's line first, then a
    # declaration before a statement, the nearest by scope, the first by
    # place; a row outside the file scope in an unrelated layer never answers
    results = rank_label_rows(
        lookup_in_file_scope(indexer, word, filepath, position.line, scope),
        filepath,
        scope.scope_files,
        resolver=scope.resolver,
        cursor=(filepath, position.line),
        scope=scope,
    )
    if not results:
        return None
    sl = results[0]
    sym = sl.symbol

    # Only actions and monitors make sense for call hierarchy.
    from lsprotocol.types import SymbolKind

    if sym.kind not in (SymbolKind.Function, SymbolKind.Method):
        return None

    uri = Path(sl.filepath).as_uri() if sl.filepath else ""
    r = make_range(*sl.range)

    item = lsp.CallHierarchyItem(
        name=sym.name,
        kind=sym.kind,
        uri=uri,
        range=r,
        selection_range=r,
        detail=sym.detail or "",
        data=json.dumps({"name": word, "filepath": sl.filepath or ""}),
    )

    return [item]


# ---------------------------------------------------------------------------
# Shared model-query helper
# ---------------------------------------------------------------------------


def _query_model_edges(
    model: SemanticModel,
    item_name: str,
    item_filepath: str,
    direction: str,
    edge_types: frozenset,
    make_result,
    start_line: Optional[int] = None,
) -> Optional[list]:
    """Query the semantic model for call hierarchy edges.

    Returns a list of results when edges are found, or ``None`` to signal
    that the caller should fall back to regex scanning.
    """
    node_id = _find_symbol_node_id(model, item_name, item_filepath, start_line)
    if node_id is None:
        return None
    get_edges = model.get_incoming if direction == "incoming" else model.get_outgoing
    results = []
    for etype, other_id in get_edges(node_id):
        if etype in edge_types:
            item = _node_to_call_hierarchy_item(model, other_id)
            if item:
                results.append(make_result(item))
    return results if results else None


# ---------------------------------------------------------------------------
# incomingCalls
# ---------------------------------------------------------------------------


def get_incoming_calls(
    indexer,
    item_name: str,
    item_filepath: str,
    model: Optional[SemanticModel] = None,
    start_line: Optional[int] = None,
) -> List[lsp.CallHierarchyIncomingCall]:
    """Find all actions/monitors that reference *item_name*.

    When *model* is provided its ``CALLS`` edges are queried first, where a
    call in a monitor or an ``implement`` of X is X's; the regex-based
    scanner, which also names monitor blocks, is used as a fallback. The
    item's 0-based *start_line* picks its node among same-named ones in its
    file.
    """
    if model is not None:
        from ivy_lsp.core.semantic.edges import SemanticEdgeType

        results = _query_model_edges(
            model,
            item_name,
            item_filepath,
            direction="incoming",
            edge_types=frozenset({SemanticEdgeType.CALLS}),
            make_result=lambda item: lsp.CallHierarchyIncomingCall(
                from_=item,
                from_ranges=[item.range],
            ),
            start_line=start_line,
        )
        if results is not None:
            return results

    return _get_incoming_calls_regex(indexer, item_name, item_filepath)


def _get_incoming_calls_regex(
    indexer,
    item_name: str,
    item_filepath: str,
) -> List[lsp.CallHierarchyIncomingCall]:
    """Regex-based incoming-call scanner (brute-force fallback)."""
    # Search for references across the workspace (same approach as references.py).
    last_component = get_last_component(item_name)
    pattern = re.compile(r"\b" + re.escape(last_component) + r"\b")

    all_files = indexer.resolver.find_all_ivy_files()

    # Group references by their containing symbol.
    callers: Dict[str, Dict] = {}  # key = "filepath:line" of containing symbol

    for fpath in all_files:
        try:
            source = Path(fpath).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        file_lines = source.split("\n")
        file_symbols = indexer.get_symbols(fpath)

        for line_no, line in enumerate(file_lines):
            for match in pattern.finditer(line):
                # Skip the declaration itself.
                abs_fpath = str(Path(fpath).resolve())
                abs_item = str(Path(item_filepath).resolve()) if item_filepath else ""
                if abs_fpath == abs_item:
                    # Check if this is on the symbol's own declaration line.
                    results = indexer.lookup_symbol(item_name)
                    if results and any(sl.range[0] == line_no for sl in results):
                        continue

                # Find the containing symbol for this reference.
                container = _find_containing_symbol(file_symbols, line_no)
                if container is None:
                    continue
                # Skip if the container IS the target symbol itself.
                if container.name == last_component and not is_monitor_symbol(
                    container.detail or ""
                ):
                    continue

                key = f"{fpath}:{container.range[0]}"
                if key not in callers:
                    callers[key] = {
                        "symbol": container,
                        "filepath": fpath,
                        "from_ranges": [],
                    }
                callers[key]["from_ranges"].append(
                    make_range(line_no, match.start(), line_no, match.end())
                )

    # Convert to CallHierarchyIncomingCall objects.
    results = []
    for info in callers.values():
        sym = info["symbol"]
        fpath = info["filepath"]
        uri = Path(fpath).as_uri()
        r = make_range(*sym.range)

        from_item = lsp.CallHierarchyItem(
            name=sym.name,
            kind=sym.kind,
            uri=uri,
            range=r,
            selection_range=r,
            detail=sym.detail or "",
        )
        results.append(
            lsp.CallHierarchyIncomingCall(
                from_=from_item,
                from_ranges=info["from_ranges"],
            )
        )

    return results


# ---------------------------------------------------------------------------
# outgoingCalls
# ---------------------------------------------------------------------------


def get_outgoing_calls(
    indexer,
    item_name: str,
    item_filepath: str,
    model: Optional[SemanticModel] = None,
    start_line: Optional[int] = None,
) -> List[lsp.CallHierarchyOutgoingCall]:
    """Find all actions referenced in the body of *item_name*.

    When *model* is provided the semantic graph is queried first; the
    regex-based scanner is used as a fallback. The item's 0-based
    *start_line* picks its node among same-named ones in its file.
    """
    if model is not None:
        from ivy_lsp.core.semantic.edges import SemanticEdgeType

        results = _query_model_edges(
            model,
            item_name,
            item_filepath,
            direction="outgoing",
            edge_types=frozenset({SemanticEdgeType.CALLS}),
            make_result=lambda item: lsp.CallHierarchyOutgoingCall(
                to=item,
                from_ranges=[item.range],
            ),
            start_line=start_line,
        )
        if results is not None:
            return results

    return _get_outgoing_calls_regex(indexer, item_name, item_filepath)


def _get_outgoing_calls_regex(
    indexer,
    item_name: str,
    item_filepath: str,
) -> List[lsp.CallHierarchyOutgoingCall]:
    """Regex-based outgoing-call scanner (brute-force fallback)."""
    # Get the body text: lines after the declaration up to the next declaration.
    try:
        source = Path(item_filepath).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    file_lines = source.split("\n")
    file_symbols = indexer.get_symbols(item_filepath)

    # Find the declaration line for item_name.
    last_component = get_last_component(item_name)
    decl_line = None
    for sym in file_symbols:
        if sym.name == last_component or sym.name == item_name:
            decl_line = sym.range[0]  # 0-based
            break

    if decl_line is None:
        return []

    # Find the end of this symbol's scope: next top-level declaration line or EOF.
    sorted_lines = sorted(set(s.range[0] for s in file_symbols))
    idx = sorted_lines.index(decl_line) if decl_line in sorted_lines else -1
    if idx >= 0 and idx + 1 < len(sorted_lines):
        end_line = sorted_lines[idx + 1]
    else:
        end_line = len(file_lines)

    # Extract body lines.
    body_lines = file_lines[decl_line + 1 : end_line]

    # Build a set of known action names in the workspace.
    action_symbols = _get_action_symbols(indexer)

    # Scan body for references to known actions.
    outgoing: Dict[str, Dict] = {}

    for action_name, action_locs in action_symbols.items():
        if action_name == last_component:
            continue  # Skip self-references for outgoing.

        pattern = re.compile(r"\b" + re.escape(action_name) + r"\b")
        for body_line_idx, body_line in enumerate(body_lines):
            for match in pattern.finditer(body_line):
                actual_line = decl_line + 1 + body_line_idx
                if action_name not in outgoing:
                    # Use the first location of the action as the target.
                    target_sym = action_locs[0]
                    target_uri = (
                        Path(target_sym.file_path).as_uri()
                        if target_sym.file_path
                        else ""
                    )
                    target_range = make_range(*target_sym.range)
                    outgoing[action_name] = {
                        "to": lsp.CallHierarchyItem(
                            name=target_sym.name,
                            kind=target_sym.kind,
                            uri=target_uri,
                            range=target_range,
                            selection_range=target_range,
                            detail=target_sym.detail or "",
                        ),
                        "from_ranges": [],
                    }
                outgoing[action_name]["from_ranges"].append(
                    make_range(actual_line, match.start(), actual_line, match.end())
                )

    return [
        lsp.CallHierarchyOutgoingCall(
            to=info["to"],
            from_ranges=info["from_ranges"],
        )
        for info in outgoing.values()
    ]


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def register(server) -> None:
    """Register call hierarchy feature handlers."""
    from ivy_lsp.lsp.navigation._handler import run_navigation_handler

    @server.feature(lsp.TEXT_DOCUMENT_PREPARE_CALL_HIERARCHY)
    async def prepare(
        params: lsp.CallHierarchyPrepareParams,
    ) -> Optional[List[lsp.CallHierarchyItem]]:
        """Handle textDocument/prepareCallHierarchy requests."""
        return await run_navigation_handler(
            params,
            server,
            lambda ctx: prepare_call_hierarchy(
                ctx.indexer,
                ctx.filepath,
                ctx.position,
                ctx.lines,
            ),
            trace_method="textDocument/prepareCallHierarchy",
        )

    @server.feature(lsp.CALL_HIERARCHY_INCOMING_CALLS)
    async def incoming_calls(
        params: lsp.CallHierarchyIncomingCallsParams,
    ) -> Optional[List[lsp.CallHierarchyIncomingCall]]:
        """Handle callHierarchy/incomingCalls requests."""
        try:
            if server.indexer is None:
                return None
            item = params.item
            data = (
                json.loads(item.data)
                if isinstance(item.data, str)
                else (item.data or {})
            )
            name = data.get("name", item.name)
            filepath = data.get("filepath", uri_to_path(item.uri))
            sem_model = getattr(server, "semantic_model", None)
            loop = asyncio.get_running_loop()
            line = item.range.start.line
            return await loop.run_in_executor(
                None,
                lambda: at_client_addresses(
                    server,
                    get_incoming_calls(server.indexer, name, filepath, sem_model, line),
                    item.uri,
                ),
            )
        except Exception:
            logger.warning("incomingCalls handler failed", exc_info=True)
            return None

    @server.feature(lsp.CALL_HIERARCHY_OUTGOING_CALLS)
    async def outgoing_calls(
        params: lsp.CallHierarchyOutgoingCallsParams,
    ) -> Optional[List[lsp.CallHierarchyOutgoingCall]]:
        """Handle callHierarchy/outgoingCalls requests."""
        try:
            if server.indexer is None:
                return None
            item = params.item
            data = (
                json.loads(item.data)
                if isinstance(item.data, str)
                else (item.data or {})
            )
            name = data.get("name", item.name)
            filepath = data.get("filepath", uri_to_path(item.uri))
            sem_model = getattr(server, "semantic_model", None)
            loop = asyncio.get_running_loop()
            line = item.range.start.line
            return await loop.run_in_executor(
                None,
                lambda: at_client_addresses(
                    server,
                    get_outgoing_calls(server.indexer, name, filepath, sem_model, line),
                    item.uri,
                ),
            )
        except Exception:
            logger.warning("outgoingCalls handler failed", exc_info=True)
            return None
