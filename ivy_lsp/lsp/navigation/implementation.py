"""Go-to-implementation feature for Ivy LSP.

In Ivy, ``before`` and ``after`` monitors are the closest analogue to
"implementations" of an action.  This handler:

* Cursor on an **action declaration** → returns locations of the
  ``before``/``after`` blocks for that action in the file scope, else those of
  related layers.
* Cursor on a **before/after block** → returns the action declaration
  (reverse direction).
* Fallback: delegates to ``goto_definition_by_word``, go-to-definition's lookup
  by the word, without the method-call step of hover and definition.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Union

from lsprotocol import types as lsp

from ivy_lsp.core.patterns import MONITOR_RE
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.name_utils import get_last_component
from ivy_lsp.infra.utils.position_utils import word_at_position
from ivy_lsp.infra.utils.scope_ranking import FileScope
from ivy_lsp.lsp.navigation._handler import (
    scoped_lookup_to_location,
    symbol_to_location,
)

if TYPE_CHECKING:
    from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup

logger = get_logger(__name__)

# Monitor declarations (start of line) come from the canonical grammar. The
# local pattern this replaced required only whitespace after the keyword, so it
# also matched a bare `before` with no action name; canonical MONITOR_RE
# requires the name, which is strictly tighter and not valid Ivy either way.


def goto_implementation(
    indexer,
    filepath: str,
    position: lsp.Position,
    source_lines: List[str],
    semantic_model: Any = None,
    library: Optional["LibraryLookup"] = None,
) -> Optional[Union[lsp.Location, List[lsp.Location]]]:
    """Find implementations of the symbol at cursor.

    For actions: find ``before``/``after`` monitor blocks.
    For monitors: find the action declaration (reverse lookup).

    Args:
        indexer: The workspace indexer to query.
        filepath: Absolute path to the file being edited.
        position: The cursor position (0-based line and character).
        source_lines: The source file split into lines.
        semantic_model: Optional SemanticModel, for the declaration steps.
        library: The library declarations, for the declaration steps; None
            reads none.
    """
    word = word_at_position(source_lines, position)
    if not word:
        return None

    # Determine if cursor is on a before/after line (reverse lookup).
    on_monitor = False
    if position.line < len(source_lines):
        line_text = source_lines[position.line]
        if MONITOR_RE.match(line_text):
            on_monitor = True

    scope = FileScope.of(indexer, filepath)
    if on_monitor:
        # Reverse: cursor is on ``before foo`` → find action ``foo`` declaration.
        return _find_action_declaration(
            indexer, word, filepath, position.line, scope, semantic_model, library
        )
    else:
        # Forward: cursor is on ``action foo`` → find before/after blocks.
        monitors = _find_monitors_for_action(indexer, word, scope)
        if monitors:
            return monitors if len(monitors) != 1 else monitors[0]
        # Fallback: delegate to goto_definition's lookup by the word, without the
        # method-call step that hover and definition alone take.
        from ivy_lsp.lsp.navigation.definition import goto_definition_by_word

        return goto_definition_by_word(
            indexer,
            filepath,
            position,
            source_lines,
            semantic_model=semantic_model,
            library=library,
            scope=scope,
        )


def _is_monitor_detail(detail: Optional[str]) -> bool:
    """Whether a symbol's detail is a ``before``/``after``/``around`` block's."""
    detail_lower = (detail or "").strip().lower()
    return (
        detail_lower.startswith("before ")
        or detail_lower.startswith("after ")
        or detail_lower.startswith("around ")
    )


def _find_monitors_for_action(
    indexer,
    action_name: str,
    scope: FileScope,
) -> List[lsp.Location]:
    """Return the before/after blocks of *action_name*, from the file scope first.

    The blocks in the file scope if any; else those outside it in a related
    layer; never an unrelated layer's. Ordered by file, then line.
    """
    found = []
    last_component = get_last_component(action_name)

    for sym in indexer.lookup_all_symbols():
        # The fallback scanner produces symbols like:
        #   name="connect", detail="before connect(src:cid, dst:cid)", kind=Function
        if not _is_monitor_detail(sym.detail):
            continue

        # Check if this monitor targets the action we're looking for.
        # The symbol name is the dotted path after before/after (e.g. "connect" or
        # "foo.step").
        if sym.name == action_name or sym.name == last_component:
            found.append(sym)

    chosen = [s for s in found if scope.contains(s.file_path or "")]
    if not chosen:
        chosen = [s for s in found if scope.related(s.file_path or "")]
    chosen.sort(key=lambda s: (scope.normalize(s.file_path or ""), s.range[0]))
    return [symbol_to_location(s) for s in chosen]


def _find_action_declaration(
    indexer,
    action_name: str,
    filepath: str,
    line: int,
    scope: FileScope,
    semantic_model: Any = None,
    library: Optional["LibraryLookup"] = None,
) -> Optional[Union[lsp.Location, List[lsp.Location]]]:
    """Find the declaration of an action by name (excluding monitors).

    The rows come from ``jump_rows``' first answering step, the monitors left
    out.
    """
    # Deferred, as the fallback's goto_definition import above is.
    from ivy_lsp.lsp.navigation.definition import jump_rows

    rows = jump_rows(
        indexer,
        action_name,
        filepath,
        line,
        scope,
        semantic_model=semantic_model,
        library=library,
        keep=lambda sl: not _is_monitor_detail(sl.symbol.detail),
    )
    if not rows:
        return None

    locations = [scoped_lookup_to_location(sl) for sl in rows]

    if len(locations) == 1:
        return locations[0]
    return locations


def register(server) -> None:
    """Register the ``textDocument/implementation`` feature handler."""
    from ivy_lsp.lsp.navigation._handler import run_navigation_handler
    from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup

    @server.feature(lsp.TEXT_DOCUMENT_IMPLEMENTATION)
    async def implementation(
        params: lsp.ImplementationParams,
    ) -> Optional[Union[lsp.Location, List[lsp.Location]]]:
        """Handle textDocument/implementation requests."""
        return await run_navigation_handler(
            params,
            server,
            lambda ctx: goto_implementation(
                ctx.indexer,
                ctx.filepath,
                ctx.position,
                ctx.lines,
                semantic_model=ctx.model,
                library=LibraryLookup.of_server(ctx.server),
            ),
            track_active_uri=True,
            trace_method="textDocument/implementation",
        )
