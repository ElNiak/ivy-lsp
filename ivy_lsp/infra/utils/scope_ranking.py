"""Scope- and layer-aware ranking for symbol lookup results."""

import os
from typing import Any, Callable, Dict, Optional, Set, Tuple

from ivy_lsp.core.parsing.symbols import STATEMENT_KEYWORDS


def get_layer_scope(resolver, filepath: str) -> Optional[Set[str]]:
    """Return the set of layer IDs visible from *filepath*.

    Includes the file's own layer plus all upstream ``depends_on`` layers
    (transitively).  Returns ``None`` when layer staging is not active,
    meaning no filtering should be applied.
    """
    if (
        not resolver
        or not hasattr(resolver, "_file_to_layer")
        or not resolver._file_to_layer
    ):
        return None

    norm = os.path.normpath(os.path.abspath(filepath))
    current_layer = resolver._file_to_layer.get(norm)
    if current_layer is None:
        return None

    layer_by_id = getattr(resolver, "_layer_by_id", {})
    if not layer_by_id:
        return None

    # Walk depends_on upward (transitively) to collect visible layers.
    visible: Set[str] = set()
    queue = [current_layer]
    while queue:
        lid = queue.pop()
        if lid in visible:
            continue
        visible.add(lid)
        layer_obj = layer_by_id.get(lid)
        if layer_obj and hasattr(layer_obj, "depends_on"):
            for dep in layer_obj.depends_on:
                if dep not in visible:
                    queue.append(dep)

    return visible


def _row_raw_path(r) -> str:
    """Return the path a row of either shape carries, as stored."""
    # Support both SymbolLocation.filepath and IvySymbol.file_path
    return getattr(r, "filepath", None) or getattr(r, "file_path", None) or ""


def _row_path(r) -> str:
    """Return the normalized absolute path of a row of either shape."""
    return os.path.normpath(os.path.abspath(_row_raw_path(r)))


def _current_layer(resolver, current_norm: str) -> Optional[str]:
    """Return the requesting file's layer, if layer staging is active."""
    if resolver and hasattr(resolver, "_file_to_layer"):
        layer: Optional[str] = resolver._file_to_layer.get(current_norm)
        return layer
    return None


def _scope_score(
    rpath: str,
    current_norm: str,
    scope_files: set,
    current_layer: Optional[str],
    resolver,
) -> int:
    """Score a row's path by scope relevance; the lower score ranks first.

    Priority: same-file(0) > in-scope+same-dir(1) > in-scope(2) > same-dir(3)
              > same-layer(4) > different-layer/unknown(5)
    """
    current_dir = os.path.dirname(current_norm)
    in_scope = rpath in scope_files
    if rpath == current_norm:
        return 0
    if in_scope and os.path.dirname(rpath) == current_dir:
        return 1
    if in_scope:
        return 2
    if os.path.dirname(rpath) == current_dir:
        return 3
    # Layer-aware: same layer ranks higher than different layer
    if current_layer and resolver and hasattr(resolver, "_file_to_layer"):
        r_layer = resolver._file_to_layer.get(rpath)
        if r_layer == current_layer:
            return 4  # same layer, out of scope
        if r_layer is not None:
            return 5  # different layer
    return 5


def rank_by_scope(
    results: list,
    current_filepath: str,
    scope_files: set,
    resolver=None,
) -> list:
    """Rank symbol results by scope relevance + layer awareness.

    Priority: same-file(0) > in-scope+same-dir(1) > in-scope(2) > same-dir(3)
              > same-layer(4) > different-layer/unknown(5)
    """
    current_norm = os.path.normpath(os.path.abspath(current_filepath))
    current_layer = _current_layer(resolver, current_norm)

    def _score(r):
        return _scope_score(
            _row_path(r), current_norm, scope_files, current_layer, resolver
        )

    visible_layers = get_layer_scope(resolver, current_filepath)
    kept = _layer_partition(results, visible_layers, resolver, _row_path)
    return sorted(kept, key=_score)


def _layer_partition(
    results: list,
    visible_layers: Optional[Set[str]],
    resolver,
    path_of: Callable[[Any], str],
) -> list:
    """Return the rows the layer partition keeps, in their given order.

    Args:
        results: The rows to partition.
        visible_layers: ``get_layer_scope``'s layers; None keeps every row.
        resolver: The include resolver, read when *visible_layers* is set.
        path_of: A row's normalized absolute path.

    Returns:
        The layer-visible rows, or the cross-layer rows when none is visible.
    """
    # Layer-aware soft partition: prefer layer-visible results, fall back
    # to cross-layer only when no visible results exist.
    if visible_layers is None:
        return list(results)

    layer_visible = []
    layer_external = []
    for r in results:
        r_layer = resolver._file_to_layer.get(path_of(r))
        # Unmapped files (stdlib, etc.) and files in visible layers stay visible
        if r_layer is None or r_layer in visible_layers:
            layer_visible.append(r)
        else:
            layer_external.append(r)

    return layer_visible or layer_external


def _is_statement_row(r) -> bool:
    """Whether a row of either shape names a declaration made elsewhere.

    A row built by hand carries no keyword and reads as a declaration row.
    """
    symbol = getattr(r, "symbol", r)
    return getattr(symbol, "decl_keyword", None) in STATEMENT_KEYWORDS


def rank_label_rows(
    rows: list,
    current_filepath: str,
    scope_files: set,
    resolver=None,
    cursor: Optional[Tuple[str, int]] = None,
) -> list:
    """Order one label's rows so that the row an editor should show comes first.

    The rows keep ``rank_by_scope``'s layer partition (a cross-layer row stays
    only when no layer-visible row exists); what it keeps is ordered by:

    1. with *cursor*, a declaration row of the cursor's file whose range starts
       on the cursor's line;
    2. a declaration row before a statement row (``STATEMENT_KEYWORDS``);
    3. ``rank_by_scope``'s score: same file, in-scope same folder, in-scope,
       same folder, same layer, other;
    4. the file path, then the start line.

    Args:
        rows: The rows of one label, ``IvySymbol`` or ``SymbolLocation``.
        current_filepath: The file the request comes from.
        scope_files: The files in the requesting file's scope.
        resolver: The include resolver, for the layer rungs; None reads none.
        cursor: The cursor's file and 0-based line, or None.

    Returns:
        The rows the layer partition keeps, best first.
    """
    return label_row_ranker(current_filepath, scope_files, resolver)(rows, cursor)


def label_row_ranker(
    current_filepath: str,
    scope_files: set,
    resolver=None,
) -> Callable[..., list]:
    """Return ``rank_label_rows`` for one request, to call once per label.

    The returned ``rank(rows, cursor=None)`` orders rows as ``rank_label_rows``
    does with these arguments. It normalizes and scores each file path once
    across all its calls: a completion request ranks every label in scope, and
    their rows come from the same scope files.

    Args:
        current_filepath: The file the request comes from.
        scope_files: The files in the requesting file's scope.
        resolver: The include resolver, for the layer rungs; None reads none.

    Returns:
        A function taking one label's rows and an optional cursor (file,
        0-based line), returning the rows the layer partition keeps, best first.
    """
    current_norm = os.path.normpath(os.path.abspath(current_filepath))
    current_layer = _current_layer(resolver, current_norm)
    visible_layers = get_layer_scope(resolver, current_filepath)
    places: Dict[str, Tuple[str, int]] = {}

    def _place(r) -> Tuple[str, int]:
        """Return a row's normalized path and scope score, each computed once."""
        raw = _row_raw_path(r)
        place = places.get(raw)
        if place is None:
            rpath = os.path.normpath(os.path.abspath(raw))
            score = _scope_score(
                rpath, current_norm, scope_files, current_layer, resolver
            )
            place = places[raw] = (rpath, score)
        return place

    def _path(r) -> str:
        return _place(r)[0]

    def rank(rows: list, cursor: Optional[Tuple[str, int]] = None) -> list:
        cursor_norm: Optional[str] = None
        cursor_line: Optional[int] = None
        if cursor is not None:
            cursor_norm = os.path.normpath(os.path.abspath(cursor[0]))
            cursor_line = cursor[1]

        def _key(r):
            rpath, score = _place(r)
            statement = _is_statement_row(r)
            on_cursor_line = (
                cursor_norm is not None
                and not statement
                and rpath == cursor_norm
                and r.range[0] == cursor_line
            )
            return (
                not on_cursor_line,
                statement,
                score,
                rpath,
                r.range[0],
            )

        kept = _layer_partition(rows, visible_layers, resolver, _path)
        return sorted(kept, key=_key)

    return rank
