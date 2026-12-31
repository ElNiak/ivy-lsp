"""Graph visualization handlers (dependency graph, state machine, layered overview)."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

from ivy_lsp.core.analysis.requirement_graph import EdgeType
from ivy_lsp.core.protocols import IvyServerProtocol
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils import response_cap
from ivy_lsp.lsp.visualization import (
    _filter_by_protocol,
    _filter_by_scope,
    _get_requirement_graph,
    _resolve_scope,
)

logger = get_logger(__name__)

# Without a numeric maxItems, edges and transitions are cut here to prevent an
# O(n^2) blowup in large models, and every node is kept. Over MAX_RESPONSE_BYTES
# the graph backstop returns a smaller ranked view instead: it can cut nodes
# (60 Q12) and can hold more pairs than this cap (75 R3). Layers have no
# default cap: a numeric maxItems > 0 cuts them, and over MAX_RESPONSE_BYTES
# cap_response cuts them and writes total_layers.
_DEFAULT_PAIR_LIST_CAP = 500

# What a view with no requirement graph advises. The first call that needs the graph
# requests its build, so no other call has to come before the repeated one.
_NOT_READY_HINT = (
    "The requirement graph is not ready. Repeating the same call is enough: it "
    "shows the view once the graph is built."
)


# ---------------------------------------------------------------------------
# The ranked view (engine-landing 60 Q1/Q4-Q8/Q12, as 75 R2/R3/D2-D5 read it)
#
# Nodes are ordered by degree in the full pair list, then id, then type, and
# the zero-degree nodes follow by type, then id. Pairs are ordered by their
# endpoints' ranks. The view at N keeps the first N nodes and the pairs among
# them, capped at N, so no returned pair names a node that was cut.
# ---------------------------------------------------------------------------


class _Pair(NamedTuple):
    """One edge or transition, with the tail of its sort key.

    ``tail`` breaks ties after the endpoints' ranks (75 D3). It may hold values,
    such as a transition's action id, that ``payload`` never returns.
    """

    source: str
    target: str
    tail: Tuple[str, ...]
    payload: Dict[str, Any]


def _parse_max_items(params: dict) -> Optional[int]:
    """Read ``maxItems`` as an integer.

    Args:
        params: The request params; ``maxItems`` is read from here.

    Returns:
        The integer (a numeric string such as ``"1"`` included), or ``None``
        when ``maxItems`` is absent or not a number: the LSP default path.
    """
    try:
        return int(params["maxItems"])
    except (KeyError, TypeError, ValueError):
        return None


def _pair_degrees(pairs: List[_Pair]) -> Dict[str, int]:
    """Count the pairs touching each node id (60 Q5).

    In and out both count, and a self-loop counts once.

    Args:
        pairs: The full, pre-cap pair list.

    Returns:
        Node id -> degree. An id no pair touches is absent.
    """
    degree: Dict[str, int] = defaultdict(int)
    for pair in pairs:
        degree[pair.source] += 1
        if pair.target != pair.source:
            degree[pair.target] += 1
    return degree


def _rank_nodes(
    nodes: List[Dict[str, Any]], degree_of: Callable[[Dict[str, Any]], int]
) -> List[Dict[str, Any]]:
    """Order nodes for the ranked view (60 Q5/Q6, 75 D2/D4).

    Nodes with a degree come first, by (-degree, id, type). The zero-degree
    nodes follow, by (type, id).

    Args:
        nodes: Every node, in any order.
        degree_of: A node's degree.

    Returns:
        The nodes in ranked order.
    """
    connected = [node for node in nodes if degree_of(node) > 0]
    isolated = [node for node in nodes if degree_of(node) <= 0]
    connected.sort(key=lambda node: (-degree_of(node), node["id"], node["type"]))
    isolated.sort(key=lambda node: (node["type"], node["id"]))
    return connected + isolated


def _order_pairs(pairs: List[_Pair], ranked_nodes: List[Dict[str, Any]]) -> List[_Pair]:
    """Order pairs by (source rank, target rank, tail) (60 Q5, 75 D3).

    A node id's rank is its first position in *ranked_nodes*. A pair naming an
    id that is no node sorts after every pair whose endpoints both are, by its
    ids.

    Args:
        pairs: The full pair list, in any order.
        ranked_nodes: Every node, in ranked order.

    Returns:
        The pairs in order.
    """
    rank: Dict[str, int] = {}
    for position, node in enumerate(ranked_nodes):
        rank.setdefault(node["id"], position)
    unranked = len(ranked_nodes)

    def key(pair: _Pair) -> tuple:
        source = rank.get(pair.source, unranked)
        target = rank.get(pair.target, unranked)
        dangling = source == unranked or target == unranked
        return (dangling, source, target, pair.tail, pair.source, pair.target)

    return sorted(pairs, key=key)


def _ranked_view(
    ranked_nodes: List[Dict[str, Any]], ordered_pairs: List[_Pair], n: int
) -> Tuple[List[Dict[str, Any]], List[_Pair]]:
    """Return the view at *n* (60 Q1).

    Args:
        ranked_nodes: Every node, in ranked order.
        ordered_pairs: Every pair, in order.
        n: How many nodes to keep; the kept pairs are capped at it too.

    Returns:
        The first *n* nodes, and the pairs whose source and target ids are both
        kept, in order, capped at *n*.
    """
    kept_nodes = ranked_nodes[:n]
    kept_ids = {node["id"] for node in kept_nodes}
    kept_pairs = [
        pair
        for pair in ordered_pairs
        if pair.source in kept_ids and pair.target in kept_ids
    ]
    return kept_nodes, kept_pairs[:n]


def _graph_response(
    nodes: List[Dict[str, Any]],
    pairs: List[_Pair],
    pair_key: str,
    view: Tuple[List[Dict[str, Any]], List[_Pair]],
    scope_info: dict,
) -> Dict[str, Any]:
    """Assemble a graph handler's response from a view (60 Q7).

    Args:
        nodes: Every node (the full, pre-cap list).
        pairs: Every pair (the full, pre-cap list).
        pair_key: The pair list's key, ``"edges"`` or ``"transitions"``.
        view: The kept nodes and pairs.
        scope_info: The resolved scope, for ``scopeInfo``.

    Returns:
        The response. ``total_<list>`` is the full length of each list returned
        shorter, by a cap or by closure; ``truncated`` is whether any is.
    """
    kept_nodes, kept_pairs = view
    result = _response_skeleton(
        len(nodes), len(pairs), pair_key, len(kept_nodes), len(kept_pairs), scope_info
    )
    result["nodes"] = kept_nodes
    result[pair_key] = [pair.payload for pair in kept_pairs]
    return result


def _response_skeleton(
    total_nodes: int,
    total_pairs: int,
    pair_key: str,
    kept_nodes: int,
    kept_pairs: int,
    scope_info: dict,
) -> Dict[str, Any]:
    """Build a graph response with empty lists and its counters (60 Q7).

    :func:`_graph_response` fills the lists in; :func:`_view_sizes` measures
    the skeleton alone. Both share these counters, so the size model cannot
    drift from the response it measures.

    Args:
        total_nodes: The full node count.
        total_pairs: The full pair count.
        pair_key: The pair list's key, ``"edges"`` or ``"transitions"``.
        kept_nodes: How many nodes the view keeps.
        kept_pairs: How many pairs the view keeps.
        scope_info: The resolved scope, for ``scopeInfo``.

    Returns:
        The response with ``nodes`` and the pair list empty. ``total_<list>``
        is written for each list the view keeps shorter; ``truncated`` is
        whether any is.
    """
    result: Dict[str, Any] = {
        "nodes": [],
        pair_key: [],
        "truncated": False,
        "scopeInfo": {
            "testFile": scope_info.get("testFile"),
            "scoped": scope_info.get("scoped", False),
        },
    }
    for key, full, kept in (
        ("nodes", total_nodes, kept_nodes),
        (pair_key, total_pairs, kept_pairs),
    ):
        if kept < full:
            result[f"total_{key}"] = full
            result["truncated"] = True
    return result


def _fits_response_limit(response: dict) -> bool:
    """Return whether *response* serializes within ``MAX_RESPONSE_BYTES``.

    The limit is read through the module at call time (75 D5), so one constant
    governs this backstop and :func:`~ivy_lsp.infra.utils.response_cap.cap_response`.

    Args:
        response: A handler's response.

    Returns:
        True when ``json.dumps(response)`` is within the limit.
    """
    return len(json.dumps(response)) <= response_cap.MAX_RESPONSE_BYTES


class _ActivePairs:
    """A Fenwick tree over pair positions: how many pairs are active, and their size.

    The view at N keeps the first N pairs, in order, whose endpoints both rank
    below N. As N falls, pairs leave that set anywhere in the order. The tree
    answers "the size of the first k active pairs" in O(log P), so a descent
    over N never rescans the pair list, however dense it is.
    """

    def __init__(self, sizes: List[int], active: List[bool]) -> None:
        """Build the tree in O(P).

        Args:
            sizes: Each pair's serialized length, in pair order.
            active: Whether each pair starts active.
        """
        self._sizes = sizes
        self._count = [0] * (len(sizes) + 1)
        self._bytes = [0] * (len(sizes) + 1)
        self.active = 0
        for position, (size, is_active) in enumerate(zip(sizes, active), start=1):
            if is_active:
                self._count[position] += 1
                self._bytes[position] += size
                self.active += 1
            parent = position + (position & -position)
            if parent <= len(sizes):
                self._count[parent] += self._count[position]
                self._bytes[parent] += self._bytes[position]

    def deactivate(self, index: int) -> None:
        """Remove an active pair.

        Args:
            index: The pair's position in pair order.
        """
        self.active -= 1
        position = index + 1
        while position < len(self._count):
            self._count[position] -= 1
            self._bytes[position] -= self._sizes[index]
            position += position & -position

    def first_bytes(self, k: int) -> int:
        """Return the total size of the first *k* active pairs.

        Args:
            k: How many active pairs, at most ``self.active``.

        Returns:
            Their summed serialized lengths; 0 when *k* is 0.
        """
        if k <= 0:
            return 0
        position = total = 0
        step = 1 << (len(self._sizes).bit_length() - 1)
        while step:
            candidate = position + step
            if candidate < len(self._count) and self._count[candidate] < k:
                position = candidate
                k -= self._count[candidate]
                total += self._bytes[candidate]
            step >>= 1
        # The k-th active pair sits right after *position* (1-based).
        return total + self._sizes[position]


def _list_items_bytes(items_bytes: int, count: int) -> int:
    """Return what *count* items add to an empty ``[]`` in ``json.dumps``.

    Args:
        items_bytes: The items' summed serialized lengths.
        count: How many items.

    Returns:
        The items plus a ``", "`` between each two; 0 for no items.
    """
    return items_bytes + 2 * (count - 1) if count else 0


def _view_sizes(
    nodes: List[Dict[str, Any]],
    pairs: List[Dict[str, Any]],
    pair_key: str,
    scope_info: dict,
    start: int,
) -> Iterator[Tuple[int, int]]:
    """Yield the exact ``json.dumps`` length of the view at each N, *start* down to 0.

    Each node and pair is serialized once. A view's size is its skeleton
    (``scopeInfo`` and the counters, with empty lists) plus each list's items
    and separators, so no N re-serializes the response.

    Args:
        nodes: Every node, in ranked order.
        pairs: Every pair's returned dict, in order.
        pair_key: The pair list's key, ``"edges"`` or ``"transitions"``.
        scope_info: The resolved scope, for ``scopeInfo``.
        start: The largest N to size.

    Yields:
        ``(n, size)`` for n = *start*, *start* - 1, ..., 0.
    """
    nodes_bytes = [0]
    for node in nodes:
        nodes_bytes.append(nodes_bytes[-1] + len(json.dumps(node)))
    first_position: Dict[str, int] = {}
    for position, node in enumerate(nodes):
        first_position.setdefault(node["id"], position)

    # A pair is in the view at N once N passes both endpoints' first
    # positions; a pair naming no node never is.
    leaves_below: Dict[int, List[int]] = defaultdict(list)
    active: List[bool] = []
    for index, pair in enumerate(pairs):
        source = first_position.get(pair["source"])
        target = first_position.get(pair["target"])
        joins_at = None if source is None or target is None else max(source, target)
        active.append(joins_at is not None and joins_at < start)
        if joins_at is not None:
            leaves_below[joins_at + 1].append(index)
    tree = _ActivePairs([len(json.dumps(pair)) for pair in pairs], active)

    skeleton_bytes: Dict[Tuple[bool, bool], int] = {}
    for n in range(start, -1, -1):
        kept_nodes = min(n, len(nodes))
        kept_pairs = min(n, tree.active)
        shape = (kept_nodes < len(nodes), kept_pairs < len(pairs))
        if shape not in skeleton_bytes:
            skeleton = _response_skeleton(
                len(nodes), len(pairs), pair_key, kept_nodes, kept_pairs, scope_info
            )
            skeleton_bytes[shape] = len(json.dumps(skeleton))
        yield n, (
            skeleton_bytes[shape]
            + _list_items_bytes(nodes_bytes[kept_nodes], kept_nodes)
            + _list_items_bytes(tree.first_bytes(kept_pairs), kept_pairs)
        )
        for index in leaves_below.get(n, ()):
            tree.deactivate(index)


def _largest_fitting_response(
    ranked_nodes: List[Dict[str, Any]],
    ordered_pairs: List[_Pair],
    pair_key: str,
    scope_info: dict,
    start: int,
) -> Dict[str, Any]:
    """Return the view at the largest N <= *start* that fits ``MAX_RESPONSE_BYTES``.

    A view's size is not monotone in N, so 75 F3 does not hold (engine-landing
    65): at N + 1 a pair to the new node can push a heavier pair out of the
    cap, or the new node can let one in. So the search descends from *start*
    (60 Q8: lower N until the view fits) on the exact sizes from
    :func:`_view_sizes`, then confirms its pick with one ``json.dumps``. If the
    two ever disagree, it keeps descending from there on real serialization
    alone. When no N fits, it returns the view at 0.

    Args:
        ranked_nodes: Every node, in ranked order.
        ordered_pairs: Every pair, in order.
        pair_key: The pair list's key, ``"edges"`` or ``"transitions"``.
        scope_info: The resolved scope, for ``scopeInfo``.
        start: The N the search starts from.

    Returns:
        The response for the first fitting view, descending from *start*.
    """

    def respond_at(n: int) -> Dict[str, Any]:
        view = _ranked_view(ranked_nodes, ordered_pairs, n)
        return _graph_response(ranked_nodes, ordered_pairs, pair_key, view, scope_info)

    # Every view from max(nodes, pairs) up is the same full view.
    start = min(start, max(len(ranked_nodes), len(ordered_pairs)))
    limit = response_cap.MAX_RESPONSE_BYTES
    payloads = [pair.payload for pair in ordered_pairs]
    for n, size in _view_sizes(ranked_nodes, payloads, pair_key, scope_info, start):
        if size > limit:
            continue
        response = respond_at(n)
        actual = len(json.dumps(response))
        if actual == size:
            return response
        logger.warning(
            "ranked-view size model gave %d bytes at N=%d, json.dumps gave %d; "
            "descending by serialization",
            size,
            n,
            actual,
        )
        for m in range(n, -1, -1):
            response = respond_at(m)
            if _fits_response_limit(response):
                return response
        return response
    return respond_at(0)


def _ranked_graph_response(
    ranked_nodes: List[Dict[str, Any]],
    ordered_pairs: List[_Pair],
    pair_key: str,
    params: dict,
    scope_info: dict,
) -> Dict[str, Any]:
    """Return a graph handler's ranked view, within the response limit.

    The view (60 F1/Q1, 75 R2): a numeric ``maxItems`` > 0 gives the view at
    that N; ``maxItems`` <= 0 gives every node and every pair; no numeric
    ``maxItems`` gives every node, with the pairs cut at
    ``_DEFAULT_PAIR_LIST_CAP``.

    Over ``MAX_RESPONSE_BYTES`` (60 Q8/Q12, 75 R2/R3) it returns the view at
    the largest N that fits instead, descending from ``maxItems``, from the
    node count without a numeric ``maxItems``, or from the longer list's length
    when unlimited (:func:`_largest_fitting_response`). It descends rather than
    bisects because a view's size is not monotone in N (engine-landing 65). On
    the no-``maxItems`` path that view is exactly the ``maxItems=N`` view, so
    it can hold more pairs than the default cut.

    A caller that sets ``keepWhole`` (the MCP tool, never the editor) gets
    every node and every pair too, under ``_uncut``, when the view it returns
    is cut and the whole fits the response limit: the MCP reply keeps them as
    its whole result. The nodes there are copies, so a
    caller rewriting the view's nodes in place leaves them as they are.

    Args:
        ranked_nodes: Every node, in ranked order.
        ordered_pairs: Every pair, in order.
        pair_key: The pair list's key, ``"edges"`` or ``"transitions"``.
        params: The request params; ``maxItems`` and ``keepWhole`` are read
            from here.
        scope_info: The resolved scope, for ``scopeInfo``.

    Returns:
        The response, with its counters.
    """
    result = _ranked_view_response(
        ranked_nodes, ordered_pairs, pair_key, params, scope_info
    )
    if params.get("keepWhole") and result.get("truncated"):
        whole = _graph_response(
            ranked_nodes,
            ordered_pairs,
            pair_key,
            (ranked_nodes, ordered_pairs),
            scope_info,
        )
        if _fits_response_limit(whole):
            # The key is the MCP tools' whole_result.UNCUT_KEY.
            result["_uncut"] = {
                "nodes": [dict(node) for node in whole["nodes"]],
                pair_key: whole[pair_key],
            }
    return result


def _ranked_view_response(
    ranked_nodes: List[Dict[str, Any]],
    ordered_pairs: List[_Pair],
    pair_key: str,
    params: dict,
    scope_info: dict,
) -> Dict[str, Any]:
    """:func:`_ranked_graph_response`'s view, without the uncut lists."""
    max_items = _parse_max_items(params)
    if max_items is None:
        view = (ranked_nodes, ordered_pairs[:_DEFAULT_PAIR_LIST_CAP])
        start = len(ranked_nodes)
    elif max_items <= 0:
        view = (ranked_nodes, ordered_pairs)
        start = max(len(ranked_nodes), len(ordered_pairs))
    else:
        view = _ranked_view(ranked_nodes, ordered_pairs, max_items)
        start = max_items

    def respond(kept: Tuple[List[Dict[str, Any]], List[_Pair]]) -> Dict[str, Any]:
        return _graph_response(ranked_nodes, ordered_pairs, pair_key, kept, scope_info)

    result = respond(view)
    if _fits_response_limit(result):
        return result
    return _largest_fitting_response(
        ranked_nodes, ordered_pairs, pair_key, scope_info, start
    )


def _source_position(req: Any) -> Tuple[str, int, int, str]:
    """Return a requirement's sort key for ``guards`` (75 R1).

    Args:
        req: A ``RequirementNode``.

    Returns:
        ``(file, line, start_col, formula_text)``.
    """
    return (req.file, req.line, req.start_col, req.formula_text)


def handle_action_dependency_graph(server: IvyServerProtocol, params: dict) -> dict:
    """Handle ivy/actionDependencyGraph request.

    Builds a graph where actions are nodes and edges represent shared
    state variables (action A's bodies write a var that a requirement on
    action B reads).
    """
    graph = _get_requirement_graph(server)
    if graph is None:
        return {
            "nodes": [],
            "edges": [],
            "scopeInfo": {"testFile": None, "scoped": False},
            "reason": "requirement_graph_not_available",
            "hint": _NOT_READY_HINT,
        }

    try:
        t0 = time.monotonic()
        snap = graph.snapshot()
        t_snap = time.monotonic()
        scope_info = _resolve_scope(graph, params)
        include_state_vars = params.get("includeStateVars", False)

        # C2/H1: Apply scope and protocol filtering
        actions_filtered = dict(snap.actions)
        actions_filtered = _filter_by_scope(actions_filtered, scope_info)
        actions_filtered = _filter_by_protocol(
            actions_filtered, params.get("protocolFilter")
        )

        nodes: List[Dict[str, Any]] = []
        pairs: List[_Pair] = []

        for action_id, action_node in actions_filtered.items():
            reqs = snap.get_requirements_for_action(action_id)
            nodes.append(
                {
                    "id": action_id,
                    "label": action_node.name,
                    "type": "action",
                    "protocol": action_node.protocol,
                    "file": action_node.file,
                    "line": action_node.line,
                    "requirementCount": len(reqs),
                }
            )

        writers: Dict[str, Set[str]] = defaultdict(set)
        readers: Dict[str, Set[str]] = defaultdict(set)

        for action_id in actions_filtered:
            for var_node in snap.get_state_vars_written_by_action(action_id):
                writers[var_node.id].add(action_id)
            reqs = snap.get_requirements_for_action(action_id)
            for req in reqs:
                for etype, target_id in snap.outgoing.get(req.id, []):
                    if etype == EdgeType.READS:
                        readers[target_id].add(action_id)

        # 75 D1: collect every variable a (writer, reader) pair shares; the
        # edge's label names the lowest id among them.
        shared_vars: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        for var_id, writer_actions in writers.items():
            for w in writer_actions:
                for r in readers.get(var_id, set()):
                    if w != r:
                        shared_vars[(w, r)].add(var_id)
        for (w, r), var_ids in shared_vars.items():
            var_id = min(var_ids)
            var_node = snap.state_vars.get(var_id)
            label = var_node.name if var_node else var_id
            pairs.append(
                _Pair(
                    w,
                    r,
                    (label, "shared_state"),
                    {"source": w, "target": r, "label": label, "type": "shared_state"},
                )
            )

        if include_state_vars:
            for var_id, var_node in snap.state_vars.items():
                if var_id in writers or var_id in readers:
                    nodes.append(
                        {
                            "id": var_id,
                            "label": var_node.name,
                            "type": "stateVar",
                            "protocol": var_node.protocol,
                            "file": var_node.file,
                            "line": var_node.line,
                        }
                    )
                    for w in writers.get(var_id, set()):
                        pairs.append(
                            _Pair(
                                w,
                                var_id,
                                ("", "writes"),
                                {"source": w, "target": var_id, "type": "writes"},
                            )
                        )
                    for r in readers.get(var_id, set()):
                        pairs.append(
                            _Pair(
                                var_id,
                                r,
                                ("", "reads"),
                                {"source": var_id, "target": r, "type": "reads"},
                            )
                        )

        degree = _pair_degrees(pairs)
        ranked_nodes = _rank_nodes(nodes, lambda node: degree.get(node["id"], 0))
        result = _ranked_graph_response(
            ranked_nodes,
            _order_pairs(pairs, ranked_nodes),
            "edges",
            params,
            scope_info,
        )
        logger.info(
            "handle_action_dependency_graph: total %.1fms (snapshot %.1fms)",
            (time.monotonic() - t0) * 1000,
            (t_snap - t0) * 1000,
        )
        return result
    except Exception as exc:
        logger.exception("handle_action_dependency_graph failed")
        return {
            "nodes": [],
            "edges": [],
            "scopeInfo": {"testFile": None, "scoped": False},
            "error": f"{type(exc).__name__}: {exc}",
        }


def handle_state_machine_view(server: IvyServerProtocol, params: dict) -> dict:
    """Handle ivy/stateMachineView request.

    Models the Ivy specification as a state machine where:
    - State variables are state nodes
    - Actions are transitions between state nodes, from what their requirements
      read to what their bodies write
    - Guards are require/assume clauses on the action's monitors
    - Invariants are properties that constrain active state variables
    """
    graph = _get_requirement_graph(server)
    if graph is None:
        return {
            "nodes": [],
            "transitions": [],
            "scopeInfo": {"testFile": None, "scoped": False},
            "reason": "requirement_graph_not_available",
            "hint": _NOT_READY_HINT,
        }

    try:
        t0 = time.monotonic()
        snap = graph.snapshot()
        t_snap = time.monotonic()
        scope_info = _resolve_scope(graph, params)
        state_var_filter = params.get("stateVarFilter")

        # C2/H1: Apply scope and protocol filtering
        actions_filtered = dict(snap.actions)
        actions_filtered = _filter_by_scope(actions_filtered, scope_info)
        actions_filtered = _filter_by_protocol(
            actions_filtered, params.get("protocolFilter")
        )

        nodes: List[Dict[str, Any]] = []
        pairs: List[_Pair] = []

        active_vars: Set[str] = set()
        for action_id in actions_filtered:
            active_vars.update(
                var_node.id
                for var_node in snap.get_state_vars_written_by_action(action_id)
            )
            reqs = snap.get_requirements_for_action(action_id)
            for req in reqs:
                for etype, target_id in snap.outgoing.get(req.id, []):
                    if etype == EdgeType.READS:
                        active_vars.add(target_id)

        for var_id, var_node in snap.state_vars.items():
            if var_id not in active_vars:
                continue
            if state_var_filter and var_node.name != state_var_filter:
                continue
            nodes.append(
                {
                    "id": var_id,
                    "label": var_node.name,
                    "type": "state",
                    "protocol": var_node.protocol,
                    "file": var_node.file,
                    "line": var_node.line,
                }
            )

        for prop_id, prop_node in snap.properties.items():
            prop_vars = {
                target
                for etype, target in snap.outgoing.get(prop_id, [])
                if etype == EdgeType.READS
            }
            if prop_vars & active_vars:
                nodes.append(
                    {
                        "id": prop_id,
                        "label": prop_node.name or prop_node.formula_text[:40],
                        "type": "invariant",
                        "file": prop_node.file,
                        "line": prop_node.line,
                    }
                )

        active_var_ids = {n["id"] for n in nodes if n["type"] == "state"}

        for action_id, action_node in actions_filtered.items():
            reqs = snap.get_requirements_for_action(action_id)

            read_vars: Set[str] = set()
            write_vars = {
                var_node.id
                for var_node in snap.get_state_vars_written_by_action(action_id)
                if var_node.id in active_var_ids
            }
            guard_reqs: List[Any] = []

            for req in reqs:
                for etype, target_id in snap.outgoing.get(req.id, []):
                    if etype == EdgeType.READS and target_id in active_var_ids:
                        read_vars.add(target_id)
                if req.kind in ("require", "assume"):
                    guard_reqs.append(req)

            # 75 R1: guards in source order, independent of build order.
            guards = [
                req.formula_text for req in sorted(guard_reqs, key=_source_position)
            ]

            sources = read_vars if read_vars else write_vars
            targets = write_vars if write_vars else read_vars

            for src in sources:
                for tgt in targets:
                    pairs.append(
                        _Pair(
                            src,
                            tgt,
                            # 75 D3: the action id breaks ties; it is never returned.
                            (action_node.name, action_id),
                            {
                                "source": src,
                                "target": tgt,
                                "action": action_node.name,
                                "guards": guards,
                            },
                        )
                    )

        degree = _pair_degrees(pairs)
        # 60 Q6: an invariant is never a transition's endpoint; it ranks as
        # degree 0 and fills after every connected state.
        ranked_nodes = _rank_nodes(
            nodes,
            lambda node: (
                0 if node["type"] == "invariant" else degree.get(node["id"], 0)
            ),
        )
        result = _ranked_graph_response(
            ranked_nodes,
            _order_pairs(pairs, ranked_nodes),
            "transitions",
            params,
            scope_info,
        )
        logger.info(
            "handle_state_machine_view: total %.1fms (snapshot %.1fms)",
            (time.monotonic() - t0) * 1000,
            (t_snap - t0) * 1000,
        )
        return result
    except Exception as exc:
        logger.exception("handle_state_machine_view failed")
        return {
            "nodes": [],
            "transitions": [],
            "scopeInfo": {"testFile": None, "scoped": False},
            "error": f"{type(exc).__name__}: {exc}",
        }


def _extract_module(qualified_name: str) -> str:
    """Extract module prefix from a qualified name like 'quic.send_pkt' -> 'quic'."""
    parts = qualified_name.rsplit(".", 1)
    return parts[0] if len(parts) > 1 else qualified_name


def handle_layered_overview(server: IvyServerProtocol, params: dict) -> dict:
    """Handle ivy/layeredOverview request.

    Groups symbols, actions, state vars, and requirements by file or module. A
    test's scope and a protocol keep the actions and the state variables declared in
    their files.
    """
    graph = _get_requirement_graph(server)
    if graph is None:
        return {
            "layers": [],
            "scopeInfo": {"testFile": None, "scoped": False},
            "reason": "requirement_graph_not_available",
            "hint": _NOT_READY_HINT,
        }

    try:
        snap = graph.snapshot()
        scope_info = _resolve_scope(graph, params)
        group_by = params.get("groupBy", "file")

        # C2/H1: Apply scope and protocol filtering
        actions_filtered = dict(snap.actions)
        actions_filtered = _filter_by_scope(actions_filtered, scope_info)
        actions_filtered = _filter_by_protocol(
            actions_filtered, params.get("protocolFilter")
        )
        state_vars_filtered = _filter_by_protocol(
            _filter_by_scope(dict(snap.state_vars), scope_info),
            params.get("protocolFilter"),
        )

        by_group: Dict[str, Dict[str, Any]] = {}

        for action_id, action_node in actions_filtered.items():
            key = (
                action_node.file
                if group_by == "file"
                else _extract_module(action_node.qualified_name)
            )
            if key not in by_group:
                by_group[key] = {
                    "file": action_node.file if group_by == "file" else None,
                    "module": key if group_by == "module" else None,
                    "actions": [],
                    "stateVars": [],
                    "requirements": 0,
                }
            reqs = snap.get_requirements_for_action(action_id)
            by_group[key]["actions"].append(action_node.name)
            by_group[key]["requirements"] += len(reqs)

        for var_node in state_vars_filtered.values():
            key = (
                var_node.file
                if group_by == "file"
                else _extract_module(var_node.qualified_name)
            )
            if key not in by_group:
                by_group[key] = {
                    "file": var_node.file if group_by == "file" else None,
                    "module": key if group_by == "module" else None,
                    "actions": [],
                    "stateVars": [],
                    "requirements": 0,
                }
            by_group[key]["stateVars"].append(var_node.name)

        # 60 Q11: layers by their group key, each layer's names sorted.
        layers = [by_group[key] for key in sorted(by_group)]
        for layer in layers:
            layer["actions"].sort()
            layer["stateVars"].sort()

        result: Dict[str, Any] = {
            "layers": layers,
            "scopeInfo": {
                "testFile": scope_info.get("testFile"),
                "scoped": scope_info.get("scoped", False),
            },
        }
        max_items = _parse_max_items(params)
        if max_items is not None and 0 < max_items < len(layers):
            result["total_layers"] = len(layers)
            result["layers"] = layers[:max_items]
            result["truncated"] = True
        return response_cap.cap_response(result, "layers", total_key="total_layers")
    except Exception as exc:
        logger.exception("handle_layered_overview failed")
        return {
            "layers": [],
            "scopeInfo": {"testFile": None, "scoped": False},
            "error": f"{type(exc).__name__}: {exc}",
        }
