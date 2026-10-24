"""Typed requirement graph with nodes, edges, and query methods.

The graph is built eagerly during workspace indexing and supports
queries for cross-file requirement propagation, state-variable impact
analysis, and orphan detection.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
)

from ivy_lsp.infra.utils.name_utils import get_last_component

if TYPE_CHECKING:
    from ivy_lsp.core.semantic.nodes import RfcRequirement

logger = logging.getLogger(__name__)


def _covered_exact_ids(requirements: Any, rfc_keys: Set[str]) -> Set[str]:
    """Manifest ids exactly tagged by at least one non-vacuous requirement.

    The graph pipeline's adapter over ``credit_exact_ids``. Its one job is to
    say how *this* pipeline decides a witness is trivial: it holds a parsed
    predicate, so it asks ``is_trivial_formula(kind, formula_text)``
    structurally, where the annotation pipelines have only source text and must
    ask lexically. Both answers are a bool by the time the kernel sees them.

    Args:
        requirements: ``RequirementNode`` values to scan.
        rfc_keys: Manifest requirement ids, for exact tag resolution.

    Returns:
        The subset of *rfc_keys* holding at least one real witness. The
        kernel's vacuous set is dropped here because this caller has no
        witness report to attach it to -- ``ivy_coverage`` is the surface that
        surfaces demoted ids to a reader.
    """
    from ivy_lsp.core.semantic.rfc_annotations import (
        credit_exact_ids,
        is_trivial_formula,
    )

    covered, _vacuous = credit_exact_ids(
        (
            (req.bracket_tags, is_trivial_formula(req.kind, req.formula_text))
            for req in requirements
        ),
        rfc_keys,
        surface="coverage",
    )
    return covered


# ---------------------------------------------------------------------------
# Snapshot (thread-safe frozen copy for read-only use)
# ---------------------------------------------------------------------------


def write_site_file(source_id: str) -> Optional[str]:
    """Read the file out of a WRITES edge's source id.

    The id is ``"<file>:<line>:write:<var>"``, as
    ``RequirementGraph.add_file_requirements`` builds it.

    Args:
        source_id: A WRITES edge's source id.

    Returns:
        The file part of the id, or None for an id with no ``:write:`` marker.
    """
    # Source format: "filepath:line:write:var_name"
    write_marker = ":write:"
    marker_idx = source_id.find(write_marker)
    if marker_idx < 0:
        return None
    # Everything before ":line:write:" is the filepath
    prefix = source_id[:marker_idx]
    # Remove the trailing ":line" to get the filepath
    last_colon = prefix.rfind(":")
    if last_colon > 0:
        return prefix[:last_colon]
    return prefix


@dataclass
class GraphSnapshot:
    """Immutable snapshot of a RequirementGraph for thread-safe reads.

    Created via ``RequirementGraph.snapshot()`` under the graph lock.
    All query methods operate on the frozen data without needing locks.
    ``compile_found_ids`` names the actions in ``actions`` that only a
    compile found, which a reader answering for one file leaves out.
    """

    actions: Dict[str, "ActionNode"]
    requirements: Dict[str, "RequirementNode"]
    state_vars: Dict[str, "StateVarNode"]
    properties: Dict[str, "PropertyNode"]
    rfc_requirements: Dict[str, "RfcRequirement"]
    edges: List[Tuple[str, "EdgeType", str]]
    outgoing: Dict[str, List[Tuple["EdgeType", str]]]
    incoming: Dict[str, List[Tuple["EdgeType", str]]]
    compile_found_ids: FrozenSet[str] = frozenset()

    def _query_edges(
        self,
        node_id: str,
        direction: str,
        edge_type: "EdgeType",
        node_dict: dict,
    ) -> list:
        """Generic edge traversal returning nodes matching *edge_type*."""
        edges = (self.outgoing if direction == "outgoing" else self.incoming).get(
            node_id, []
        )
        return [
            node_dict[tid]
            for etype, tid in edges
            if etype == edge_type and tid in node_dict
        ]

    def get_requirements_for_action(self, action_name: str) -> List["RequirementNode"]:
        """Return requirements constraining the given action."""
        return self._query_edges(
            action_name, "incoming", EdgeType.CONSTRAINS, self.requirements
        )

    def get_state_vars_read_by(self, requirement_id: str) -> List["StateVarNode"]:
        """Return state variables read by a requirement."""
        return self._query_edges(
            requirement_id, "outgoing", EdgeType.READS, self.state_vars
        )

    def get_all_state_vars_written(self) -> List["StateVarNode"]:
        """Return all state variables with WRITES edges."""
        written: Set[str] = set()
        for _src, etype, dst in self.edges:
            if etype == EdgeType.WRITES:
                written.add(dst)
        return [self.state_vars[v] for v in written if v in self.state_vars]

    def get_uncovered_requirements(self) -> List["RfcRequirement"]:
        """Return RFC requirements not exactly identified by any bracket tag."""
        rfc_keys = set(self.rfc_requirements.keys())
        covered_ids = _covered_exact_ids(self.requirements.values(), rfc_keys)
        return [
            r for r_id, r in self.rfc_requirements.items() if r_id not in covered_ids
        ]

    def get_coverage_stats(self) -> Dict[str, int]:
        """Compute covered/uncovered/total RFC requirement counts.

        Counts exact tag matches only (see ``exact_manifest_id``) -- a tag
        that only resolves via prefix/section expansion (e.g. a bracket
        tag ``[rfc4271:6]`` matching every ``rfc4271:6.*`` entry) does not
        count as covering any of them, and a requirement whose every exact
        witness asserts nothing (``require true``) is demoted. This mirrors
        ``compute_coverage()`` in ``rfc_annotations.py`` so the two surfaces
        agree on numbers.
        """
        rfc_keys = set(self.rfc_requirements.keys())
        covered_ids = _covered_exact_ids(self.requirements.values(), rfc_keys)
        return {
            "total": len(self.rfc_requirements),
            "covered": len(covered_ids),
            "uncovered": len(self.rfc_requirements) - len(covered_ids),
        }

    def get_requirements_sharing_state_var(
        self, var_name: str
    ) -> List["RequirementNode"]:
        """Return requirements that read the given state variable."""
        return self._query_edges(
            var_name, "incoming", EdgeType.READS, self.requirements
        )

    def get_state_vars_written_by_action(self, action_id: str) -> List["StateVarNode"]:
        """Return state vars written within the same files as an action's monitors.

        Correlates WRITES edge source IDs (``filepath:line:write:var``) with
        the files containing requirements that CONSTRAIN this action.
        """
        # Collect files that have requirements for this action
        action_files: Set[str] = set()
        for etype, source_id in self.incoming.get(action_id, []):
            if etype == EdgeType.CONSTRAINS and source_id in self.requirements:
                action_files.add(self.requirements[source_id].file)

        if not action_files:
            return []

        # Find WRITES edges whose source ID starts with one of those files
        written_vars: Set[str] = set()
        for src, etype, dst in self.edges:
            if etype != EdgeType.WRITES:
                continue
            filepath = write_site_file(src)
            if filepath is None:
                continue
            if filepath in action_files:
                written_vars.add(dst)

        return [self.state_vars[v] for v in written_vars if v in self.state_vars]


# ---------------------------------------------------------------------------
# Node types
# ---------------------------------------------------------------------------


@dataclass
class RequirementNode:
    """A require/ensure/assume/assert statement extracted from a monitor body."""

    id: str  # "filepath:line" unique key
    kind: str  # "require" | "ensure" | "assume" | "assert"
    formula_text: str
    line: int  # 0-based
    col: int  # 0-based
    file: str  # absolute filepath
    monitor_action: str  # action being monitored (mixee)
    mixin_kind: str  # "before" | "after" | "around" | "implement" | "direct"
    bracket_tags: List[str] = field(
        default_factory=list
    )  # parsed from "# [4]" or "# [rfc9000:4.1, rfc9000:8.1]"
    # An "ast" node and a "lexer" node can describe the same file with
    # different fidelity, so a set of extraction_tier values is only
    # meaningful together with the tier that produced it. "" means
    # "unstamped" and must never be emitted by an extractor -- from_dict()
    # reads this key strictly (no default) so a pre-stamp artifact raises
    # instead of silently defaulting to "".
    extraction_tier: str = ""  # "ast" | "lexer" | "regex"
    end_col: int = 0  # 0-based; 0 falls through to _DEFAULT_END_COLUMN at to_lsp()

    def to_dict(self) -> dict:
        """Serialize to a plain dictionary for cross-process transfer."""
        return {
            "id": self.id,
            "kind": self.kind,
            "formula_text": self.formula_text,
            "line": self.line,
            "col": self.col,
            "file": self.file,
            "monitor_action": self.monitor_action,
            "mixin_kind": self.mixin_kind,
            "bracket_tags": list(self.bracket_tags),
            "extraction_tier": self.extraction_tier,
            "end_col": self.end_col,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RequirementNode":
        """Deserialize from a plain dictionary.

        Reads ``extraction_tier`` strictly (``d["extraction_tier"]``, no
        default) so a pre-stamp dict from a stale ``requirements.json``
        raises ``KeyError`` instead of silently defaulting to ``""`` --
        defaulting would fabricate provenance the extractor never recorded
        and defeat the point of the tier stamp. ``col``, ``bracket_tags``,
        and ``end_col`` fall back to their dataclass defaults since those
        were already optional/absent in the pre-Task-2 wire format.
        """
        return cls(
            id=d["id"],
            kind=d["kind"],
            formula_text=d["formula_text"],
            line=d["line"],
            col=d.get("col", 0),
            file=d["file"],
            monitor_action=d["monitor_action"],
            mixin_kind=d["mixin_kind"],
            bracket_tags=list(d.get("bracket_tags", [])),
            extraction_tier=d["extraction_tier"],
            end_col=d.get("end_col", 0),
        )


@dataclass
class StateVarNode:
    """A state variable (relation, function, individual) in the workspace."""

    id: str  # qualified name
    name: str  # e.g. "sent_pkt"
    qualified_name: str  # e.g. "frame.ack.sent_pkt"
    file: str
    line: int
    is_relation: bool = False  # True if relation (bool sort + args)
    params: Optional[str] = None  # e.g. "(C:cid, L:quic_packet_type)"
    start_col: int = 0  # 0-based; 0 falls through to line-start
    end_col: int = 0  # 0-based; 0 falls through to _DEFAULT_END_COLUMN at to_lsp()


@dataclass
class ActionNode:
    """An action declaration in the workspace."""

    id: str  # qualified name
    name: str
    qualified_name: str
    file: str
    line: int
    start_col: int = 0  # 0-based; 0 falls through to line-start
    end_col: int = 0  # 0-based; 0 falls through to _DEFAULT_END_COLUMN at to_lsp()


@dataclass
class PropertyNode:
    """An invariant, property, axiom, or conjecture declaration."""

    id: str  # "filepath:line"
    kind: str  # "invariant" | "property" | "axiom" | "conjecture"
    name: str
    formula_text: str
    file: str
    line: int
    start_col: int = 0  # 0-based; 0 falls through to line-start
    end_col: int = 0  # 0-based; 0 falls through to _DEFAULT_END_COLUMN at to_lsp()


# ---------------------------------------------------------------------------
# Edge types
# ---------------------------------------------------------------------------


class EdgeType(Enum):
    """Edge types in the requirement dependency graph."""

    READS = "reads"  # requirement/property -> state var
    WRITES = "writes"  # assignment in body -> state var
    CONSTRAINS = "constrains"  # requirement -> action (before/after)
    DEPENDS_ON = "depends_on"  # invariant -> axiom (shared state vars)
    PROPAGATED_FROM = "propagated_from"  # cross-file via include chain
    COVERS = "covers"  # requirement node -> RFC requirement (bracket tag match)


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

# Bumped whenever RequirementGraph's pickled shape changes incompatibly.
# __setstate__ rejects any pickle stamped with a different value instead of
# silently upgrading it -- a stale graph predates the extraction_tier stamp
# on RequirementNode and must be treated as a fresh index, not patched in.
REQUIREMENT_GRAPH_FORMAT = 2


class RequirementGraph:
    """Graph of requirements, state variables, actions, and properties.

    Edges are stored as ``(source_id, EdgeType, target_id)`` triples with
    adjacency indices for fast forward/backward traversal.

    All mutations and queries are guarded by an ``RLock`` for thread safety
    (background deep indexer writes while LSP handlers read concurrently).

    Compile-found actions, the actions only a compile of a test entry point
    finds, are kept in a set per test apart from the parsed actions, and
    ``actions`` is the union of both: a parsed action of the same id wins, and
    an id several tests' sets hold names the first of those tests by path. A
    test's set belongs to its latest compile, so rewriting or removing the
    test's own rows leaves it. The sets are never pickled.
    """

    def __init__(self) -> None:
        """Initialize empty graph with lock and adjacency indices."""
        self._lock = threading.RLock()
        self._format: int = REQUIREMENT_GRAPH_FORMAT

        self.requirements: Dict[str, RequirementNode] = {}
        self.state_vars: Dict[str, StateVarNode] = {}
        self.actions: Dict[str, ActionNode] = {}
        self.properties: Dict[str, PropertyNode] = {}
        self.rfc_requirements: Dict[str, RfcRequirement] = {}

        self.edges: List[Tuple[str, EdgeType, str]] = []
        self._edge_set: Set[Tuple[str, EdgeType, str]] = set()
        self._outgoing: Dict[str, List[Tuple[EdgeType, str]]] = defaultdict(list)
        self._incoming: Dict[str, List[Tuple[EdgeType, str]]] = defaultdict(list)

        # Version-stamped cache for get_active_requirements_for_file.
        # Keyed by (filepath, version); invalidated on any graph mutation.
        self._version: int = 0
        self._active_reqs_cache: Dict[Tuple[str, int], List[RequirementNode]] = {}

        # Versioned snapshot cache – avoids rebuilding identical snapshots
        # when no mutations have occurred between consecutive reads.
        self._cached_snapshot: Optional[GraphSnapshot] = None
        self._cached_snapshot_version: int = -1

        # Each test's compile-found actions: the compile manager's order of
        # the result that made the set (None when no manager delivered it),
        # and the set's nodes by id. The ids whose node in ``actions`` comes
        # from a set are in ``_compile_ids``.
        self._compile_found: Dict[str, Tuple[Optional[int], Dict[str, ActionNode]]] = {}
        self._compile_ids: Set[str] = set()
        # The graph that replaced this one: later set writes go there.
        self._successor: Optional[RequirementGraph] = None

    # -- Pickle support (shared cache) ------------------------------------

    def __getstate__(self) -> dict:
        """Strip the unpicklable RLock, and every compile-found action.

        Compile-found actions belong to the compile results of the server
        that holds the graph, so a stored graph holds the parsed actions only;
        the cached snapshot, which holds the union, is not stored either.
        """
        state = self.__dict__.copy()
        del state["_lock"]
        state["actions"] = {
            aid: node
            for aid, node in self.actions.items()
            if aid not in self._compile_ids
        }
        for name in ("_compile_found", "_compile_ids", "_successor"):
            state.pop(name, None)
        state["_cached_snapshot"] = None
        state["_cached_snapshot_version"] = -1
        return state

    def __setstate__(self, state: dict) -> None:
        """Rebuild the RLock after deserialization.

        Rejects a state stamped with a stale ``_format`` instead of
        silently accepting it: an old-format pickle predates the
        extraction_tier stamp on RequirementNode and must be treated as
        a fresh index, not upgraded in place (no backward-compat shim).
        The caller (``_load_pickle`` in ``workspace/context.py``) already
        catches broad ``Exception`` and returns ``None``, so raising here
        is sufficient to make a stale pickle behave like a missing one.
        """
        if state.get("_format") != REQUIREMENT_GRAPH_FORMAT:
            raise ValueError(
                "Stale RequirementGraph pickle format: expected "
                f"{REQUIREMENT_GRAPH_FORMAT!r}, got {state.get('_format')!r}"
            )
        self.__dict__.update(state)
        self._lock = threading.RLock()
        self._compile_found = {}
        self._compile_ids = set()
        self._successor = None

    # -- Mutation -----------------------------------------------------------

    def add_requirement(self, node: RequirementNode) -> None:
        """Add a requirement node to the graph."""
        with self._lock:
            self.requirements[node.id] = node
            self._version += 1

    def add_state_var(self, node: StateVarNode) -> None:
        """Add a state variable node to the graph."""
        with self._lock:
            self.state_vars[node.id] = node
            self._version += 1

    def add_action(self, node: ActionNode) -> None:
        """Add a parsed action node, replacing a compile-found one of its id."""
        with self._lock:
            self.actions[node.id] = node
            self._compile_ids.discard(node.id)
            self._version += 1

    def add_action_if_absent(self, node: ActionNode) -> None:
        """Add a parsed action unless a parsed action of its id is present.

        A compile-found action of that id gives way to it (atomic
        check-and-write).
        """
        with self._lock:
            if node.id not in self.actions or node.id in self._compile_ids:
                self.actions[node.id] = node
                self._compile_ids.discard(node.id)
                self._version += 1

    def add_property(self, node: PropertyNode) -> None:
        """Add a property node to the graph."""
        with self._lock:
            self.properties[node.id] = node
            self._version += 1

    def add_rfc_requirement(self, node: RfcRequirement) -> None:
        """Add an RFC requirement node to the graph."""
        with self._lock:
            self.rfc_requirements[node.id] = node
            self._version += 1

    def add_edge(self, source_id: str, edge_type: EdgeType, target_id: str) -> None:
        """Add a typed edge between two nodes (deduplicated)."""
        with self._lock:
            edge = (source_id, edge_type, target_id)
            if edge in self._edge_set:
                return
            self._edge_set.add(edge)
            self.edges.append(edge)
            self._outgoing[source_id].append((edge_type, target_id))
            self._incoming[target_id].append((edge_type, source_id))
            self._version += 1

    def merge_from(self, other: "RequirementGraph") -> None:
        """Merge all nodes and edges from *other* into this graph.

        Combines the per-protocol graphs held in offline indexes into one
        workspace-wide graph. Without it the offline route can only hand back
        a single protocol's graph, which silently hides every other
        protocol's requirements.

        Node ids are ``filepath:line`` and protocol directories do not
        overlap, so cross-protocol collisions are not expected; where one
        occurs the last merge wins, matching ``add_*`` replace semantics.
        Edges are deduplicated, so merging the same graph twice is safe.
        Only *other*'s parsed actions are merged: its compile-found actions
        belong to its own compile results.

        Args:
            other: Graph to merge in. Its lock is deliberately NOT acquired --
                the caller must ensure it is not being mutated concurrently,
                which holds for a deserialized offline graph.
        """
        with self._lock:
            self.requirements.update(other.requirements)
            self.state_vars.update(other.state_vars)
            for aid, node in other.actions.items():
                if aid not in other._compile_ids:
                    self.actions[aid] = node
                    self._compile_ids.discard(aid)
            self.properties.update(other.properties)
            self.rfc_requirements.update(other.rfc_requirements)
            for edge in other.edges:
                if edge in self._edge_set:
                    continue
                source_id, edge_type, target_id = edge
                self._edge_set.add(edge)
                self.edges.append(edge)
                self._outgoing[source_id].append((edge_type, target_id))
                self._incoming[target_id].append((edge_type, source_id))
            self._version += 1

    def remove_file(self, target_filepath: str) -> None:
        """Remove all nodes and edges originating from *target_filepath*.

        A compile-found action filed under the file stays: it belongs to the
        test's latest compile, not to its parse. A parsed action removed here
        that some test's compile also found is replaced by that compile's
        node.
        """
        with self._lock:
            removed_ids: Set[str] = set()
            removed_actions: Set[str] = set()
            for rid, r in list(self.requirements.items()):
                if r.file == target_filepath:
                    removed_ids.add(rid)
                    del self.requirements[rid]
            for pid, p in list(self.properties.items()):
                if p.file == target_filepath:
                    removed_ids.add(pid)
                    del self.properties[pid]
            for aid, a in list(self.actions.items()):
                if a.file == target_filepath and aid not in self._compile_ids:
                    removed_ids.add(aid)
                    removed_actions.add(aid)
                    del self.actions[aid]
            self._settle_compile_ids(removed_actions)
            for vid, v in list(self.state_vars.items()):
                if v.file == target_filepath:
                    removed_ids.add(vid)
                    del self.state_vars[vid]

            # Also collect synthetic write-edge source IDs for this file.
            # Write edges use IDs like "filepath:line:write:var" that aren't
            # stored as nodes, so they must be identified from the edge list.
            prefix = target_filepath + ":"
            for s, etype, _d in self.edges:
                if etype == EdgeType.WRITES and s.startswith(prefix):
                    removed_ids.add(s)

            if not removed_ids:
                return

            self.edges = [
                (s, t, d)
                for s, t, d in self.edges
                if s not in removed_ids and d not in removed_ids
            ]
            self._edge_set = set(self.edges)
            self._rebuild_adjacency()
            self._version += 1

    # -- Compile-found actions ----------------------------------------------

    def record_compile_found(
        self,
        test_file: str,
        order: Optional[int],
        actions: Mapping[str, ActionNode],
    ) -> bool:
        """Make *actions* the compile-found actions of *test_file*'s latest compile.

        The set replaces the test's earlier one unless that one came from a
        later compile: both results carry the compile manager's order, and
        the recorded order is greater. A result without an order compares
        with nothing, so it replaces. Once this graph has handed its sets
        over, the set is recorded on the graph that replaced it.

        Args:
            test_file: The test entry point the compile was for.
            order: The compile manager's order of the result's submission,
                or None when no manager delivered it.
            actions: The compile's actions by id, filed under the test at
                line 0.

        Returns:
            Whether the set was recorded.
        """
        with self._lock:
            if self._successor is not None:
                return self._successor.record_compile_found(test_file, order, actions)
            recorded = self._put_compile_set(test_file, order, dict(actions))
            if recorded:
                self._version += 1
            return recorded

    def drop_compile_found(self, test_file: Optional[str] = None) -> None:
        """Forget *test_file*'s compile-found actions, or every test's.

        Once this graph has handed its sets over, the graph that replaced it
        forgets them.

        Args:
            test_file: The test whose set goes; None forgets every set.
        """
        with self._lock:
            if self._successor is not None:
                self._successor.drop_compile_found(test_file)
                return
            if test_file is None:
                tests = list(self._compile_found)
            else:
                tests = [test_file] if test_file in self._compile_found else []
            ids: Set[str] = set()
            for test in tests:
                ids |= set(self._compile_found.pop(test)[1])
            if ids:
                self._settle_compile_ids(ids)
                self._version += 1

    def hand_over_compile_found(self, successor: "RequirementGraph") -> None:
        """Give *successor*, the graph that replaces this one, every test's set.

        Each set keeps its order, and a parsed action of *successor* still
        wins. From then on a set recorded or dropped on this graph is recorded
        or dropped on *successor*, so a compile that took this graph just
        before it was replaced still reaches the live one.

        Args:
            successor: The graph that replaces this one.
        """
        with self._lock:
            if successor is self:
                return
            if self._successor is not None:
                self._successor.hand_over_compile_found(successor)
                return
            with successor._lock:
                for test, (order, nodes) in self._compile_found.items():
                    successor._put_compile_set(test, order, dict(nodes))
                successor._version += 1
            self._successor = successor

    def compile_found_ids(self) -> FrozenSet[str]:
        """Return the ids in ``actions`` whose node only a compile found."""
        with self._lock:
            return frozenset(self._compile_ids)

    def _put_compile_set(
        self, test_file: str, order: Optional[int], nodes: Dict[str, ActionNode]
    ) -> bool:
        """Store one test's set unless the stored one is newer; caller holds the lock."""
        current = self._compile_found.get(test_file)
        if (
            current is not None
            and current[0] is not None
            and order is not None
            and current[0] > order
        ):
            return False
        earlier = set(current[1]) if current is not None else set()
        self._compile_found[test_file] = (order, nodes)
        self._settle_compile_ids(earlier | set(nodes))
        return True

    def _settle_compile_ids(self, ids: Iterable[str]) -> None:
        """Make ``actions`` hold the right node for each id; caller holds the lock.

        A parsed action of the id stays. Otherwise the id gets the node of
        the first test by path whose set holds it, or leaves ``actions`` when
        no set does.
        """
        for aid in ids:
            if aid in self.actions and aid not in self._compile_ids:
                continue
            holders = sorted(
                test
                for test, (_order, nodes) in self._compile_found.items()
                if aid in nodes
            )
            if holders:
                self.actions[aid] = self._compile_found[holders[0]][1][aid]
                self._compile_ids.add(aid)
            elif aid in self._compile_ids:
                del self.actions[aid]
                self._compile_ids.discard(aid)

    def add_file_requirements(
        self,
        filepath: str,
        reqs: List[RequirementNode],
        writes: Optional[List[Tuple[str, str, int]]] = None,
    ) -> None:
        """Bulk-add requirements from a single file and wire CONSTRAINS edges."""
        with self._lock:
            # Clear stale nodes/edges from previous index of this file.
            # remove_file() also acquires self._lock (RLock), safe re-entrantly.
            self.remove_file(filepath)

            for req in reqs:
                self.add_requirement(req)
                if req.monitor_action:
                    self.add_edge(req.id, EdgeType.CONSTRAINS, req.monitor_action)

            if writes:
                for var_name, filepath_w, line in writes:
                    write_id = f"{filepath_w}:{line}:write:{var_name}"
                    self.add_edge(write_id, EdgeType.WRITES, var_name)

    def wire_state_var_edges(self, known_vars: Set[str]) -> None:
        """Wire READS edges from requirements/properties to state vars.

        Clears existing wiring edges first to prevent duplicates on re-call.
        Call after all files are indexed so ``known_vars`` is complete.
        """
        with self._lock:
            self.clear_wiring_edges()

            from ivy_lsp.core.analysis.formula_analyzer import (
                extract_state_var_references_text,
            )

            for req in self.requirements.values():
                refs = extract_state_var_references_text(req.formula_text, known_vars)
                for var_name in refs:
                    self.add_edge(req.id, EdgeType.READS, var_name)

            for prop in self.properties.values():
                refs = extract_state_var_references_text(prop.formula_text, known_vars)
                for var_name in refs:
                    self.add_edge(prop.id, EdgeType.READS, var_name)

    def wire_dependency_edges(self) -> None:
        """Wire DEPENDS_ON edges between properties sharing state variables."""
        with self._lock:
            prop_to_vars: Dict[str, Set[str]] = {}
            for prop_id in self.properties:
                var_ids = {
                    target
                    for etype, target in self._outgoing.get(prop_id, [])
                    if etype == EdgeType.READS
                }
                prop_to_vars[prop_id] = var_ids

            prop_ids = list(prop_to_vars.keys())
            for i, pid_a in enumerate(prop_ids):
                for pid_b in prop_ids[i + 1 :]:
                    shared = prop_to_vars[pid_a] & prop_to_vars[pid_b]
                    if shared:
                        pa = self.properties.get(pid_a)
                        pb = self.properties.get(pid_b)
                        if pa and pb:
                            if pa.kind == "axiom" and pb.kind != "axiom":
                                self.add_edge(pid_b, EdgeType.DEPENDS_ON, pid_a)
                            elif pb.kind == "axiom" and pa.kind != "axiom":
                                self.add_edge(pid_a, EdgeType.DEPENDS_ON, pid_b)

    def wire_coverage_edges(self, keys_by_protocol_dir: Dict[str, Set[str]]) -> None:
        """Match bracket_tags on RequirementNodes to rfc_requirements keys, add COVERS edges.

        Uses tag normalization so bare tags like '4' match 'rfc9000:4.1' etc.

        A bare tag (no ``rfc<N>:`` prefix) expands only under the
        requirement's own protocol's manifest ids: the entry of
        *keys_by_protocol_dir* whose directory contains the requirement's
        file. A requirement in no listed directory (a relative path
        included), or in a protocol with no manifest, links nothing through
        a bare tag. A qualified tag names its RFC itself and is matched
        against every loaded key.

        Deliberately left on prefix/section-expansion semantics, unlike the
        exact-match-only counting in ``get_coverage_stats()`` /
        ``get_uncovered_requirements()`` above and ``compute_coverage()`` in
        ``rfc_annotations.py``. A COVERS edge is a navigational "this
        requirement construct plausibly relates to this RFC entry" hint,
        not a coverage claim -- no code path here counts these edges to
        produce a covered/uncovered number (get_coverage_stats and
        get_uncovered_requirements both recompute independently from
        bracket_tags, not by querying COVERS edges). Making this exact
        would silently narrow which RFC entries a coarse annotation can be
        browsed toward, for no coverage-count benefit.

        Args:
            keys_by_protocol_dir: Real absolute protocol directory -> the
                manifest ids loaded from that protocol's manifests, as
                ``load_manifests_by_protocol_dir`` returns it.
        """
        from ivy_lsp.core.semantic.rfc_annotations import (
            normalize_tag_to_manifest_ids,
            owning_protocol_dir,
        )

        with self._lock:
            existing = {(s, t) for s, et, t in self.edges if et == EdgeType.COVERS}
            rfc_keys = set(self.rfc_requirements.keys())
            own_keys_by_file: Dict[str, Set[str]] = {}
            for req in self.requirements.values():
                if req.file not in own_keys_by_file:
                    owner = owning_protocol_dir(req.file, keys_by_protocol_dir)
                    own_keys_by_file[req.file] = (
                        keys_by_protocol_dir[owner] if owner is not None else set()
                    )
                own_keys = own_keys_by_file[req.file]
                for tag in req.bracket_tags:
                    scope = rfc_keys if ":" in tag else own_keys
                    for rfc_id in normalize_tag_to_manifest_ids(tag, scope):
                        if (req.id, rfc_id) not in existing:
                            self.add_edge(req.id, EdgeType.COVERS, rfc_id)

    def clear_wiring_edges(self) -> None:
        """Remove all READS, DEPENDS_ON, and PROPAGATED_FROM edges.

        Called before re-wiring to prevent duplicate edges on repeated indexing.
        Preserves CONSTRAINS, WRITES, and COVERS edges.
        """
        with self._lock:
            keep_types = {EdgeType.CONSTRAINS, EdgeType.WRITES, EdgeType.COVERS}
            self.edges = [(s, t, d) for s, t, d in self.edges if t in keep_types]
            self._edge_set = set(self.edges)
            self._rebuild_adjacency()
            self._version += 1

    def populate_actions_from_symbols(self, symbols: List[Any]) -> None:
        """Create ActionNodes from symbol table entries.

        Also creates nodes from monitor_action references in existing
        requirements to ensure every CONSTRAINS target has a corresponding
        ActionNode. Both kinds are parsed actions, so each replaces a
        compile-found action of its id.
        """
        from lsprotocol.types import SymbolKind

        with self._lock:
            for sym in symbols:
                if sym.kind in (SymbolKind.Function, SymbolKind.Method):
                    if sym.name not in self.actions or sym.name in self._compile_ids:
                        # IvySymbol.range is (start_line, start_col, end_line, end_col).
                        sym_range = sym.range if sym.range else None
                        self.add_action(
                            ActionNode(
                                id=sym.name,
                                name=get_last_component(sym.name),
                                qualified_name=sym.name,
                                file=sym.file_path or "",
                                line=sym_range[0] if sym_range else 0,
                                start_col=sym_range[1] if sym_range else 0,
                                end_col=sym_range[3] if sym_range else 0,
                            )
                        )

            for req in self.requirements.values():
                if req.monitor_action and (
                    req.monitor_action not in self.actions
                    or req.monitor_action in self._compile_ids
                ):
                    self.add_action(
                        ActionNode(
                            id=req.monitor_action,
                            name=get_last_component(req.monitor_action),
                            qualified_name=req.monitor_action,
                            file=req.file,
                            line=req.line,
                            # No symbol available for monitor_action references;
                            # leave start_col/end_col at default 0.
                        )
                    )

    def populate_state_vars(self, known_vars: Set[str], symbols: List[Any]) -> None:
        """Create StateVarNodes from known variable names and the symbol table."""
        from lsprotocol.types import SymbolKind

        with self._lock:
            sym_lookup: Dict[str, Any] = {}
            for sym in symbols:
                if sym.kind in (SymbolKind.Variable, SymbolKind.Field):
                    sym_lookup[sym.name] = sym

            for var_name in known_vars:
                if var_name not in self.state_vars:
                    sym = sym_lookup.get(var_name)
                    sym_range = sym.range if sym and sym.range else None
                    self.add_state_var(
                        StateVarNode(
                            id=var_name,
                            name=get_last_component(var_name),
                            qualified_name=var_name,
                            file=sym.file_path if sym and sym.file_path else "",
                            line=sym_range[0] if sym_range else 0,
                            is_relation=False,
                            start_col=sym_range[1] if sym_range else 0,
                            end_col=sym_range[3] if sym_range else 0,
                        )
                    )

    def wire_propagation_edges(self, include_graph: Any) -> None:
        """Wire PROPAGATED_FROM edges for cross-file requirement propagation.

        For each requirement, finds files that include the requirement's
        source file and creates edges representing the propagation chain.
        """
        with self._lock:
            for req in self.requirements.values():
                included_by = include_graph.get_included_by(req.file)
                for target_file in included_by:
                    self.add_edge(req.id, EdgeType.PROPAGATED_FROM, target_file)

    def get_coverage_stats(self) -> Dict[str, int]:
        """Compute covered/uncovered/total by level.

        Counts exact tag matches only (see ``exact_manifest_id``) -- a tag
        that only resolves via prefix/section expansion does not count as
        covering any of the requirements it expands to, and a requirement
        whose every exact witness asserts nothing is demoted. This mirrors
        ``compute_coverage()`` in ``rfc_annotations.py`` and
        ``GraphSnapshot.get_coverage_stats()`` above so all three surfaces
        agree on numbers.
        """
        with self._lock:
            rfc_keys = set(self.rfc_requirements.keys())
            covered_ids = _covered_exact_ids(self.requirements.values(), rfc_keys)
            return {
                "total": len(self.rfc_requirements),
                "covered": len(covered_ids),
                "uncovered": len(self.rfc_requirements) - len(covered_ids),
            }

    def get_uncovered_requirements(self) -> List[RfcRequirement]:
        """Return RfcRequirement entries not exactly identified by any bracket tag.

        Note: despite the historical docstring this replaces, this method
        does not query COVERS edges -- it recomputes exact-match coverage
        directly from ``bracket_tags``, independent of
        ``wire_coverage_edges()``.
        """
        with self._lock:
            rfc_keys = set(self.rfc_requirements.keys())
            covered_ids = _covered_exact_ids(self.requirements.values(), rfc_keys)
            return [
                r
                for r_id, r in self.rfc_requirements.items()
                if r_id not in covered_ids
            ]

    def get_outgoing_edges(self, node_id: str) -> List[Tuple[EdgeType, str]]:
        """Return outgoing edges for the given node (copy of internal list)."""
        with self._lock:
            return list(self._outgoing.get(node_id, []))

    @property
    def outgoing(self) -> Dict[str, List[Tuple[EdgeType, str]]]:
        """Public accessor for the outgoing adjacency index."""
        return self._outgoing

    @property
    def incoming(self) -> Dict[str, List[Tuple[EdgeType, str]]]:
        """Public accessor for the incoming adjacency index."""
        return self._incoming

    def _rebuild_adjacency(self) -> None:
        """Rebuild adjacency indices from the edge list.

        IMPORTANT: Caller MUST hold ``self._lock`` before invoking.
        This method is not thread-safe on its own.
        """
        self._outgoing = defaultdict(list)
        self._incoming = defaultdict(list)
        for s, t, d in self.edges:
            self._outgoing[s].append((t, d))
            self._incoming[d].append((t, s))

    # -- Snapshot -----------------------------------------------------------

    def snapshot(self) -> GraphSnapshot:
        """Return a thread-safe frozen copy of all graph data for read-only use.

        Cached by graph version; repeated calls without mutations return
        the same GraphSnapshot instance.
        """
        with self._lock:
            if (
                self._cached_snapshot is not None
                and self._cached_snapshot_version == self._version
            ):
                return self._cached_snapshot
            snap = GraphSnapshot(
                actions=dict(self.actions),
                requirements=dict(self.requirements),
                state_vars=dict(self.state_vars),
                properties=dict(self.properties),
                rfc_requirements=dict(self.rfc_requirements),
                edges=list(self.edges),
                outgoing={k: list(v) for k, v in self._outgoing.items()},
                incoming={k: list(v) for k, v in self._incoming.items()},
                compile_found_ids=frozenset(self._compile_ids),
            )
            self._cached_snapshot = snap
            self._cached_snapshot_version = self._version
            return snap

    # -- Queries ------------------------------------------------------------

    def _query_edges(
        self,
        node_id: str,
        direction: str,
        edge_type: EdgeType,
        node_dict: dict,
    ) -> list:
        """Generic locked edge traversal returning nodes matching *edge_type*."""
        with self._lock:
            edges = (self._outgoing if direction == "outgoing" else self._incoming).get(
                node_id, []
            )
            return [
                node_dict[tid]
                for etype, tid in edges
                if etype == edge_type and tid in node_dict
            ]

    def get_requirements_for_action(self, action_name: str) -> List[RequirementNode]:
        """Return all requirements constraining *action_name*."""
        return self._query_edges(
            action_name, "incoming", EdgeType.CONSTRAINS, self.requirements
        )

    def get_state_vars_read_by(self, requirement_id: str) -> List[StateVarNode]:
        """Return state variables read by a requirement."""
        return self._query_edges(
            requirement_id, "outgoing", EdgeType.READS, self.state_vars
        )

    def get_all_state_vars_written(self) -> List[StateVarNode]:
        """Return all state vars with WRITES edges in the graph.

        Returns a conservative superset (all WRITES targets across the
        entire graph). A future refinement may track writes per-action
        for finer granularity.
        """
        with self._lock:
            written: Set[str] = set()
            for _src, etype, dst in self.edges:
                if etype == EdgeType.WRITES:
                    written.add(dst)
            return [self.state_vars[v] for v in written if v in self.state_vars]

    def get_requirements_sharing_state_var(
        self, var_name: str
    ) -> List[RequirementNode]:
        """Return requirements that read *var_name*."""
        return self._query_edges(
            var_name, "incoming", EdgeType.READS, self.requirements
        )

    def get_properties_depending_on_axiom(self, axiom_id: str) -> List[PropertyNode]:
        """Return properties that depend on *axiom_id*."""
        return self._query_edges(
            axiom_id, "incoming", EdgeType.DEPENDS_ON, self.properties
        )

    def get_active_requirements_for_file(
        self, filepath: str, include_graph: Any
    ) -> List[RequirementNode]:
        """Return requirements active in *filepath* (own + transitive includes).

        Results are cached by ``(filepath, self._version)``; any graph
        mutation bumps the version and implicitly invalidates all entries.
        """
        with self._lock:
            cache_key = (filepath, self._version)
            cached = self._active_reqs_cache.get(cache_key)
            if cached is not None:
                return cached

            active_files = {filepath}
            active_files |= include_graph.get_transitive_includes(filepath)
            result = [r for r in self.requirements.values() if r.file in active_files]

            # Keep cache bounded to avoid unbounded memory growth.
            if len(self._active_reqs_cache) > 200:
                self._active_reqs_cache.clear()
            self._active_reqs_cache[cache_key] = result
            return result

    def get_impact_of_state_var_change(
        self, var_name: str
    ) -> Dict[str, List[RequirementNode]]:
        """Return a dict mapping file paths to requirements reading *var_name*."""
        with self._lock:
            by_file: Dict[str, List[RequirementNode]] = defaultdict(list)
            for req in self.get_requirements_sharing_state_var(var_name):
                by_file[req.file].append(req)
            return dict(by_file)

    def get_requirement_counts_for_action(self, action_name: str) -> Dict[str, int]:
        """Return counts by kind for requirements constraining *action_name*."""
        with self._lock:
            counts: Dict[str, int] = defaultdict(int)
            for req in self.get_requirements_for_action(action_name):
                counts[req.kind] += 1
            return dict(counts)

    def get_all_requirements_in_file(self, filepath: str) -> List[RequirementNode]:
        """Return all requirements defined in *filepath*."""
        with self._lock:
            return [r for r in self.requirements.values() if r.file == filepath]

    def get_all_state_var_names(self) -> Set[str]:
        """Return all known state variable names."""
        with self._lock:
            return set(self.state_vars.keys())
