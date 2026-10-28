"""Typed requirement graph with nodes, edges, and query methods.

The graph is built eagerly during workspace indexing and supports
queries for cross-file requirement propagation, state-variable impact
analysis, and orphan detection.
"""

from __future__ import annotations

import logging
import os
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

from ivy_lsp.core.patterns import MIXER_NAME_RE
from ivy_lsp.infra.utils.name_utils import get_last_component

if TYPE_CHECKING:
    from ivy_lsp.core.semantic.nodes import RfcRequirement

logger = logging.getLogger(__name__)

# The first word of the detail a monitor's or an ``implement`` block's own symbol
# carries, named by its target: ``after init`` from Ivy's parser, ``after init {``
# from the lexer scan (which also writes an ``around`` as ``around``, where the
# parser's symbol reads ``before``).
_TARGET_SYMBOL_KEYWORDS = frozenset({"before", "after", "around", "implement"})


def _is_target_symbol(sym: Any) -> bool:
    """Whether *sym* is a monitor's or an ``implement`` block's own symbol.

    Args:
        sym: A ``Method`` symbol.

    Returns:
        True when its detail's first word is ``before``, ``after``, ``around``
        or ``implement``; an action's declaration carries its signature there.
    """
    words = (getattr(sym, "detail", None) or "").split(maxsplit=1)
    return bool(words) and words[0] in _TARGET_SYMBOL_KEYWORDS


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


def node_id(protocol: str, qualified_name: str) -> str:
    """Return the id of an action or a state-variable node.

    A node is named within its protocol: two protocols declaring one qualified
    name hold two nodes.

    Args:
        protocol: The protocol the node belongs to.
        qualified_name: The node's qualified name.

    Returns:
        ``"<protocol>/<qualified name>"``.
    """
    return f"{protocol}/{qualified_name}"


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

    def get_outgoing_edges(self, node_id: str) -> List[Tuple["EdgeType", str]]:
        """Return the edges out of *node_id*, each with its target (a list of its own).

        Every reader shares one copy until the graph's next write, so no
        reader is handed the copy's own list.

        Args:
            node_id: The node the edges leave.

        Returns:
            Each outgoing edge's type and target node id.
        """
        return list(self.outgoing.get(node_id, []))

    def get_incoming_edges(self, node_id: str) -> List[Tuple["EdgeType", str]]:
        """Return the edges into *node_id*, each with its source (a list of its own).

        Args:
            node_id: The node the edges reach.

        Returns:
            Each incoming edge's type and source node id.
        """
        return list(self.incoming.get(node_id, []))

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
        """Return RFC requirements not exactly identified by any RFC tag."""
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
    )  # RFC tags only, from "# [rfc9000:4.1]" or "# [rfc9000:4.1, rfc9000:8.1]"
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

    id: str  # node_id(protocol, qualified_name)
    name: str  # e.g. "sent_pkt"
    qualified_name: str  # e.g. "frame.ack.sent_pkt"
    file: str
    line: int
    is_relation: bool = False  # True if relation (bool sort + args)
    params: Optional[str] = None  # e.g. "(C:cid, L:quic_packet_type)"
    start_col: int = 0  # 0-based; 0 falls through to line-start
    end_col: int = 0  # 0-based; 0 falls through to _DEFAULT_END_COLUMN at to_lsp()
    protocol: str = field(kw_only=True)  # the protocol the node is named within


@dataclass
class ActionNode:
    """An action in the workspace: a declared action or a monitor's target.

    Never a mixer action, a relation, a function or a definition
    (:meth:`RequirementGraph.populate_actions_from_symbols`).
    """

    id: str  # node_id(protocol, qualified_name)
    name: str
    qualified_name: str
    file: str
    line: int
    start_col: int = 0  # 0-based; 0 falls through to line-start
    end_col: int = 0  # 0-based; 0 falls through to _DEFAULT_END_COLUMN at to_lsp()
    protocol: str = field(kw_only=True)  # the protocol the node is named within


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
    COVERS = "covers"  # requirement node -> RFC requirement (RFC tag match)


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

    All mutations and the graph's own queries hold an ``RLock``: the deep index
    writes on its own thread while request handlers read. A reader outside the
    graph reads one copy of it per call (:meth:`snapshot`) and takes every table
    and edge it needs from that copy, or calls one of the graph's locked
    queries; it never reads the tables themselves, which a writer changes in
    place.

    Compile-found actions, the actions only a compile of a test entry point
    finds, are kept in a set per test apart from the parsed actions, and
    ``actions`` is the union of both: a parsed action of the same id wins, and
    an id several tests' sets hold names the first of those tests by path. A
    test's set belongs to its latest compile, so rewriting or removing the
    test's own rows leaves it. The sets are never pickled.

    An action or a state-variable node is named within its protocol, the
    directory directly under the workspace's ``protocol-testing/`` that holds
    its file (:meth:`protocol_of`): its id is ``node_id(protocol, qualified
    name)``, and a requirement's edges reach its own protocol's nodes. A name
    several files of one protocol declare is one node, which shows the first
    declaration by real path, then the lowest line. The workspace root is
    never pickled: whoever holds the graph gives it one.
    """

    def __init__(self, workspace_root: Optional[str] = None) -> None:
        """Initialize empty graph with lock and adjacency indices.

        Args:
            workspace_root: The workspace whose protocols name the nodes; with
                none, every node's protocol is ``""``.
        """
        self._lock = threading.RLock()
        self._format: int = REQUIREMENT_GRAPH_FORMAT
        self._set_protocol_reading(workspace_root)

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
        the cached snapshot, which holds the union, is not stored either. Nor
        is the workspace root and what was read from it: they belong to the
        process that holds the graph.
        """
        state = self.__dict__.copy()
        del state["_lock"]
        state["actions"] = {
            aid: node
            for aid, node in self.actions.items()
            if aid not in self._compile_ids
        }
        for name in (
            "_compile_found",
            "_compile_ids",
            "_successor",
            *self._PROTOCOL_READING,
        ):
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
        self._set_protocol_reading(None)

    # -- Protocols ----------------------------------------------------------

    # The attributes _set_protocol_reading sets: never pickled.
    _PROTOCOL_READING = (
        "_naming_root",
        "_protocol_dirs",
        "_protocol_by_path",
        "_real_paths",
    )

    def _set_protocol_reading(self, workspace_root: Optional[str]) -> None:
        self._naming_root: Optional[str] = workspace_root
        self._protocol_dirs: Optional[List[str]] = None
        self._protocol_by_path: Dict[str, str] = {}
        self._real_paths: Dict[str, str] = {}

    def set_workspace_root(self, workspace_root: Optional[str]) -> None:
        """Name this graph's nodes by *workspace_root*'s protocols from now on.

        The owner of a graph that did not start with the root calls it before
        wiring: a graph loaded from a stored index, or one that replaces
        another.

        Args:
            workspace_root: The workspace root, or None for no protocols.
        """
        with self._lock:
            self._set_protocol_reading(workspace_root)

    def protocol_of(self, path: str) -> str:
        """Return the protocol a file belongs to.

        The protocol directory under ``protocol-testing/`` that holds the
        file, else the workspace root's own name (``protocol_of_file``); ``""``
        when the graph has no workspace root. The protocol directories are
        listed once per root, and each path is read once.

        Args:
            path: The file's path.

        Returns:
            The protocol's name.
        """
        if self._naming_root is None:
            return ""
        protocol = self._protocol_by_path.get(path)
        if protocol is None:
            # Lazy: the scope manager imports this module's importers.
            from ivy_lsp.core.indexer.scope_manager import (
                protocol_of_file,
                real_protocol_directories,
            )

            if self._protocol_dirs is None:
                self._protocol_dirs = real_protocol_directories(self._naming_root)
            protocol = protocol_of_file(self._naming_root, path, self._protocol_dirs)
            self._protocol_by_path[path] = protocol
        return protocol

    def node_id_for(self, path: str, qualified_name: str) -> str:
        """Return the id a name looked up from *path* resolves to.

        A lookup by name resolves in the asker's own protocol: a requirement's
        file for its edges, the open document for an editor feature, the
        compiled test for its compile-found actions.

        Args:
            path: The asking file.
            qualified_name: The name looked up.

        Returns:
            ``node_id(self.protocol_of(path), qualified_name)``.
        """
        return node_id(self.protocol_of(path), qualified_name)

    def declaration_key(
        self, path: str, line: int, col: int = 0
    ) -> Tuple[str, int, int]:
        """Return the order in which declarations of one node are compared.

        The first by real path, then the lowest line, then the lowest column:
        a node shared within one protocol shows the lowest key, whatever order
        the build adds them in. Each path is resolved once.

        Args:
            path: The declaring file.
            line: The declaration's 0-based line.
            col: The declaration's 0-based column.

        Returns:
            ``(real path, line, col)``.
        """
        real = self._real_paths.get(path)
        if real is None:
            real = os.path.realpath(path) if path else ""
            self._real_paths[path] = real
        return (real, line, col)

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

        Requirement ids are ``filepath:line`` and an action's or a state
        variable's id names its protocol (``node_id``), so two protocols that
        declare one qualified name keep both nodes; an id both graphs hold is
        one protocol's node, and the last merge wins, matching ``add_*``
        replace semantics.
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

        An edge goes with its source. One that another file's row starts stays
        when the node it reaches is removed here, so a re-index of the file
        places the node again under the same id with its edges in place; one
        into a node the file no longer declares stays until its own file is
        re-indexed.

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

            self.edges = [(s, t, d) for s, t, d in self.edges if s not in removed_ids]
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
        """Bulk-add requirements from a single file and wire their edges.

        A requirement's CONSTRAINS edge reaches its own protocol's action, and
        a write's WRITES edge its own file's protocol's state variable. Once
        manifests are loaded, the file's requirements also get their COVERS
        edges (:meth:`wire_coverage_edges`), and no other requirement does.
        """
        with self._lock:
            # Clear stale nodes/edges from previous index of this file.
            # remove_file() also acquires self._lock (RLock), safe re-entrantly.
            self.remove_file(filepath)

            for req in reqs:
                self.add_requirement(req)
                if req.monitor_action:
                    self.add_edge(
                        req.id,
                        EdgeType.CONSTRAINS,
                        self.node_id_for(req.file, req.monitor_action),
                    )
            if self.rfc_requirements:
                self.wire_coverage_edges(reqs)

            if writes:
                for var_name, filepath_w, line in writes:
                    write_id = f"{filepath_w}:{line}:write:{var_name}"
                    self.add_edge(
                        write_id,
                        EdgeType.WRITES,
                        self.node_id_for(filepath_w, var_name),
                    )

    def wire_state_var_edges(self, known_vars: Mapping[str, Set[str]]) -> None:
        """Wire READS edges from requirements/properties to state vars.

        A requirement's or a property's formula is matched against its own
        protocol's known names only, and each edge reaches that protocol's
        node. Clears existing wiring edges first to prevent duplicates on
        re-call. Call after all files are indexed so ``known_vars`` is
        complete.

        Args:
            known_vars: Each protocol's state variables' qualified names.
        """
        with self._lock:
            self.clear_wiring_edges()

            from ivy_lsp.core.analysis.formula_analyzer import (
                extract_state_var_references_text,
            )

            for reader in (*self.requirements.values(), *self.properties.values()):
                protocol = self.protocol_of(reader.file)
                refs = extract_state_var_references_text(
                    reader.formula_text, known_vars.get(protocol, set())
                )
                for var_name in refs:
                    self.add_edge(
                        reader.id, EdgeType.READS, node_id(protocol, var_name)
                    )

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

    def wire_coverage_edges(
        self, requirements: Optional[Iterable[RequirementNode]] = None
    ) -> None:
        """Match bracket_tags on RequirementNodes to rfc_requirements keys, add COVERS edges.

        Every stored tag is an RFC tag, which names its document itself, so
        each is matched against every loaded key with
        ``normalize_tag_to_manifest_ids``: exactly, or by prefix when it is
        coarse (``rfc9000:4`` links ``rfc9000:4.1`` and ``rfc9000:4.6``;
        ``rfc9000:4.6`` links its named entries, such as
        ``rfc9000:4.6:stream_limit``).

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
            requirements: The requirements to wire; every requirement of the
                graph when None. ``add_edge`` skips an edge already there.
        """
        from ivy_lsp.core.semantic.rfc_annotations import normalize_tag_to_manifest_ids

        with self._lock:
            rfc_keys = set(self.rfc_requirements.keys())
            wired = self.requirements.values() if requirements is None else requirements
            for req in wired:
                for tag in req.bracket_tags:
                    for rfc_id in normalize_tag_to_manifest_ids(tag, rfc_keys):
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

    def rewire(self, known_vars: Mapping[str, Set[str]], include_graph: Any) -> None:
        """Rebuild the READS, DEPENDS_ON and PROPAGATED_FROM edges in one lock hold.

        A reader that takes the graph's lock (a query or :meth:`snapshot`)
        sees every one of these edges as they were before the call or as they
        are after it, never the graph between the clear and the refill. Call
        after the nodes are populated.

        Args:
            known_vars: Each protocol's state variables' qualified names
                (:meth:`wire_state_var_edges`).
            include_graph: The include graph the PROPAGATED_FROM edges follow
                (:meth:`wire_propagation_edges`).
        """
        with self._lock:
            self.clear_wiring_edges()
            self.wire_state_var_edges(known_vars)
            self.wire_dependency_edges()
            self.wire_propagation_edges(include_graph)

    def populate_actions_from_symbols(self, symbols: List[Any]) -> None:
        """Create ActionNodes from symbol table entries.

        A Method symbol names an action within its file's protocol: an
        action's declaration, or the symbol a monitor (``before``, ``after``,
        ``around``) or an ``implement`` block gives its target. A Function
        symbol is state or a pure function (a relation, function, definition
        or derived) and makes no node, nor does a mixer action, the action
        Ivy's parser makes of each such block (``patterns.MIXER_NAME_RE``).

        A name several symbols of one protocol declare is one node. A
        declaration outranks a monitor's or an ``implement`` block's symbol,
        which places its target's node only when no declaration of the target
        is among *symbols*: a nested action has no top-level declaration
        symbol, so its monitor is its only anchor. Within a rank the node is on
        the lowest declaration (:meth:`declaration_key`), whatever order
        *symbols* holds them in, and it replaces a node of that id that shows
        another declaration, a monitor target's included. The roles are told
        apart by each symbol's kind, name and detail, until the symbols carry
        the keyword that declares them.

        Also creates nodes from monitor_action references in existing
        requirements to ensure every CONSTRAINS target has a corresponding
        ActionNode, in the requirement's own protocol: a target still absent
        gets the lowest monitoring requirement's file and line. Both kinds are
        parsed actions, so each replaces a compile-found action of its id.
        """
        from lsprotocol.types import SymbolKind

        with self._lock:
            declared: Dict[str, Tuple[Tuple[int, str, int, int], ActionNode]] = {}
            for sym in symbols:
                if sym.kind != SymbolKind.Method or MIXER_NAME_RE.search(sym.name):
                    continue
                # IvySymbol.range is (start_line, start_col, end_line, end_col).
                sym_range = sym.range if sym.range else None
                file = sym.file_path or ""
                line = sym_range[0] if sym_range else 0
                start_col = sym_range[1] if sym_range else 0
                # A declaration (rank 0) outranks a target's symbol (rank 1).
                ranked = (int(_is_target_symbol(sym)),) + self.declaration_key(
                    file, line, start_col
                )
                aid = self.node_id_for(file, sym.name)
                if aid in declared and declared[aid][0] <= ranked:
                    continue
                declared[aid] = (
                    ranked,
                    ActionNode(
                        id=aid,
                        name=get_last_component(sym.name),
                        qualified_name=sym.name,
                        file=file,
                        line=line,
                        start_col=start_col,
                        end_col=sym_range[3] if sym_range else 0,
                        protocol=self.protocol_of(file),
                    ),
                )
            for aid, (_ranked, node) in declared.items():
                if aid in self._compile_ids or self.actions.get(aid) != node:
                    self.add_action(node)

            targets: Dict[str, Tuple[Tuple[str, int, int], RequirementNode]] = {}
            for req in self.requirements.values():
                if not req.monitor_action:
                    continue
                aid = self.node_id_for(req.file, req.monitor_action)
                if aid in self.actions and aid not in self._compile_ids:
                    continue
                key = self.declaration_key(req.file, req.line, req.col)
                if aid not in targets or key < targets[aid][0]:
                    targets[aid] = (key, req)
            for aid, (_key, req) in targets.items():
                self.add_action(
                    ActionNode(
                        id=aid,
                        name=get_last_component(req.monitor_action),
                        qualified_name=req.monitor_action,
                        file=req.file,
                        line=req.line,
                        # No symbol available for monitor_action references;
                        # leave start_col/end_col at default 0.
                        protocol=self.protocol_of(req.file),
                    )
                )

    def populate_state_vars(
        self, known_vars: Mapping[str, Set[str]], symbols: List[Any]
    ) -> None:
        """Create StateVarNodes from each protocol's known variable names.

        Each name of ``known_vars[protocol]`` is a node of that protocol. Its
        file and line come from the lowest Variable or Field symbol of that
        protocol and name (:meth:`declaration_key`), whatever order *symbols*
        holds them in, and replace a node of that id that shows another
        declaration; a name no such symbol declares gets a node with no file
        when it has none.

        Args:
            known_vars: Each protocol's state variables' qualified names.
            symbols: The symbol table's symbols.
        """
        from lsprotocol.types import SymbolKind

        with self._lock:
            declared: Dict[str, Tuple[Tuple[str, int, int], Any]] = {}
            for sym in symbols:
                if sym.kind not in (SymbolKind.Variable, SymbolKind.Field):
                    continue
                sym_range = sym.range if sym.range else None
                file = sym.file_path or ""
                key = self.declaration_key(
                    file,
                    sym_range[0] if sym_range else 0,
                    sym_range[1] if sym_range else 0,
                )
                vid = self.node_id_for(file, sym.name)
                if vid not in declared or key < declared[vid][0]:
                    declared[vid] = (key, sym)

            for protocol, names in known_vars.items():
                for var_name in names:
                    vid = node_id(protocol, var_name)
                    current = self.state_vars.get(vid)
                    found = declared.get(vid)
                    if found is None:
                        if current is None:
                            self.add_state_var(
                                StateVarNode(
                                    id=vid,
                                    name=get_last_component(var_name),
                                    qualified_name=var_name,
                                    file="",
                                    line=0,
                                    is_relation=False,
                                    protocol=protocol,
                                )
                            )
                        continue
                    sym = found[1]
                    sym_range = sym.range if sym.range else None
                    node = StateVarNode(
                        id=vid,
                        name=get_last_component(var_name),
                        qualified_name=var_name,
                        file=sym.file_path or "",
                        line=sym_range[0] if sym_range else 0,
                        is_relation=False,
                        start_col=sym_range[1] if sym_range else 0,
                        end_col=sym_range[3] if sym_range else 0,
                        protocol=protocol,
                    )
                    if current != node:
                        self.add_state_var(node)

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
        """Return RfcRequirement entries not exactly identified by any RFC tag.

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

    def get_incoming_edges(self, node_id: str) -> List[Tuple[EdgeType, str]]:
        """Return the edges into the given node, each with its source (a copy).

        Read under the graph's lock, so a re-wire in progress on another
        thread (:meth:`rewire`) is waited for, not seen half done.

        Args:
            node_id: The node the edges reach.

        Returns:
            Each incoming edge's type and source node id.
        """
        with self._lock:
            return list(self._incoming.get(node_id, []))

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

    def state_var_names_by_protocol(self) -> Dict[str, Set[str]]:
        """Return each protocol's state variables' qualified names."""
        with self._lock:
            names: Dict[str, Set[str]] = {}
            for node in self.state_vars.values():
                names.setdefault(node.protocol, set()).add(node.qualified_name)
            return names
