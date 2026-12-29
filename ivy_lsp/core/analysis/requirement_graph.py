"""Typed requirement graph with nodes, edges, and query methods.

The graph is built eagerly during workspace indexing and supports
queries for cross-file requirement propagation, state-variable impact
analysis, and orphan detection.
"""

from __future__ import annotations

import os
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    TypeVar,
)

from ivy_lsp.core.parsing.symbols import (
    MONITOR_KEYWORDS,
    is_action,
    is_state_variable,
    iter_qualified_rows,
)
from ivy_lsp.core.patterns import MIXER_NAME_RE
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.linked_folders import Links, linked_protocol_folders
from ivy_lsp.infra.utils.name_utils import get_last_component
from ivy_lsp.infra.utils.path_normalize import remap_node_id
from ivy_lsp.infra.utils.serialization import StalePickleFormat

if TYPE_CHECKING:
    from ivy_lsp.core.parsing.symbols import IvySymbol
    from ivy_lsp.core.semantic.nodes import RfcRequirement

logger = get_logger(__name__)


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
    ``write_sites`` and ``dropped_writes`` are the graph's own tables
    (:class:`RequirementGraph`).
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
    write_sites: Dict[Tuple[str, str], List[Tuple[str, int]]] = field(
        default_factory=dict
    )
    dropped_writes: Dict[str, int] = field(default_factory=dict)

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

    def get_requirement_counts_for_action(self, action_name: str) -> Dict[str, int]:
        """Count the requirements constraining an action, by kind.

        Args:
            action_name: The action's node id.

        Returns:
            Each requirement kind (``require``, ``ensure``, ...) and how many of
            the action's requirements have it.
        """
        counts: Dict[str, int] = defaultdict(int)
        for req in self.get_requirements_for_action(action_name):
            counts[req.kind] += 1
        return dict(counts)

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

    def get_requirements_sharing_state_var(
        self, var_name: str
    ) -> List["RequirementNode"]:
        """Return requirements that read the given state variable."""
        return self._query_edges(
            var_name, "incoming", EdgeType.READS, self.requirements
        )

    def get_state_vars_written_by_action(self, action_id: str) -> List["StateVarNode"]:
        """Return the state variables an action's body and its monitors assign.

        Args:
            action_id: The action's node id.

        Returns:
            Each state variable one of its WRITES edges reaches.
        """
        return self._query_edges(
            action_id, "outgoing", EdgeType.WRITES, self.state_vars
        )


# ---------------------------------------------------------------------------
# Node types
# ---------------------------------------------------------------------------


@dataclass
class RequirementNode:
    """A require/ensure/assume/assert statement, as written in a body of a file."""

    id: str  # "filepath:line:n" unique key, as number_requirements gives it
    kind: str  # "require" | "ensure" | "assume" | "assert"
    formula_text: str
    line: int  # 0-based
    start_col: int  # 0-based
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
    # The ``if``, ``else`` and ``while`` tests around the statement, outermost first,
    # each {"kind": "if" | "else" | "while", "text": the test as the tier writes a
    # formula}. An ``else`` holds its ``if``'s test; an ``else if`` is two entries.
    # None: the tier did not record them.
    conditions: Optional[List[Dict[str, str]]] = None
    # What they and the formula's own antecedent demand of ``_generating``, by the
    # names in generating_sense. None: not recorded.
    generating_sense: Optional[str] = None
    # Whether the statement asserts nothing, as is_trivial_formula reads its kind and
    # its text: only the text ``true`` does so far. Ivy's parser prints ``(true)`` so
    # too, and the light tiers keep the brackets.
    trivial: bool = False
    # The predicate in the normal form its triviality is decided on. None: it was not
    # reduced to one, as no tier does yet.
    assertion_expr: Optional[str] = None

    def to_dict(self) -> dict:
        """Serialize to a plain dictionary for cross-process transfer."""
        return {
            "id": self.id,
            "kind": self.kind,
            "formula_text": self.formula_text,
            "line": self.line,
            "start_col": self.start_col,
            "file": self.file,
            "monitor_action": self.monitor_action,
            "mixin_kind": self.mixin_kind,
            "bracket_tags": list(self.bracket_tags),
            "extraction_tier": self.extraction_tier,
            "end_col": self.end_col,
            "conditions": self.conditions,
            "generating_sense": self.generating_sense,
            "trivial": self.trivial,
            "assertion_expr": self.assertion_expr,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RequirementNode":
        """Deserialize from a plain dictionary.

        Reads ``extraction_tier`` strictly (``d["extraction_tier"]``, no
        default) so a pre-stamp dict from a stale ``requirements.json``
        raises ``KeyError`` instead of silently defaulting to ``""`` --
        defaulting would fabricate provenance the extractor never recorded
        and defeat the point of the tier stamp. ``conditions``,
        ``generating_sense`` and ``assertion_expr`` are read strictly too:
        None says that the tier did not record them, which a dict without the
        key does not. So is ``trivial``: False says that the statement
        asserts something. ``start_col`` is required like every key named so
        far: a row that still calls it ``col`` is refused. ``bracket_tags``
        and ``end_col`` fall back to their dataclass defaults since those
        were already optional/absent in the pre-Task-2 wire format.
        """
        return cls(
            id=d["id"],
            kind=d["kind"],
            formula_text=d["formula_text"],
            line=d["line"],
            start_col=d["start_col"],
            file=d["file"],
            monitor_action=d["monitor_action"],
            mixin_kind=d["mixin_kind"],
            bracket_tags=list(d.get("bracket_tags", [])),
            extraction_tier=d["extraction_tier"],
            end_col=d.get("end_col", 0),
            conditions=d["conditions"],
            generating_sense=d["generating_sense"],
            trivial=d["trivial"],
            assertion_expr=d["assertion_expr"],
        )


def number_requirements(nodes: List[RequirementNode]) -> List[RequirementNode]:
    """Give one file's requirements their ids, ``file:line:n``, in place.

    *n* counts, from 0, the requirement statements that start on the line, so two
    on one line have two ids and an extraction tier that reads both gives each the
    id every other tier does.

    Args:
        nodes: The file's requirements, those of one line in source order.

    Returns:
        *nodes*.
    """
    started: Counter = Counter()
    for node in nodes:
        node.id = f"{node.file}:{node.line}:{started[node.line]}"
        started[node.line] += 1
    return nodes


@dataclass(frozen=True)
class StateWrite:
    """An assignment, as written in a body of a file.

    Attributes:
        var: The name it assigns to, as its extraction tier writes a name; whether
            that is a state variable is the graph's to say.
        file: The file.
        line: Its 0-based line.
        action: The action the body around it belongs to, as a requirement in that
            body names its ``monitor_action``; ``""`` when it stands in no body.
    """

    var: str
    file: str
    line: int
    action: str

    def to_dict(self) -> dict:
        """Return the write as a stored index holds it, under its file's name."""
        return {"var": self.var, "line": self.line, "action": self.action}

    @classmethod
    def from_dict(cls, d: dict, file: str) -> "StateWrite":
        """Read a stored write back; a row without one of the keys raises.

        Args:
            d: The row :meth:`to_dict` made.
            file: The file it was stored under.

        Returns:
            The write.
        """
        return cls(var=d["var"], file=file, line=d["line"], action=d["action"])


# Why a build counts a write apart (RequirementGraph.dropped_writes).
OUTSIDE_ACTION = "outside_action"
NOT_STATE = "not_state"


@dataclass
class StateVarNode:
    """A state variable: a relation, function, individual, var or parameter.

    :meth:`RequirementGraph.populate_state_vars` says which declarations are.
    """

    id: str  # node_id(protocol, qualified_name)
    name: str  # e.g. "sent_pkt"
    qualified_name: str  # e.g. "frame.ack.sent_pkt"
    file: str
    line: int
    is_relation: bool = False  # True if relation (bool sort + args)
    params: Optional[str] = None  # e.g. "(C:cid, L:quic_packet_type)"
    start_col: int = 0  # 0-based; 0 falls through to line-start
    end_col: int = 0  # 0-based; 0 falls through to _DEFAULT_END_COLUMN at to_lsp()
    expansion: bool = False  # its row's: the variable is an instance expansion
    protocol: str = field(kw_only=True)  # the protocol the node is named within


@dataclass
class ActionNode:
    """An action in the workspace: a declared action or a requirement's target.

    Never a monitor's own row, a relation, a function or a definition
    (:meth:`RequirementGraph.populate_actions_from_symbols`).
    """

    id: str  # node_id(protocol, qualified_name)
    name: str
    qualified_name: str
    file: str
    line: int
    start_col: int = 0  # 0-based; 0 falls through to line-start
    end_col: int = 0  # 0-based; 0 falls through to _DEFAULT_END_COLUMN at to_lsp()
    expansion: bool = False  # its row's: the action is an instance expansion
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


_Node = TypeVar("_Node", ActionNode, StateVarNode)


class _Spot(NamedTuple):
    """Where a node's name is declared, or is named by a monitor or a statement."""

    name: str
    file: str
    line: int
    start_col: int = 0
    end_col: int = 0
    expansion: bool = False


def _declarations(
    symbols: Iterable["IvySymbol"], admits: Callable[["IvySymbol"], bool]
) -> Iterator[_Spot]:
    """Give the spot of each row, at any depth, that *admits* accepts."""
    for name, row in iter_qualified_rows(symbols):
        if admits(row):
            line, start_col, _end_line, end_col = row.range
            file = row.file_path or ""
            yield _Spot(name, file, line, start_col, end_col, row.expansion)


# ---------------------------------------------------------------------------
# Edge types
# ---------------------------------------------------------------------------


class EdgeType(Enum):
    """Edge types in the requirement dependency graph."""

    READS = "reads"  # requirement/property -> state var
    WRITES = "writes"  # action whose body or monitor assigns -> state var
    CONSTRAINS = "constrains"  # requirement -> action (before/after)
    DEPENDS_ON = "depends_on"  # invariant -> axiom (shared state vars)
    PROPAGATED_FROM = "propagated_from"  # cross-file via include chain
    COVERS = "covers"  # requirement node -> RFC requirement (RFC tag match)


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

# Bumped whenever RequirementGraph's pickled shape changes incompatibly.
# __setstate__ rejects any pickle stamped with a different value instead of
# silently upgrading it -- a stale graph lacks what this engine reads in it
# (each note below says what) and must be built again, not patched in.
#
# 3: a requirement is a statement as written, with the id ``file:line:n``; a graph
# pickled at 2 names it by its line alone, so two on one line are one, and holds a row
# for each instance of a module's statement, on the ``instance`` line. A row says which
# tests enclose the statement and what it demands of ``_generating``.
#
# 4: a row says whether its statement asserts nothing, and has a place for the
# predicate's normal form; one pickled at 3 says neither.
#
# 5: a requirement's column is ``start_col``, as on the graph's other nodes; a row
# pickled at 4 has it as ``col``, so the attribute every reader asks for is missing.
#
# 6: a write is an edge from the action whose body holds the assignment, with its places
# in ``write_sites``; one pickled at 5 has neither, and no action and no state variable.
#
# 7: an action and a state variable each say whether they are an instance expansion;
# none pickled at 6 does, so an expansion would draw the hints that pass over it.
#
# 8: an assignment to a map's element or from a call is a WRITES edge on every
# extraction tier. On the light tiers one to an enclosing object's state is too, and one
# to a local or a parameter with the name of a state variable is none, each where the
# same file declares the name. A graph pickled at 7 can lack such edges and hold false
# ones. The id of an action or a state variable opens with the link's name when its
# protocol's folder is a link; at 7 with that of the folder the link leads to.
REQUIREMENT_GRAPH_FORMAT = 8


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

    A WRITES edge goes from the action whose body, or whose monitor's body, makes
    the assignment to the state variable it assigns (:meth:`wire_write_edges`).
    ``write_sites`` holds where: each edge's two ids and the file and 0-based line
    of every assignment behind it. An assignment in no body has the id
    ``file:line:write:variable`` for an action.

    Where the holding process built the graph from is ``built_from``: the stored
    indexes' merge marks its graph ``"stored_indexes"``, and the light build
    marks its graph ``"light_build"``. The light build names in
    ``skipped_protocols`` the protocols whose stored index the merge could not
    take, and the merge names there each protocol whose folder cannot be read. An
    unmarked graph's build is not known (``None``). Like the workspace root, both
    belong to the process that holds the graph and are never pickled.
    """

    built_from: Optional[str] = None
    skipped_protocols: Tuple[str, ...] = ()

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

        self.write_sites: Dict[Tuple[str, str], List[Tuple[str, int]]] = {}
        # Each file's assignments as read, and how many of them the last wiring
        # counted apart, by reason.
        self._writes: Dict[str, List[StateWrite]] = {}
        self._dropped: Dict[str, Dict[str, int]] = {}

        self.edges: List[Tuple[str, EdgeType, str]] = []
        self._edge_set: Set[Tuple[str, EdgeType, str]] = set()
        self._outgoing: Dict[str, List[Tuple[EdgeType, str]]] = defaultdict(list)
        self._incoming: Dict[str, List[Tuple[EdgeType, str]]] = defaultdict(list)

        # Counts the graph's mutations (see ``version``).
        self._version: int = 0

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
        is the workspace root and what was read from it, nor where the graph
        was built from: they belong to the process that holds the graph.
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
            "built_from",
            "skipped_protocols",
            *self._PROTOCOL_READING,
        ):
            state.pop(name, None)
        state["_cached_snapshot"] = None
        state["_cached_snapshot_version"] = -1
        return state

    def __setstate__(self, state: dict) -> None:
        """Rebuild the RLock after deserialization.

        Rejects a state stamped with a stale ``_format`` instead of
        silently accepting it: an old-format pickle lacks what this engine
        reads in it and must be built again, not upgraded in place (no
        backward-compat shim).
        The caller (``_load_pickle`` in ``workspace/context.py``) already
        catches broad ``Exception`` and returns ``None``, so raising here
        is sufficient to make a stale pickle behave like a missing one.

        Raises:
            StalePickleFormat: If the state's format stamp is missing or
                different; the loader names the pickle ``stale`` by this type.
        """
        if state.get("_format") != REQUIREMENT_GRAPH_FORMAT:
            raise StalePickleFormat(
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
        "_protocol_folders",
        "_protocol_by_path",
        "_real_paths",
    )

    def _set_protocol_reading(self, workspace_root: Optional[str]) -> None:
        self._naming_root: Optional[str] = workspace_root
        # The protocols' real folders and the links among them, None until read. One
        # value: a reader without the lock never meets the one without the other.
        self._protocol_folders: Optional[Tuple[List[str], Links]] = None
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

    @property
    def version(self) -> int:
        """Monotonic version counter; incremented on every mutation."""
        with self._lock:
            return self._version

    def protocol_of(self, path: str) -> str:
        """Return the protocol a file belongs to.

        The protocol directory under ``protocol-testing/`` that holds the
        file, by its name there when it is a link, else the workspace root's own
        name (``protocol_of_file``); ``""`` when the graph has no workspace root.
        The protocol directories and the links among them are listed once per
        root, and each path is read once.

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

            folders = self._protocol_folders
            if folders is None:
                folders = self._protocol_folders = (
                    real_protocol_directories(self._naming_root),
                    linked_protocol_folders(self._naming_root),
                )
            protocol = protocol_of_file(self._naming_root, path, *folders)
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

    def make_relative(self, base_dir: str) -> None:
        """Name every file by its path from *base_dir*, as a stored index does.

        An action's and a state variable's id names no file, so it stays. The
        reader of the index puts the files back in place
        (:meth:`~ivy_lsp.core.analysis.test_scope.ScopedRequirementModel.remap_paths`).

        Args:
            base_dir: The protocol's folder, named as the graph's files name it.
        """
        with self._lock:
            self._rename_files(lambda path: os.path.relpath(path, base_dir))

    def _rename_files(self, name_of: Callable[[str], str]) -> None:
        """Rename the file of every node, write and edge; caller holds the lock."""
        # An edge end or a writer says no file, so each is looked up by its old id.
        ids: Dict[str, str] = {}

        def rename(old_id: str, file: str) -> str:
            ids[old_id] = remap_node_id(old_id, file, name_of(file))
            return ids[old_id]

        # Node IDs open with the file: "filepath:line:n", "filepath:line"
        for collection in (self.requirements, self.properties):
            nodes = list(collection.values())
            collection.clear()
            for node in nodes:
                node.id = rename(node.id, node.file)
                node.file = name_of(node.file)
                collection[node.id] = node

        for named in (self.actions, self.state_vars):
            for named_node in named.values():
                if named_node.file:
                    named_node.file = name_of(named_node.file)

        self._writes = {
            name_of(file): [replace(write, file=name_of(file)) for write in writes]
            for file, writes in self._writes.items()
        }
        self._dropped = {name_of(file): n for file, n in self._dropped.items()}
        # A writer that is no action is a place in the file of its sites.
        self.write_sites = {
            (rename(writer, sites[0][0]), var): [
                (name_of(file), line) for file, line in sites
            ]
            for (writer, var), sites in self.write_sites.items()
        }
        self.edges = [
            (ids.get(src, src), etype, ids.get(tgt, tgt))
            for src, etype, tgt in self.edges
        ]
        self._edge_set = set(self.edges)
        self._rebuild_adjacency()
        self._version += 1

    # -- Mutation -----------------------------------------------------------

    def add_requirement(self, node: RequirementNode) -> None:
        """Add a requirement node to the graph, unless its id is already there.

        An id names one written statement, so a second node of an id is a
        producer's fault: the first is kept and a warning names the id. A file read
        again is removed first (:meth:`remove_file`).

        Args:
            node: The requirement.
        """
        with self._lock:
            if node.id in self.requirements:
                logger.warning(
                    "Requirement %s is already in the graph; the first is kept",
                    node.id,
                )
                return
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

        Requirement ids are ``filepath:line:n`` and an action's or a state
        variable's id names its protocol (``node_id``), so two protocols that
        declare one qualified name keep both nodes; an id both graphs hold is
        one protocol's node, and the last merge wins, except a requirement's: the
        first is kept, with a warning when the two differ
        (:meth:`add_requirement`).
        Edges are deduplicated, so merging the same graph twice is safe.
        Only *other*'s parsed actions are merged: its compile-found actions
        belong to its own compile results. A file's assignments and what the wiring
        of *other* made of them come along whole.

        Args:
            other: Graph to merge in. Its lock is deliberately NOT acquired --
                the caller must ensure it is not being mutated concurrently,
                which holds for a deserialized offline graph.
        """
        with self._lock:
            for rid, req in other.requirements.items():
                if self.requirements.get(rid) != req:
                    self.add_requirement(req)
            self.state_vars.update(other.state_vars)
            for aid, node in other.actions.items():
                if aid not in other._compile_ids:
                    self.actions[aid] = node
                    self._compile_ids.discard(aid)
            self.properties.update(other.properties)
            self.rfc_requirements.update(other.rfc_requirements)
            self._writes.update(other._writes)
            self._dropped.update(other._dropped)
            for pair, sites in other.write_sites.items():
                held = self.write_sites.setdefault(pair, [])
                held.extend(site for site in sites if site not in held)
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

        A WRITES edge goes with its last assignment instead: one from an action
        declared here stays while another file's monitor of it assigns the variable.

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

            unwritten = self._forget_writes(target_filepath)

            if not removed_ids and not unwritten:
                return

            def stays(edge: Tuple[str, EdgeType, str]) -> bool:
                source, edge_type, target = edge
                if edge_type == EdgeType.WRITES:
                    if (source, target) in self.write_sites:
                        return True
                    if (source, target) in unwritten:
                        return False
                return source not in removed_ids

            self.edges = [edge for edge in self.edges if stays(edge)]
            self._edge_set = set(self.edges)
            self._rebuild_adjacency()
            self._version += 1

    def _forget_writes(self, filepath: str) -> Set[Tuple[str, str]]:
        """Drop one file's assignments; return the pairs that hold none any more."""
        self._dropped.pop(filepath, None)
        if not self._writes.pop(filepath, None):
            return set()
        gone: Set[Tuple[str, str]] = set()
        for pair, sites in self.write_sites.items():
            kept = [site for site in sites if site[0] != filepath]
            if kept:
                sites[:] = kept
            else:
                gone.add(pair)
        for pair in gone:
            del self.write_sites[pair]
        return gone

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
        """Store one test's set unless a newer one is stored; caller holds the lock."""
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
        writes: Optional[List[StateWrite]] = None,
    ) -> None:
        """Bulk-add requirements from a single file and wire their edges.

        A requirement's CONSTRAINS edge reaches its own protocol's action. Once
        manifests are loaded, the file's requirements also get their COVERS
        edges (:meth:`wire_coverage_edges`), and no other requirement does. The
        writes get their edges to the state variables the graph has now; the next
        wiring places them all again (:meth:`wire_write_edges`).

        Args:
            filepath: The file; what the graph held of it goes first.
            reqs: Its requirements.
            writes: Its assignments.
        """
        with self._lock:
            # Clear stale nodes/edges from previous index of this file.
            # remove_file() also acquires self._lock (RLock), safe re-entrantly.
            # The state variables on the file stay until the next wiring reads
            # which ones are declared (populate_state_vars).
            on_file = {v.id: v for v in self.state_vars.values() if v.file == filepath}
            self.remove_file(filepath)
            self.state_vars.update(on_file)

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
                self._writes[filepath] = list(writes)
                self._place_writes(filepath, self.state_var_names_by_protocol())

    def wire_write_edges(self, known_vars: Mapping[str, Set[str]]) -> None:
        """Place every file's assignments as WRITES edges, afresh.

        An assignment writes the state variable its target names, or the longest
        prefix of it that is one, a map's brackets being one step
        (:func:`~ivy_lsp.core.analysis.formula_analyzer.match_state_var`), in its
        file's own protocol. One to anything else, a local (``loc:x``) or a parameter
        (``fml:x``), makes no edge and is counted (:attr:`dropped_writes`). A light
        tier names the target as Ivy's parser does only where the same file declares
        the name: another, such as a parameter that an included file declares, stays
        as it is written, and can so be taken for a state variable. It names what a
        module's body assigns by the module, the parser by each instance.

        Args:
            known_vars: Each protocol's state variables' qualified names.
        """
        with self._lock:
            self.edges = [e for e in self.edges if e[1] != EdgeType.WRITES]
            self._edge_set = set(self.edges)
            self._rebuild_adjacency()
            self.write_sites = {}
            self._version += 1
            for filepath in self._writes:
                self._place_writes(filepath, known_vars)

    def _place_writes(self, filepath: str, known_vars: Mapping[str, Set[str]]) -> None:
        """Add one file's WRITES edges and their sites, and count the rest."""
        from ivy_lsp.core.analysis.formula_analyzer import match_state_var

        protocol = self.protocol_of(filepath)
        known = known_vars.get(protocol, set())
        dropped = {OUTSIDE_ACTION: 0, NOT_STATE: 0}
        for write in self._writes[filepath]:
            var = match_state_var(write.var, known)
            if var is None:
                dropped[NOT_STATE] += 1
                continue
            if write.action:
                writer = node_id(protocol, write.action)
            else:
                dropped[OUTSIDE_ACTION] += 1
                writer = f"{filepath}:{write.line}:write:{write.var}"
            pair = (writer, node_id(protocol, var))
            self.write_sites.setdefault(pair, []).append((filepath, write.line))
            self.add_edge(writer, EdgeType.WRITES, pair[1])
        self._dropped[filepath] = dropped

    @property
    def dropped_writes(self) -> Dict[str, int]:
        """How many assignments tie no action to a state variable, by reason.

        ``not_state``: the target names no state variable, so there is no edge.
        ``outside_action``: it stands in no body, so its edge starts at its own
        place in the text.
        """
        with self._lock:
            return {
                reason: sum(counts[reason] for counts in self._dropped.values())
                for reason in (OUTSIDE_ACTION, NOT_STATE)
            }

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
        """Match RequirementNodes' bracket_tags to rfc_requirements; add COVERS edges.

        Every stored tag is an RFC tag, which names its document itself, so
        each is matched against every loaded key with
        ``normalize_tag_to_manifest_ids``: exactly, or by prefix when it is
        coarse (``rfc9000:4`` links ``rfc9000:4.1`` and ``rfc9000:4.6``;
        ``rfc9000:4.6`` links its named entries, such as
        ``rfc9000:4.6:stream_limit``).

        Deliberately left on prefix/section-expansion semantics, unlike the
        exact-match-only counting in ``get_coverage_stats()`` /
        ``get_uncovered_requirements()`` below and ``compute_coverage()`` in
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
        """Rebuild every edge that needs the whole graph's nodes, in one lock hold.

        They are the READS, WRITES, DEPENDS_ON and PROPAGATED_FROM edges.

        A reader that takes the graph's lock (a query or :meth:`snapshot`)
        sees every one of these edges as they were before the call or as they
        are after it, never the graph between the clear and the refill. Call
        after the nodes are populated.

        Args:
            known_vars: Each protocol's state variables' qualified names
                (:meth:`wire_state_var_edges`).
            include_graph: The include graph the PROPAGATED_FROM edges follow
                (:meth:`wire_propagation_edges`); None wires none.
        """
        with self._lock:
            self.wire_write_edges(known_vars)
            self.wire_state_var_edges(known_vars)
            self.wire_dependency_edges()
            if include_graph is not None:
                self.wire_propagation_edges(include_graph)

    def populate_actions_from_symbols(self, symbols: Iterable["IvySymbol"]) -> None:
        """Make a node of every declared action, and of every target left over.

        A declared action is a row, at any depth, that
        :func:`~ivy_lsp.core.parsing.symbols.is_action` accepts; its node is named by
        the whole dotted name, within its file's protocol. A name several rows of one
        protocol declare is one node, on the lowest declaration
        (:meth:`declaration_key`), whatever order *symbols* holds them in; it replaces
        a node of that id that shows another declaration.

        A target that no row declares gets a node too, so ``init`` is an action. The
        top-level row of a monitor or an ``implement`` block is named by its target and
        places it; one inside another row places nothing, for the lexer scan names it
        from the bodies around it. A target with no such row is placed by the
        lowest requirement for it, else by the lowest assignment in a monitor of it, in
        that statement's own protocol, so every CONSTRAINS edge reaches a node and
        every WRITES edge of an action starts at one. A later call moves its node to
        the place it then finds.

        All of these are parsed actions, so each replaces a compile-found action of its
        id. A target's node declares nothing: an orphan requirement is judged against
        the semantic model's declarations instead
        (:mod:`ivy_lsp.core.analysis.orphan_basis`).

        Args:
            symbols: The files' top-level rows, each with its children.
        """
        rows = list(symbols)
        with self._lock:
            declared = self._lowest(_declarations(rows, is_action))
            for aid, spot in declared.items():
                node = self._node_at(ActionNode, aid, spot)
                if aid in self._compile_ids or self.actions.get(aid) != node:
                    self.add_action(node)

            monitors = (
                _Spot(
                    row.name,
                    row.file_path or "",
                    row.range[0],
                    row.range[1],
                    row.range[3],
                )
                for row in rows
                if row.decl_keyword in MONITOR_KEYWORDS
                and not MIXER_NAME_RE.match(row.name)
            )
            targets = (
                # No symbol available for monitor_action references;
                # leave start_col/end_col at default 0.
                _Spot(req.monitor_action, req.file, req.line)
                for req in self.requirements.values()
                if req.monitor_action
            )
            writers = (
                _Spot(write.action, write.file, write.line)
                for writes in self._writes.values()
                for write in writes
                if write.action
            )
            placed = set(declared)
            for spots in (monitors, targets, writers):
                for aid, spot in self._lowest(spots).items():
                    if aid in placed:
                        continue
                    placed.add(aid)
                    node = self._node_at(ActionNode, aid, spot)
                    if aid in self._compile_ids or self.actions.get(aid) != node:
                        self.add_action(node)

    def populate_state_vars(self, symbols: Iterable["IvySymbol"]) -> None:
        """Make the state-variable nodes exactly those *symbols* declare.

        A state variable is a row, at any depth, that
        :func:`~ivy_lsp.core.parsing.symbols.is_state_variable` accepts. Its node is
        named by the whole dotted name, within its file's protocol; a name several
        rows of one protocol declare is one node, on the lowest declaration
        (:meth:`declaration_key`). A node that no row declares any more goes.

        Args:
            symbols: The files' top-level rows, each with its children.
        """
        with self._lock:
            declared = self._lowest(_declarations(symbols, is_state_variable))
            nodes = {
                vid: self._node_at(StateVarNode, vid, spot)
                for vid, spot in declared.items()
            }
            if nodes != self.state_vars:
                self.state_vars = nodes
                self._version += 1

    def _lowest(self, spots: Iterable[_Spot]) -> Dict[str, _Spot]:
        """Give each node id its lowest spot (:meth:`declaration_key`)."""
        lowest: Dict[str, Tuple[Tuple[str, int, int], _Spot]] = {}
        for spot in spots:
            nid = self.node_id_for(spot.file, spot.name)
            key = self.declaration_key(spot.file, spot.line, spot.start_col)
            if nid not in lowest or key < lowest[nid][0]:
                lowest[nid] = (key, spot)
        return {nid: spot for nid, (_key, spot) in lowest.items()}

    def _node_at(self, kind: Callable[..., _Node], nid: str, spot: _Spot) -> _Node:
        """Make the action or the state variable *nid* that *spot* names.

        It keeps the row's mark of an instance expansion (``expansion``).
        """
        return kind(
            id=nid,
            name=get_last_component(spot.name),
            qualified_name=spot.name,
            file=spot.file,
            line=spot.line,
            start_col=spot.start_col,
            end_col=spot.end_col,
            expansion=spot.expansion,
            protocol=self.protocol_of(spot.file),
        )

    def wire_symbols(
        self, symbols: Iterable["IvySymbol"], include_graph: Any = None
    ) -> None:
        """Make the graph's nodes and wiring from the files' rows, in one lock hold.

        Every build of a requirement graph ends with this call, so they all read
        one set of actions and state variables and wire them one way: a Language
        Server's index, the build an MCP process makes from the sources, and a stored
        index's. Call it once every file's requirements are in.

        Args:
            symbols: The files' top-level rows, each with its children.
            include_graph: The include graph the PROPAGATED_FROM edges follow, or None
                for a graph that holds none.
        """
        rows = list(symbols)
        with self._lock:
            self.populate_actions_from_symbols(rows)
            self.populate_state_vars(rows)
            self.rewire(self.state_var_names_by_protocol(), include_graph)
            dropped = self.dropped_writes
            logger.info(
                "Requirement graph wired: %d actions, %d state variables, %d pairs of "
                "a writer and a variable; %d writes to no state variable, "
                "%d in no action",
                len(self.actions),
                len(self.state_vars),
                len(self.write_sites),
                dropped[NOT_STATE],
                dropped[OUTSIDE_ACTION],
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
        ``compute_coverage()`` in ``rfc_annotations.py`` so the two surfaces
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
                write_sites={pair: list(at) for pair, at in self.write_sites.items()},
                dropped_writes=self.dropped_writes,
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

    def get_requirement_counts_for_action(self, action_name: str) -> Dict[str, int]:
        """Return counts by kind for requirements constraining *action_name*."""
        with self._lock:
            counts: Dict[str, int] = defaultdict(int)
            for req in self.get_requirements_for_action(action_name):
                counts[req.kind] += 1
            return dict(counts)

    def state_var_names_by_protocol(self) -> Dict[str, Set[str]]:
        """Return each protocol's state variables' qualified names."""
        with self._lock:
            names: Dict[str, Set[str]] = {}
            for node in self.state_vars.values():
                names.setdefault(node.protocol, set()).add(node.qualified_name)
            return names
