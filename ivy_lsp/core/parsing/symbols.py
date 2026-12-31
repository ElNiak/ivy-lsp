"""Symbol representations and lookup structures for Ivy source analysis.

Provides the core data types used throughout the LSP server to represent
parsed Ivy symbols, their hierarchical scopes, and inter-file include
relationships.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
)

from lsprotocol.types import SymbolKind

if TYPE_CHECKING:
    from ivy_lsp.core.semantic.method_calls import Receiver

# The ``decl_keyword`` words of a state variable's declaration: a ``relation``,
# ``function`` or ``individual`` with no ``=`` body (one with a body holds
# ``derived``), a ``var`` at declaration level, or a ``parameter``, whose ``=`` is
# only its default.
STATE_VARIABLE_KEYWORDS = frozenset(
    {"relation", "function", "individual", "var", "parameter"}
)

# The ``decl_keyword`` words of an action's declaring row, as written.
ACTION_KEYWORDS = frozenset({"action", "import action", "export action"})

# The word of a ``var`` inside an action or monitor body, which declares nothing in
# the model. No reading makes a row for one today.
LOCAL_VAR_KEYWORD = "local var"

# Every word a row's ``decl_keyword`` may hold: the keyword its declaration is
# written with. One closed set, so that no reading invents a word. An action's
# declaring row holds ``action``, ``import action`` or ``export action`` as written;
# an ``export`` or ``import`` statement's own row holds ``export`` or ``import``; a
# ``relation`` or ``function`` written with an ``=`` body holds ``derived``; the
# action Ivy's parser generates for a monitor's body holds its monitor's word.
# A struct's field holds ``field``, since its line holds no keyword
# (Ivy 1.7, which the engine parses, has no ``field`` declaration); the type row of
# a ``variant V of B`` holds ``variant``.
DECL_KEYWORDS = (
    STATE_VARIABLE_KEYWORDS
    | ACTION_KEYWORDS
    | {
        LOCAL_VAR_KEYWORD,
        "derived",
        "definition",
        "export",
        "import",
        "include",
        "type",
        "object",
        "module",
        "isolate",
        "instance",
        "alias",
        "before",
        "after",
        "around",
        "implement",
        "property",
        "axiom",
        "conjecture",
        "invariant",
        "theorem",
        "schema",
        "interpret",
        "attribute",
        "destructor",
        "constructor",
        "native",
        "field",
        "variant",
    }
)

# The ``decl_keyword`` words of a statement row: a row that names a declaration
# made elsewhere (``import X``, ``export X``, ``implement X``, ``before X``,
# ``after X``, ``around X``). Every other row is a declaration row, one that
# declares its own name (``export action`` and ``import action`` included). When
# a label has both kinds of row, the declaration row is the one to show.
STATEMENT_KEYWORDS = frozenset(
    {"import", "export", "implement", "before", "after", "around"}
)

# The ``decl_keyword`` words of a monitor's or an ``implement``'s rows: the block's
# own row, named by the action it attaches to, and the synthetic row Ivy's parser
# makes of its body.
MONITOR_KEYWORDS = frozenset({"before", "after", "around", "implement"})


@dataclass
class IvySymbol:
    """A single symbol extracted from an Ivy source file.

    Attributes:
        name: The symbol's identifier (e.g., ``"cid"``, ``"send"``).
        kind: LSP symbol kind (Class, Function, Variable, etc.).
        range: 0-based ``(start_line, start_col, end_line, end_col)`` span.
        children: Nested symbols (e.g., fields inside an object).
        detail: Optional human-readable signature or type string.
        file_path: Optional originating file path.
        synthetic: Whether Ivy's parser invented this row's name (a generated
            name: a monitor's or an ``implement``'s body, an unlabelled formula,
            definition, interpretation or native block).
        decl_keyword: The keyword the declaration is written with, a word of
            ``DECL_KEYWORDS`` (a struct field's row, written with none, holds
            ``field``). Every reading sets it on the rows it makes; it is None
            only on a row built by hand.
        expansion: Whether an ``instance`` or ``instantiate`` statement copied this
            declaration from a module (``v1.set``). Only Ivy's parser gives such
            rows, and it marks one of every kind, an object in the module and what
            a copied module copies included. A name with brackets is not marked: a
            member of ``vector[t]``, which no such statement asks for, and the
            action made of a monitor's body (``v1.set[after2]``).
    """

    name: str
    kind: SymbolKind
    range: Tuple[int, int, int, int]
    children: List[IvySymbol] = field(default_factory=list)
    detail: Optional[str] = None
    file_path: Optional[str] = None
    synthetic: bool = False
    decl_keyword: Optional[str] = None
    expansion: bool = False

    def set_file(self, path: str) -> None:
        """Name *path* as the file of this row and of every row under it.

        Args:
            path: The file, in the form the rows' next reader takes: relative
                to the protocol directory in a stored index, absolute in memory.
        """
        stack = [self]
        while stack:
            row = stack.pop()
            row.file_path = path
            stack.extend(row.children)

    def to_dict(self) -> dict:
        """Serialize to a plain dictionary for cross-process transfer."""
        return {
            "name": self.name,
            "kind": int(self.kind),
            "range": list(self.range),
            "children": [c.to_dict() for c in self.children],
            "detail": self.detail,
            "file_path": self.file_path,
            "synthetic": self.synthetic,
            "decl_keyword": self.decl_keyword,
            "expansion": self.expansion,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "IvySymbol":
        """Deserialize from a plain dictionary.

        Raises:
            KeyError: When the dictionary, or a child's, lacks ``synthetic``,
                ``decl_keyword`` or ``expansion``: a row written before one of the
                fields existed is refused, never defaulted.
        """
        return cls(
            name=d["name"],
            kind=SymbolKind(d["kind"]),
            range=tuple(d["range"]),
            children=[cls.from_dict(c) for c in d.get("children", [])],
            detail=d.get("detail"),
            file_path=d.get("file_path"),
            synthetic=d["synthetic"],
            decl_keyword=d["decl_keyword"],
            expansion=d["expansion"],
        )


def is_state_variable(row: IvySymbol) -> bool:
    """Whether *row* declares a state variable.

    Args:
        row: Any tier's row.

    Returns:
        True when its keyword is one of ``STATE_VARIABLE_KEYWORDS``; a row with no
        keyword declares none.
    """
    return row.decl_keyword in STATE_VARIABLE_KEYWORDS


def is_action(row: IvySymbol) -> bool:
    """Whether *row* declares an action.

    Args:
        row: Any tier's row.

    Returns:
        True when its keyword is one of ``ACTION_KEYWORDS``. A monitor's or an
        ``implement`` block's rows, and an ``export`` or ``import`` statement's own
        row, declare none.
    """
    return row.decl_keyword in ACTION_KEYWORDS


def iter_qualified_rows(rows: List[IvySymbol]) -> Iterator[Tuple[str, IvySymbol]]:
    """Walk *rows* and their children, each with its qualified name.

    A child's qualified name is its parent's qualified name, a dot and its own
    name; a top-level row's is its name. Rows come parent first, in list order.

    Args:
        rows: The rows of one file, as an extraction tier gives them.

    Returns:
        An iterator of ``(qualified name, row)`` for every row.
    """

    def walk(syms: List[IvySymbol], prefix: str) -> Iterator[Tuple[str, IvySymbol]]:
        for sym in syms:
            qname = f"{prefix}.{sym.name}" if prefix else sym.name
            yield qname, sym
            yield from walk(sym.children, qname)

    return walk(rows, "")


@dataclass
class SymbolReference:
    """A call from one symbol's body to another symbol."""

    source_name: str  # Qualified name of the containing symbol
    # The referenced symbol's name as Ivy resolves it; with ``receiver`` set, the
    # name as written (``s.append``), its first part a formal or a local.
    target_name: str
    kind: Literal["call"]
    line: int  # 0-based line number
    col: int = 0
    file_path: Optional[str] = None
    # The 0-based line of the calling action's row; None for a call in a monitor
    # or an ``implement``, which is a call by the action it attaches to.
    source_line: Optional[int] = None
    # How the receiver's sort is known when the call is a method call through a
    # formal or a local (``s.append(c)``), whose ``target_name`` is then the name
    # as written; None for every other call.
    receiver: Optional[Receiver] = None


class SymbolTable:
    """Indexed collection of ``IvySymbol`` instances with fast lookup.

    Supports lookup by plain name, qualified dotted path (walking the
    ``children`` hierarchy), file path, and enumeration of all symbols.
    """

    def __init__(self) -> None:
        """Initialize empty name, file, and flat symbol indices."""
        self._by_name: Dict[str, List[IvySymbol]] = defaultdict(list)
        self._by_file: Dict[str, List[IvySymbol]] = defaultdict(list)
        self._all: List[IvySymbol] = []

    def add_symbol(self, sym: IvySymbol) -> None:
        """Register *sym* in all internal indices."""
        self._by_name[sym.name].append(sym)
        if sym.file_path is not None:
            self._by_file[sym.file_path].append(sym)
        self._all.append(sym)

    def lookup(self, name: str) -> List[IvySymbol]:
        """Return all top-level symbols whose name matches *name*."""
        return list(self._by_name.get(name, []))

    def lookup_qualified(self, qualified_name: str) -> List[IvySymbol]:
        """Walk the ``children`` hierarchy along a dotted path.

        For ``"frame.ack.range"``, first find all top-level symbols named
        ``"frame"``, then look for ``"ack"`` among each one's children,
        then ``"range"`` among *those* children.  Returns the matching
        leaf symbols.
        """
        if not qualified_name:
            return []

        parts = qualified_name.split(".")
        candidates: List[IvySymbol] = self.lookup(parts[0])

        for part in parts[1:]:
            next_candidates: List[IvySymbol] = []
            for sym in candidates:
                for child in sym.children:
                    if child.name == part:
                        next_candidates.append(child)
            candidates = next_candidates
            if not candidates:
                return []

        return candidates

    def lookup_unqualified(self, name: str) -> List[IvySymbol]:
        """Search children recursively for a plain name match.

        Falls back to walking the entire symbol tree when ``lookup()``
        (which only checks top-level names) returns nothing.
        """
        direct = self.lookup(name)
        if direct:
            return direct
        results: List[IvySymbol] = []
        seen: Set[int] = set()

        def _search(symbols: List[IvySymbol]) -> None:
            for sym in symbols:
                for child in sym.children:
                    if child.name == name and id(child) not in seen:
                        seen.add(id(child))
                        results.append(child)
                    _search([child])

        _search(self._all)
        return results

    def all_symbols(self) -> List[IvySymbol]:
        """Return every registered symbol."""
        return list(self._all)

    def symbols_in_file(self, path: str) -> List[IvySymbol]:
        """Return symbols whose ``file_path`` equals *path*."""
        return list(self._by_file.get(path, []))

    def remove_file(self, filepath: str) -> int:
        """Remove all symbols originating from *filepath* in place.

        Returns the number of symbols removed.
        """
        old = self._by_file.pop(filepath, [])
        if not old:
            return 0
        old_set = set(id(s) for s in old)
        for sym in old:
            name_list = self._by_name.get(sym.name)
            if name_list is not None:
                self._by_name[sym.name] = [s for s in name_list if id(s) not in old_set]
                if not self._by_name[sym.name]:
                    del self._by_name[sym.name]
        self._all = [s for s in self._all if id(s) not in old_set]
        return len(old)


class IncludeGraph:
    """Directed graph of Ivy ``include`` relationships between files.

    Tracks both forward (``includes``) and reverse (``included_by``)
    edges and supports cycle-safe transitive traversal.

    Readers walk the per-file sets with no lock, so no writer ever changes a
    set a reader may hold: it puts a new set in its place, and a walk meets
    the old set or the new one. The writers hold a lock of their own, which
    no reader takes and no writer holds while calling outside this class, so
    two writers on one file never lose each other's edge. A file whose set
    empties has no entry, as in a graph built fresh.
    """

    def __init__(self) -> None:
        """Initialize empty forward and reverse include mappings."""
        self._includes: Dict[str, Set[str]] = {}
        self._included_by: Dict[str, Set[str]] = {}
        self._write_lock = threading.Lock()

    @staticmethod
    def _replace_set(
        table: Dict[str, Set[str]], key: str, member: str, *, present: bool
    ) -> None:
        """Put a new set under *key*, with *member* added or discarded.

        The set a reader may hold is never changed. A set already as wanted
        stays in place, and a set that would be empty takes its key with it.
        Called only with the writers' lock held.

        Args:
            table: The forward or the reverse mapping.
            key: The file whose set changes.
            member: The file added to that set or discarded from it.
            present: True to add *member*, False to discard it.
        """
        old = table.get(key)
        if present:
            if old is None or member not in old:
                table[key] = (old or set()) | {member}
            return
        if old is None or member not in old:
            return
        kept = old - {member}
        if kept:
            table[key] = kept
        else:
            table.pop(key, None)

    def add_edge(self, from_file: str, to_file: str) -> None:
        """Record that *from_file* includes *to_file*."""
        with self._write_lock:
            self._replace_set(self._includes, from_file, to_file, present=True)
            self._replace_set(self._included_by, to_file, from_file, present=True)

    def replace_includes(self, from_file: str, to_files: Iterable[str]) -> None:
        """Make *from_file*'s outgoing edges exactly *to_files*.

        A live re-index names here every file the file's text now includes.
        Each set a reader may be walking is replaced by a new set object and
        never changed in place, so a walk meets the old set or the new one,
        and an edge kept on both sides is never missing from either.

        Args:
            from_file: The including file.
            to_files: The files its includes now resolve to.
        """
        new = set(to_files)
        with self._write_lock:
            old = self._includes.get(from_file, set())
            for target in old - new:
                self._replace_set(self._included_by, target, from_file, present=False)
            for target in new - old:
                self._replace_set(self._included_by, target, from_file, present=True)
            if new:
                self._includes[from_file] = new
            else:
                # A file that includes nothing has no entry, as in a fresh graph.
                self._includes.pop(from_file, None)

    def remove_file(self, f: str) -> None:
        """Drop every edge from or to *f*, a file gone from disk.

        A gone file includes nothing, and an include of it resolves to nothing
        until it is back, so neither side keeps an edge.
        """
        with self._write_lock:
            for target in self._includes.pop(f, set()):
                self._replace_set(self._included_by, target, f, present=False)
            for source in self._included_by.pop(f, set()):
                self._replace_set(self._includes, source, f, present=False)

    def get_included_by(self, f: str) -> Set[str]:
        """Files that directly include *f*."""
        return set(self._included_by.get(f, set()))

    def _bfs_transitive(self, start: str, edge_map: Dict[str, Set[str]]) -> Set[str]:
        """Cycle-safe BFS reachability from *start* through *edge_map*."""
        visited: Set[str] = {start}
        queue: deque[str] = deque(edge_map.get(start, set()))
        result: Set[str] = set()

        while queue:
            current = queue.popleft()
            if current in visited:
                continue
            visited.add(current)
            result.add(current)
            for neighbor in edge_map.get(current, set()):
                if neighbor not in visited:
                    queue.append(neighbor)

        return result

    def get_transitive_includes(self, f: str) -> Set[str]:
        """All files transitively included by *f*, with cycle safety."""
        return self._bfs_transitive(f, self._includes)

    def get_transitive_included_by(self, f: str) -> Set[str]:
        """All files that transitively include *f*, with cycle safety."""
        return self._bfs_transitive(f, self._included_by)

    # -- Serialization -----------------------------------------------------

    def to_edges(self) -> Dict[str, List[str]]:
        """Serialize forward edges as {from_file: sorted([to_files])}."""
        return {k: sorted(v) for k, v in self._includes.items()}

    @classmethod
    def from_edges(cls, data: Dict[str, List[str]]) -> "IncludeGraph":
        """Reconstruct from serialized edge dict."""
        graph = cls()
        for from_file, to_files in data.items():
            for to_file in to_files:
                graph.add_edge(from_file, to_file)
        return graph


def is_monitor_symbol(detail: str) -> bool:
    """Check if a symbol detail indicates a monitor (before/after/around).

    The check is case-insensitive and strips leading/trailing whitespace
    to match how the fallback scanner emits detail strings.
    """
    d = detail.strip().lower()
    return d.startswith("before ") or d.startswith("after ") or d.startswith("around ")
