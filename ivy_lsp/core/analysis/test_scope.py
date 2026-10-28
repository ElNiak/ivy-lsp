"""Test scope model for per-test requirement scoping.

Provides data structures for export/import tracking, test scope
computation, and scoped requirement queries.
"""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import PurePath
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    get_args,
)

from ivy_lsp.core.analysis.requirement_graph import RequirementGraph, RequirementNode

#: What a test scope is the scope of: a test entry point, which is compiled as
#: a tester, or a verification harness, which is verified and never compiled
#: as a tester.
ScopeKind = Literal["entry_point", "harness"]


@dataclass(frozen=True)
class PlacementPattern:
    """Where a file must sit, and how it must be named, to be placed as a test.

    Attributes:
        folder_suffix: Some folder on the file's path ends with this.
        name_part: The file's name contains this.
    """

    folder_suffix: str
    name_part: str


#: The one test placement rule, read on a path below the protocol root.
TEST_PLACEMENT = PlacementPattern(folder_suffix="_tests", name_part="_test")


def is_placed_as_test(path_below_protocol_root: str) -> bool:
    """Return True when a file is placed and named as a test.

    Some folder on the path, the file name excluded, ends in
    ``TEST_PLACEMENT.folder_suffix``, and the file's name contains
    ``TEST_PLACEMENT.name_part``. Folder names are compared as written: a
    folder whose name ends in a space does not end in the suffix.

    Args:
        path_below_protocol_root: The file's path relative to its protocol
            root, so that folders at or above that root are not read.

    Returns:
        Whether the file is placed as a test.
    """
    parts = PurePath(path_below_protocol_root).parts
    if not parts or TEST_PLACEMENT.name_part not in parts[-1]:
        return False
    return any(folder.endswith(TEST_PLACEMENT.folder_suffix) for folder in parts[:-1])


def scope_kind(
    placed: bool,
    own_row: Optional[ExportImportInfo],
    closure_rows: Iterable[ExportImportInfo],
) -> Optional[ScopeKind]:
    """Decide whether a file has a test scope, and of which kind.

    The one identity rule: a file is a test entry point when it is placed as a
    test and some file its includes reach, itself included, has exports; it is
    a verification harness when it is not a test entry point but has export
    lines of its own. Both "is a test entry point" (kind ``"entry_point"``)
    and "has a test scope" (kind not None) are read from this result.

    Args:
        placed: What :func:`is_placed_as_test` says of the file.
        own_row: The file's own export/import row, or None when it has none.
        closure_rows: The rows of the files its includes reach, the file's
            own row included; files without a row are left out.

    Returns:
        ``"entry_point"``, ``"harness"``, or None when the file has no scope.
    """
    own_exports = own_row is not None and own_row.has_exports
    if placed and (own_exports or any(row.has_exports for row in closure_rows)):
        return "entry_point"
    if own_exports:
        return "harness"
    return None


@dataclass
class ExportImportInfo:
    """Export/import declarations extracted from a single Ivy file."""

    file: str
    exports: List[str] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    export_lines: Dict[str, int] = field(default_factory=dict)
    import_lines: Dict[str, int] = field(default_factory=dict)

    @property
    def has_exports(self) -> bool:
        """Return True if this file declares any exports."""
        return len(self.exports) > 0

    def to_dict(self) -> dict:
        """Serialize to a plain dictionary."""
        return {
            "file": self.file,
            "exports": list(self.exports),
            "imports": list(self.imports),
            "export_lines": dict(self.export_lines),
            "import_lines": dict(self.import_lines),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExportImportInfo":
        """Deserialize from a plain dictionary."""
        return cls(
            file=d["file"],
            exports=d.get("exports", []),
            imports=d.get("imports", []),
            export_lines=d.get("export_lines", {}),
            import_lines=d.get("import_lines", {}),
        )


@dataclass(frozen=True)
class TestScope:
    """Scope of a test entry point or a verification harness.

    Attributes:
        test_file: The entry point's or the harness's path.
        include_closure: The file and every file its includes reach.
        exported_actions: The exports of every file in the closure.
        imported_actions: The imports of every file in the closure.
        tester_role: The tester's own part, from the closure's behavior files.
        kind: Whether the file is a test entry point or a harness.
    """

    test_file: str
    include_closure: FrozenSet[str]
    exported_actions: FrozenSet[str]
    imported_actions: FrozenSet[str]
    tester_role: Literal["client", "server", "mim", "peer", "unknown"]
    kind: ScopeKind

    def is_action_exported(self, action_name: str) -> bool:
        """Return True if the action is in this scope's exports."""
        return action_name in self.exported_actions

    def is_file_in_scope(self, filepath: str) -> bool:
        """Return True if the file is in this scope's include closure."""
        return filepath in self.include_closure

    def to_dict(self) -> dict:
        """Serialize to a plain dictionary."""
        return {
            "test": os.path.basename(self.test_file).replace(".ivy", ""),
            "entry_file": self.test_file,
            "role": self.tester_role,
            "transitive_includes": sorted(self.include_closure),
            "exported_actions": sorted(self.exported_actions),
            "imported_actions": sorted(self.imported_actions),
            "file_count": len(self.include_closure),
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TestScope":
        """Deserialize from a plain dictionary.

        Args:
            d: A dictionary :meth:`to_dict` wrote.

        Returns:
            The scope it describes.

        Raises:
            KeyError: ``d`` has no ``entry_file`` or no ``kind``.
            ValueError: ``d``'s ``kind`` is not a scope kind.
        """
        kind = d["kind"]
        if kind not in get_args(ScopeKind):
            raise ValueError(f"unknown test scope kind: {kind!r}")
        return cls(
            test_file=d["entry_file"],
            include_closure=frozenset(d.get("transitive_includes", [])),
            exported_actions=frozenset(d.get("exported_actions", [])),
            imported_actions=frozenset(d.get("imported_actions", [])),
            tester_role=d.get("role", "unknown"),
            kind=kind,
        )


def detect_test_role(
    include_closure: FrozenSet[str],
) -> Literal["client", "server", "mim", "peer", "unknown"]:
    """Derive the tester's role from the closure's behavior files.

    The role is the tester's own part in the test, as the behavior file
    the test includes names it: a server test includes the client
    behavior, so its tester plays the client. "Role inversion" is the
    relation between the tester's part and the implementation's part;
    it is never applied to the behavior file's name.

    Only files with ``_behavior`` in the basename are role signals —
    entity files (``ivy_quic_mim.ivy``) and shim files are ignored.
    Each behavior file gives at most one signal, checked in this order:
    ``server_behavior`` names the server; else ``client_behavior`` or
    ``clients_behavior`` the client; else ``peer_behavior`` or
    ``speaker_behavior`` the peer; else ``mim_behavior`` or
    ``man_in_the_middle`` the man in the middle.

    When multiple role signals exist, MIM takes precedence over the
    other parts because real MIM tests legitimately include both MIM
    behavior and a client or server behavior file. Otherwise the role
    is the one part the signals name, or unknown when they name two or
    more different parts, or none.

    Args:
        include_closure: The test file and every file its includes reach.

    Returns:
        ``"mim"`` when any signal names the man in the middle; otherwise
        the one part the signals name; ``"unknown"`` when they name two
        or more different parts, or none.
    """
    signals: Set[str] = set()

    for f in include_closure:
        basename = os.path.basename(f).replace(".ivy", "")
        if "_behavior" not in basename:
            continue

        if "server_behavior" in basename:
            signals.add("server")
        elif "client_behavior" in basename or "clients_behavior" in basename:
            signals.add("client")
        elif "peer_behavior" in basename or "speaker_behavior" in basename:
            signals.add("peer")
        elif "mim_behavior" in basename or "man_in_the_middle" in basename:
            signals.add("mim")

    if "mim" in signals:
        return "mim"
    if signals == {"client"}:
        return "client"
    if signals == {"server"}:
        return "server"
    if signals == {"peer"}:
        return "peer"
    return "unknown"


class NctClassification(Enum):
    """NCT role classification for a requirement node."""

    ASSUMPTION = "ASSUMPTION"
    GUARANTEE = "GUARANTEE"
    TESTER_ONLY = "TESTER_ONLY"


class ActionClassification(Enum):
    """Direction classification for an action within a test scope."""

    GENERATED = "GENERATED"
    RECEIVED = "RECEIVED"
    INTERNAL = "INTERNAL"


def classify_requirement(req: RequirementNode) -> NctClassification:
    """Classify a requirement as assumption, guarantee, or tester-only.

    Priority:
    1. _generating in formula      -> TESTER_ONLY
    2. mixin_kind == "after"       -> GUARANTEE
    3. mixin_kind == "around"      -> GUARANTEE (conservative)
    4. kind in (ensure, assert)    -> GUARANTEE
    5. otherwise                   -> ASSUMPTION
    """
    if "_generating" in req.formula_text:
        return NctClassification.TESTER_ONLY
    if req.mixin_kind in ("after", "around"):
        return NctClassification.GUARANTEE
    if req.kind in ("ensure", "assert"):
        return NctClassification.GUARANTEE
    return NctClassification.ASSUMPTION


def classify_action_direction(
    action_name: str, scope: TestScope
) -> ActionClassification:
    """Classify an action as generated, received, or internal."""
    if action_name in scope.exported_actions:
        return ActionClassification.GENERATED
    if action_name in scope.imported_actions:
        return ActionClassification.RECEIVED
    return ActionClassification.INTERNAL


logger = logging.getLogger(__name__)


class ScopedRequirementModel(RequirementGraph):
    """RequirementGraph with per-test scoping layer.

    Inherits all RequirementGraph methods (unscoped) and adds
    scoped query methods that filter by test scope.
    """

    def __init__(self, workspace_root: Optional[str] = None) -> None:
        """Initialize with empty test scopes and caches.

        Args:
            workspace_root: The workspace whose protocols name the nodes
                (``RequirementGraph``).
        """
        super().__init__(workspace_root)
        self._test_scopes: Dict[str, TestScope] = {}
        self._file_to_tests: Dict[str, Set[str]] = defaultdict(set)
        self._active_test: Optional[str] = None
        self._scope_cache: Dict[Tuple[str, bool], list] = {}
        self._compilation_results: Dict[str, Any] = {}

    # -- Public accessors for test scopes / compilation results ----------

    def has_test_scope(self, test_file: str) -> bool:
        """Check if a test scope exists for the given file."""
        return test_file in self._test_scopes

    def get_test_scope(self, test_file: str) -> Optional[TestScope]:
        """Get the test scope for a file, or None."""
        return self._test_scopes.get(test_file)

    def list_test_files(self) -> List[str]:
        """Return a list of all test file paths with scopes."""
        return list(self._test_scopes.keys())

    def iter_test_scopes(self):
        """Iterate over (test_file, scope) pairs sorted by filename."""
        return sorted(self._test_scopes.items())

    def is_test_entry_point(self, filepath: str) -> bool:
        """Return True when *filepath* has a test scope of the entry-point kind.

        Args:
            filepath: The file's path, as its scope is registered.

        Returns:
            Whether the file is a test entry point.
        """
        scope = self._test_scopes.get(filepath)
        return scope is not None and scope.kind == "entry_point"

    def list_test_entry_points(self) -> List[str]:
        """Return the path of every test entry point, sorted.

        Returns:
            The test files whose scope has the entry-point kind; verification
            harnesses are left out.
        """
        with self._lock:
            return sorted(
                path
                for path, scope in self._test_scopes.items()
                if scope.kind == "entry_point"
            )

    def enclosing_scope_of_kind(
        self, filepath: str, kind: ScopeKind
    ) -> Optional[TestScope]:
        """Return a scope of *kind* whose include closure holds *filepath*.

        "Enclosing" means another file's scope: the file's own scope is never
        the answer. The active scope is preferred when it has that kind, is
        not the file's own, and its closure holds the file. Otherwise the
        answer is the first scope of that kind, by test file path, among the
        other scopes that hold the file.

        Args:
            filepath: The file, as it appears in include closures.
            kind: The kind of scope wanted.

        Returns:
            The enclosing scope, or None when no other file's scope of that
            kind holds the file.
        """
        with self._lock:
            active = self.get_active_scope()
            if (
                active is not None
                and active.kind == kind
                and active.test_file != filepath
                and filepath in active.include_closure
            ):
                return active
            for test_file in sorted(self.get_tests_for_file(filepath)):
                if test_file == filepath:
                    continue
                scope = self._test_scopes.get(test_file)
                if scope is not None and scope.kind == kind:
                    return scope
            return None

    def tester_target(self, filepath: str) -> Optional[str]:
        """Return the test entry point to compile as a tester for *filepath*.

        The file itself when it is a test entry point; otherwise the enclosing
        test entry point (:meth:`enclosing_scope_of_kind`). A verification
        harness is never the answer. Only the graph is read: a file the index
        holds no row for yet is the caller's to judge.

        Args:
            filepath: The file, as its scope and include closures name it.

        Returns:
            The entry point's path, or None when no test entry point is the
            file or encloses it, so nothing is compiled.
        """
        with self._lock:
            if self.is_test_entry_point(filepath):
                return filepath
            enclosing = self.enclosing_scope_of_kind(filepath, "entry_point")
            return None if enclosing is None else enclosing.test_file

    def check_target(self, filepath: str) -> Optional[str]:
        """Return the file to verify (``ivy_check``) for *filepath*.

        The file itself when it has a test scope, of either kind; otherwise
        the enclosing test entry point, else the enclosing verification
        harness (:meth:`enclosing_scope_of_kind`). Only the graph is read: a
        file the index holds no row for yet is the caller's to judge.

        Args:
            filepath: The file, as its scope and include closures name it.

        Returns:
            The path to check, or None when no scope is the file or encloses
            it.
        """
        with self._lock:
            if self.has_test_scope(filepath):
                return filepath
            enclosing = self.enclosing_scope_of_kind(filepath, "entry_point")
            if enclosing is None:
                enclosing = self.enclosing_scope_of_kind(filepath, "harness")
            return None if enclosing is None else enclosing.test_file

    def merge_from(self, other: "RequirementGraph") -> None:
        """Merge *other*, carrying its test-scope layer across too.

        The base implementation knows nothing about scopes, so merging with
        it alone would silently drop every test scope outside the first
        protocol -- the same class of loss this merge exists to prevent.

        Args:
            other: Graph to merge in. A plain ``RequirementGraph`` simply
                contributes no scopes.
        """
        super().merge_from(other)
        with self._lock:
            scopes = getattr(other, "_test_scopes", None)
            if scopes:
                self._test_scopes.update(scopes)
            for test_file, files in getattr(other, "_file_to_tests", {}).items():
                self._file_to_tests[test_file].update(files)
            results = getattr(other, "_compilation_results", None)
            if results:
                self._compilation_results.update(results)
            self._scope_cache.clear()

    def get_compilation_result(self, test_file: str) -> Any:
        """Get the compilation result for a test file, or None."""
        return self._compilation_results.get(test_file)

    def set_compilation_result(self, test_file: str, result: Any) -> None:
        """Store a compilation result for a test file."""
        self._compilation_results[test_file] = result

    # -- Registration / mutation -------------------------------------------

    def register_test_scope(self, scope: TestScope) -> None:
        """Register a test scope and update file-to-test mappings."""
        with self._lock:
            self._test_scopes[scope.test_file] = scope
            for f in scope.include_closure:
                self._file_to_tests[f].add(scope.test_file)
            self._scope_cache.pop((scope.test_file, False), None)
            self._scope_cache.pop((scope.test_file, True), None)

    def replace_test_scopes(
        self,
        scopes: Iterable[TestScope],
        on_replaced: Optional[Callable[[Dict[str, TestScope]], None]] = None,
    ) -> None:
        """Make the registered test scopes exactly *scopes*.

        The new scope table and file-to-tests map are built before the lock is
        taken and swapped in one hold of it, so a reader meets the old scopes
        or the new ones, never a set half replaced. A test whose scope is gone
        or changed loses its cached scoped requirements in the same hold.

        Args:
            scopes: Every test scope the caller's recompute produced.
            on_replaced: Called inside the same hold with the scope table the
                swap replaced, for a caller that clears its own caches in that
                step.
        """
        table = {scope.test_file: scope for scope in scopes}
        file_to_tests: Dict[str, Set[str]] = defaultdict(set)
        for scope in table.values():
            for f in scope.include_closure:
                file_to_tests[f].add(scope.test_file)
        with self._lock:
            old = self._test_scopes
            for test_file, scope in old.items():
                if table.get(test_file) != scope:
                    self._scope_cache.pop((test_file, False), None)
                    self._scope_cache.pop((test_file, True), None)
            self._test_scopes = table
            self._file_to_tests = file_to_tests
            if on_replaced is not None:
                on_replaced(old)

    def remap_paths(self, base_dir: str) -> None:
        """Canonicalize all paths in scopes and graph nodes to absolute form.

        Called after loading an offline index so that relative/stale paths
        stored in the pickle are resolved against *base_dir*.
        """
        from ivy_lsp.infra.utils.path_normalize import PathResolver, remap_node_id

        resolver = PathResolver(base_dir)
        canon = resolver.canonicalize

        with self._lock:
            remapped: Dict[str, "TestScope"] = {}
            for path, scope in self._test_scopes.items():
                abs_path = canon(path)
                if abs_path != path:
                    scope = TestScope(
                        test_file=abs_path,
                        include_closure=frozenset(
                            canon(f) for f in scope.include_closure
                        ),
                        exported_actions=scope.exported_actions,
                        imported_actions=scope.imported_actions,
                        tester_role=scope.tester_role,
                        kind=scope.kind,
                    )
                remapped[abs_path] = scope
            self._test_scopes = remapped

            self._file_to_tests.clear()
            for test_file, scope in self._test_scopes.items():
                for f in scope.include_closure:
                    self._file_to_tests[f].add(test_file)
            self._scope_cache.clear()

            # Node IDs use the format "filepath:line"
            for collection_attr in ("requirements", "properties"):
                old_dict = getattr(self, collection_attr)
                patched: Dict[str, Any] = {}
                for _old_id, node in old_dict.items():
                    node.file = canon(node.file)
                    node.id = remap_node_id(node.id, canon)
                    patched[node.id] = node
                setattr(self, collection_attr, patched)

            for collection in (self.actions, self.state_vars):
                for node in collection.values():
                    if hasattr(node, "file") and node.file:
                        node.file = canon(node.file)

            self.edges = [
                (remap_node_id(src, canon), etype, remap_node_id(tgt, canon))
                for src, etype, tgt in self.edges
            ]
            self._edge_set = set(self.edges)
            self._rebuild_adjacency()

            self._version += 1

    def set_active_test(self, test_file: Optional[str]) -> None:
        """Set the active test file for scoped queries."""
        if test_file is None or test_file in self._test_scopes:
            self._active_test = test_file

    def get_active_scope(self) -> Optional[TestScope]:
        """Return the currently active test scope, or None."""
        if self._active_test is None:
            return None
        return self._test_scopes.get(self._active_test)

    _EMPTY_FROZENSET: FrozenSet[str] = frozenset()

    def get_tests_for_file(self, filepath: str) -> FrozenSet[str]:
        """Return test files whose scope includes the given file (read-only)."""
        result = self._file_to_tests.get(filepath)
        if result is None:
            return self._EMPTY_FROZENSET
        return frozenset(result)

    def get_scoped_requirements(
        self,
        test_file: str,
        include_imported: bool = False,
    ) -> List[RequirementNode]:
        """Return requirements filtered to a test's scope."""
        cache_key = (test_file, include_imported)
        with self._lock:
            cached = self._scope_cache.get(cache_key)
            if cached is not None:
                return cached
            scope = self._test_scopes.get(test_file)
            if scope is None:
                return []
            if include_imported:
                result = [
                    r
                    for r in self.requirements.values()
                    if r.file in scope.include_closure
                ]
            else:
                result = [
                    r
                    for r in self.requirements.values()
                    if r.file in scope.include_closure
                    and r.monitor_action in scope.exported_actions
                ]
            self._scope_cache[cache_key] = result
            return result

    def get_scoped_counts(self, test_file: str, action_name: str) -> Dict[str, int]:
        """Return requirement kind counts for an action within a test scope."""
        scope = self._test_scopes.get(test_file)
        if scope is None or action_name not in scope.exported_actions:
            return {}
        counts: Dict[str, int] = defaultdict(int)
        for req in self.get_scoped_requirements(test_file):
            if req.monitor_action == action_name:
                counts[req.kind] += 1
        return dict(counts)

    def get_scoped_nct_counts(
        self, test_file: str, action_name: str
    ) -> List[Dict[str, Any]]:
        """Get requirement counts with NCT classification for a scoped action.

        Returns a list of dicts with keys: kind, count, nct_tag.
        Uses per-requirement NCT classification via :func:`classify_requirement`
        so that individual requirements within the same action can have
        different NCT tags (e.g. a ``require`` in a ``before`` mixin is
        ASSUMPTION while an ``ensure`` is GUARANTEE).

        Only returns entries for exported or imported actions.
        Internal actions return [].

        The scope and the requirements are read under the graph's lock, so a
        writer's replace of a file's rows is met before or after, never midway.
        """
        with self._lock:
            scope = self._test_scopes.get(test_file)
            if scope is None:
                return []

            direction = classify_action_direction(action_name, scope)
            if direction == ActionClassification.INTERNAL:
                return []

            if direction == ActionClassification.RECEIVED:
                matching_requirements = [
                    req
                    for req in self.requirements.values()
                    if (
                        req.file in scope.include_closure
                        and req.monitor_action == action_name
                    )
                ]
            else:
                matching_requirements = [
                    req
                    for req in self.get_scoped_requirements(test_file)
                    if req.monitor_action == action_name
                ]

        if not matching_requirements:
            return []

        counts_by_nct: Dict[Tuple[str, str], int] = defaultdict(int)
        for req in matching_requirements:
            nct = classify_requirement(req)
            counts_by_nct[(req.kind, nct.value)] += 1

        return [
            {"kind": kind, "count": count, "nct_tag": nct_tag}
            for (kind, nct_tag), count in sorted(counts_by_nct.items())
        ]

    def add_requirement(self, node: RequirementNode) -> None:
        """Add a requirement and invalidate affected scope caches."""
        super().add_requirement(node)
        self._invalidate_scope_cache_for_file(node.file)

    def add_file_requirements(
        self,
        filepath: str,
        reqs: List[RequirementNode],
        writes: Optional[List[Tuple[str, str, int]]] = None,
    ) -> None:
        """Bulk-add file requirements and invalidate scope caches."""
        super().add_file_requirements(filepath, reqs, writes)
        self._invalidate_scope_cache_for_file(filepath)

    def invalidate_file(self, filepath: str) -> None:
        """Invalidate scope caches affected by changes to a file."""
        self._invalidate_scope_cache_for_file(filepath)

    def _invalidate_scope_cache_for_file(self, filepath: str) -> None:
        # Note: callers (add_requirement, add_file_requirements) already hold
        # self._lock (RLock), so this re-entrant acquisition is safe.
        with self._lock:
            for test_file in self._file_to_tests.get(filepath, set()):
                self._scope_cache.pop((test_file, False), None)
                self._scope_cache.pop((test_file, True), None)
