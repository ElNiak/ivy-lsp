"""Scope management mixin for WorkspaceIndexer.

Extracts requirement graph wiring, test scope computation, incremental
re-indexing, and scope-aware symbol queries.  All methods operate on
``self`` which is a
:class:`~ivy_lsp.core.indexer.workspace_indexer.WorkspaceIndexer` instance at
runtime.
"""

from __future__ import annotations

import enum
import hashlib
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from ivy_lsp.core.analysis.light_mode_extractor import extract_exports_imports_light
from ivy_lsp.core.analysis.mirror import Mirror, MirrorId, MirrorRole
from ivy_lsp.core.analysis.requirement_extractor import (
    extract_exports_imports_full,
    extract_requirements,
)
from ivy_lsp.core.analysis.test_scope import (
    TestScope,
    detect_test_role,
    is_placed_as_test,
    scope_kind,
)
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.observability.core import timed_calls
from ivy_lsp.infra.utils.linked_folders import Links, linked_folder_of

if TYPE_CHECKING:
    from ivy_lsp.core.indexer._protocols import WorkspaceIndexerHost

    _ScopeManagerBase = WorkspaceIndexerHost
else:
    _ScopeManagerBase = object

logger = get_logger(__name__)


def content_hash(text: str) -> str:
    """Return the hash the index records for a file's text.

    Args:
        text: A file's text, from disk or from an editor buffer.

    Returns:
        A hex digest. Two texts are the same content when theirs are equal.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def real_protocol_directories(workspace_root: str) -> List[str]:
    """Return a workspace's protocol directories, each symlink-resolved.

    Args:
        workspace_root: The workspace root.

    Returns:
        One real path per directory under ``protocol-testing/``.
    """
    # Lazy: core.workspace.context imports the indexer's analysis modules.
    from ivy_lsp.core.workspace.context import protocol_directories

    return [os.path.realpath(d) for d in protocol_directories(workspace_root)]


def protocol_root(
    workspace_root: str, filepath: str, real_protocol_dirs: List[str]
) -> str:
    """Return the protocol directory that holds *filepath*.

    A file under no protocol directory is held by the workspace root, which
    covers a workspace that is itself one protocol directory.

    Args:
        workspace_root: The workspace root.
        filepath: A file path; a relative one is held by the workspace root.
        real_protocol_dirs: The workspace's protocol directories, each
            symlink-resolved.

    Returns:
        The real path of the directory that holds the file.
    """
    from ivy_lsp.core.semantic.rfc_annotations import owning_protocol_dir

    root = owning_protocol_dir(filepath, real_protocol_dirs)
    if root is None:
        root = os.path.realpath(workspace_root)
    return root


def protocol_of_file(
    workspace_root: str,
    filepath: str,
    real_protocol_dirs: List[str],
    links: Links,
) -> str:
    """Return the protocol *filepath* belongs to.

    The protocol is the directory directly under ``protocol-testing/`` that
    holds the file, so a system model under ``apt/apt_protocols/`` belongs to
    apt; a file under no protocol directory belongs to the workspace root's
    own name (:func:`protocol_root`). A directory that is a link gives the
    link's name, not that of the folder it leads to.

    Args:
        workspace_root: The workspace root.
        filepath: A file path.
        real_protocol_dirs: The workspace's protocol directories, each
            symlink-resolved.
        links: What :func:`~ivy_lsp.infra.utils.linked_folders.linked_protocol_folders`
            lists for the root.

    Returns:
        The protocol's name.
    """
    root = protocol_root(workspace_root, filepath, real_protocol_dirs)
    linked = linked_folder_of(root, workspace_root, links)
    return os.path.basename(root if linked is None else linked[1])


def path_below_protocol_root(
    workspace_root: str, filepath: str, real_protocol_dirs: List[str]
) -> str:
    """Return *filepath* relative to the protocol directory that holds it.

    A file under no protocol directory is read relative to the workspace
    root, which covers a workspace that is itself one protocol directory.

    Args:
        workspace_root: The workspace root.
        filepath: An absolute file path.
        real_protocol_dirs: The workspace's protocol directories, each
            symlink-resolved.

    Returns:
        The relative path test placement is read on.
    """
    root = protocol_root(workspace_root, filepath, real_protocol_dirs)
    return os.path.relpath(os.path.realpath(filepath), root)


def placed_as_test_in_workspace(
    workspace_root: str,
    filepath: str,
    *,
    real_protocol_dirs: Optional[List[str]] = None,
) -> bool:
    """Return whether *filepath* is placed and named as a test in a workspace.

    Placement (:func:`is_placed_as_test`) is read on the path below the
    protocol directory that holds the file, or below the workspace root for a
    file under no protocol directory. The file need not exist or be indexed.
    This is the one placement read: the scope manager asks it, and so does a
    process that has no indexer.

    Args:
        workspace_root: The workspace root.
        filepath: The file to ask about.
        real_protocol_dirs: What :func:`real_protocol_directories` returned,
            for a caller asking about many files in one pass; listed afresh
            when omitted.

    Returns:
        True when the file's path is placed as a test.
    """
    if real_protocol_dirs is None:
        real_protocol_dirs = real_protocol_directories(workspace_root)
    return is_placed_as_test(
        path_below_protocol_root(
            workspace_root, os.path.abspath(filepath), real_protocol_dirs
        )
    )


@dataclass(frozen=True)
class ReindexPass:
    """What one re-index pass did.

    Attributes:
        superseded: True when a newer event of the same file stopped the pass.
        written: The files whose rows the pass replaced, in the order written.
        unchanged: True when the pass wrote the event's own file and the
            content it read is the content the index had last read from the
            file, so the files that include it saw nothing new.
    """

    superseded: bool
    written: Tuple[str, ...] = ()
    unchanged: bool = False


@dataclass(frozen=True)
class OpenCheck:
    """Whether an open may publish from what the index already holds.

    Attributes:
        parse: The cached parse to publish from, or None when the open must
            re-index and analyse the file.
        failed: The first condition that did not hold; empty when all hold.
    """

    parse: Optional[Any]
    failed: str = ""


class _FileOutcome(enum.Enum):
    """What a re-index pass did with one file."""

    WRITTEN = "written"
    #: Written, from the content the index had last read from the file.
    WRITTEN_UNCHANGED = "written unchanged"
    #: The index already holds a later read of the file; it was left alone.
    KEPT = "kept"
    #: A newer event of the pass's own file exists; the pass stops here.
    SUPERSEDED = "superseded"


class ScopeManagerMixin(_ScopeManagerBase):
    """Requirement graph wiring, test scope computation, and incremental re-indexing."""

    # ------------------------------------------------------------------
    # Include extraction
    # ------------------------------------------------------------------

    def _extract_includes(self, source: str) -> List[str]:
        """Return bare include names from ``include <name>`` directives."""
        return re.findall(r"^include\s+(\w+)", source, re.MULTILINE)

    # ------------------------------------------------------------------
    # Incremental re-indexing
    # ------------------------------------------------------------------

    def _get_compiler_manager(self) -> Optional[Any]:
        """Return the compiler manager from the analysis pipeline, if available."""
        pipeline = self._analysis_pipeline
        if pipeline is not None:
            mgr = getattr(pipeline, "_compiler_manager", None)
            return mgr
        return None

    def next_reindex_generation(self, filepath: str) -> int:
        """Start a new re-index generation for *filepath*.

        From this call on, every pass still holding an older generation of
        the same file is superseded: it stops at its next file and writes
        nothing more, not even the parse it has in flight.

        Args:
            filepath: The file an open or a save named.

        Returns:
            The generation to hand to the re-index routines.
        """
        abs_path = os.path.abspath(filepath)
        with self._reindex_lock:
            generation = self._reindex_generations.get(abs_path, 0) + 1
            self._reindex_generations[abs_path] = generation
            return generation

    def is_current_generation(self, filepath: str, generation: int) -> bool:
        """Return whether *generation* is still the newest started for *filepath*."""
        abs_path = os.path.abspath(filepath)
        with self._reindex_lock:
            return self._reindex_generations.get(abs_path) == generation

    def matches_indexed_content(self, filepath: str, text: str) -> bool:
        """Return whether *text* is the content *filepath* was last re-indexed from.

        Args:
            filepath: The file to ask about.
            text: A candidate text, from disk or from an editor buffer.

        Returns:
            False when the texts differ, and also for a file no re-index pass
            has written since the last full rebuild, whose indexed content is
            not on record.
        """
        abs_path = os.path.abspath(filepath)
        with self._reindex_lock:
            recorded = self._indexed_content_hash.get(abs_path)
        return recorded is not None and recorded == content_hash(text)

    def indexed_parse(self, filepath: str, text: str) -> Optional[Any]:
        """Return the cached parse of *filepath* when *text* is what it was made from.

        Lets a caller compute diagnostics for *text* without parsing it again.

        Args:
            filepath: The file to ask about.
            text: The text the caller holds, from disk or from an editor buffer.

        Returns:
            The parser's result for the content the file was last re-indexed
            from, or None when *text* is not that content or no parse of it is
            cached.
        """
        abs_path = os.path.abspath(filepath)
        if not self.matches_indexed_content(abs_path, text):
            return None
        cached = self._cache.get(abs_path)
        return None if cached is None else cached.parse_result

    def reindex_clock(self) -> int:
        """Return the reading the index's clock shows now.

        The clock advances each time a re-index pass reads a file. A caller
        that notes the reading before it analyses a file can later ask
        :meth:`check_unchanged_open` whether anything the analysis depended on
        was re-indexed since.
        """
        with self._reindex_lock:
            return self._read_clock

    def check_unchanged_open(
        self, filepath: str, text: str, analysed_at: Optional[int]
    ) -> OpenCheck:
        """Decide whether an open of *filepath* may publish without parsing.

        It may when four conditions hold: the file is indexed with a parse in
        the cache; its disk content is the content it was indexed from; the
        buffer is the disk content; and neither the file nor anything it
        includes was re-indexed after its last analysis. Changed content is
        told by hash, never by modification time. The check parses nothing.

        Args:
            filepath: The file being opened.
            text: The buffer text the open arrived with.
            analysed_at: The clock reading (:meth:`reindex_clock`) noted before
                the file's last analysis, or None when none is on record.

        Returns:
            The cached parse when every condition holds; otherwise the first
            condition that failed.
        """
        abs_path = os.path.abspath(filepath)
        cached = self._cache.get(abs_path)
        with self._reindex_lock:
            recorded = self._indexed_content_hash.get(abs_path)
        if cached is None or cached.parse_result is None or recorded is None:
            return OpenCheck(None, "not indexed")

        on_disk = self._read_for_index(abs_path)
        if on_disk is None or content_hash(on_disk) != recorded:
            return OpenCheck(None, "disk changed")
        if text != on_disk:
            return OpenCheck(None, "buffer differs from disk")
        if analysed_at is None:
            return OpenCheck(None, "not analysed")

        closure = {abs_path} | self._include_graph.get_transitive_includes(abs_path)
        with self._reindex_lock:
            reindexed = any(self._indexed_read.get(f, 0) > analysed_at for f in closure)
        if reindexed:
            return OpenCheck(None, "re-indexed since its analysis")
        return OpenCheck(cached.parse_result)

    def reindex_own_file(self, filepath: str, generation: int) -> ReindexPass:
        """Re-index the file an event named, and nothing that includes it.

        Invalidates the compile cache of the file and of the files that include
        it directly, re-indexes the file, then wires the requirement graph and
        recomputes the test scopes, so the index is whole for this file when
        the call returns. :meth:`reindex_includers` does the rest. An indirect
        includer keeps its compile record, which the manager serves only while
        no file of its include closure has changed.

        Unless it reads the content the index last read from the file, the call
        also takes the file's direct includers out of the file cache. It does so
        too when another pass has already written a later read of the file, whose
        content it does not compare. Each of them then has no cached parse until
        it is next written, by :meth:`reindex_includers` as a rule; its symbol
        and requirement rows stay. In that time :meth:`indexed_parse` and
        :meth:`check_unchanged_open` have no parse of it to give: the language
        server leaves its open document out when it publishes includers again,
        and an open of it takes the full path. A listing that reads only cached
        files passes it by. An includer pass that stops before it reaches the
        file leaves the entry absent, so the caller owes another.

        Args:
            filepath: The file the event named.
            generation: The generation :meth:`next_reindex_generation` gave
                the event.

        Returns:
            What the pass did. A superseded pass wrote nothing.

        Raises:
            TimeoutError: The parser lock stayed busy for the whole wait. The
                file's previous rows are still in place.
        """
        abs_path = os.path.abspath(filepath)
        if not self.is_current_generation(abs_path, generation):
            return ReindexPass(superseded=True)

        # Invalidate the compiler cache of the file and its direct includers
        compiler_mgr = self._get_compiler_manager()
        if compiler_mgr is not None:
            compiler_mgr.invalidate_dependents(abs_path, self._include_graph)

        outcome = self._reindex_one(abs_path, abs_path, generation)
        if outcome is _FileOutcome.SUPERSEDED:
            return ReindexPass(superseded=True)
        if outcome is not _FileOutcome.WRITTEN_UNCHANGED:
            # Not for unchanged content: unless an earlier pass is still owed,
            # the language server skips the includer pass of such a file, and
            # that pass is what fills these again.
            self._cache.invalidate_dependents(abs_path, self._include_graph)
            self._requirement_graph.invalidate_file(abs_path)

        self._wire_requirement_graph()
        self._compute_test_scopes(dirty_files={abs_path})
        unchanged = outcome is _FileOutcome.WRITTEN_UNCHANGED
        written = (abs_path,) if outcome is _FileOutcome.WRITTEN or unchanged else ()
        return ReindexPass(superseded=False, written=written, unchanged=unchanged)

    def reindex_includers(self, filepath: str, generation: int) -> ReindexPass:
        """Re-index every file that includes *filepath*, directly or not.

        The files are taken breadth-first from *filepath*. The pass stops
        between two files once a newer event of *filepath* exists. A pass that
        wrote at least one file wires the requirement graph and recomputes the
        test scopes before it returns or raises, unless it was superseded, in
        which case the newer event's pass does so.

        Args:
            filepath: The file the event named. It is not re-indexed here.
            generation: The generation :meth:`next_reindex_generation` gave
                the event.

        Returns:
            What the pass did, with the includers it wrote.

        Raises:
            TimeoutError: The parser lock stayed busy for the whole wait. The
                file that lost it, and every file after it, keep their
                previous rows.
        """
        abs_path = os.path.abspath(filepath)
        return self._reindex_listed(
            abs_path, self._transitive_includers(abs_path), generation
        )

    def reindex_named(
        self, filepath: str, paths: Sequence[str], generation: int
    ) -> ReindexPass:
        """Re-index the files *paths* names and the files that include them.

        The includer pass of a file the include graph cannot walk from: a file
        that has just arrived, which the files including it by name had no
        edge to when they were last read, or a file now gone, whose edges went
        with it. The named files come first, then, breadth-first, the files
        that include them; their compile results go before. The pass is
        :meth:`reindex_includers`' otherwise.

        Args:
            filepath: The file the event named. It is not re-indexed here.
            paths: The files that include *filepath* directly.
            generation: The generation :meth:`next_reindex_generation` gave
                the event.

        Returns:
            What the pass did, with the files it wrote.

        Raises:
            TimeoutError: The parser lock stayed busy for the whole wait.
        """
        abs_path = os.path.abspath(filepath)
        named = [f for f in (os.path.abspath(p) for p in paths) if f != abs_path]
        files = list(dict.fromkeys(named))
        for f in named:
            files.extend(g for g in self._transitive_includers(f) if g not in files)
        files = [f for f in files if f != abs_path]
        compiler_mgr = self._get_compiler_manager()
        if compiler_mgr is not None:
            for f in files:
                compiler_mgr.invalidate(f)
        return self._reindex_listed(abs_path, files, generation)

    def includers_by_name(self, filepath: str) -> List[str]:
        """Return the workspace files whose include of a module resolves to *filepath*.

        Read from each workspace file's text on disk, not from the include
        graph, which holds no edge into a file that did not exist when its
        includers were read. It reads every workspace file, so it runs only
        when a file arrives, and again until a pass over what it found has
        completed.

        Args:
            filepath: A workspace file.

        Returns:
            The including files, sorted.
        """
        abs_path = os.path.abspath(filepath)
        name = os.path.splitext(os.path.basename(abs_path))[0]
        found: List[str] = []
        for f in self._resolver.find_all_ivy_files():
            if f == abs_path:
                continue
            source = self._read_source(f)
            if source is None or name not in self._extract_includes(source):
                continue
            resolved = self._resolver.resolve(name, f)
            if resolved is not None and os.path.realpath(resolved) == os.path.realpath(
                abs_path
            ):
                found.append(f)
        return sorted(found)

    def _reindex_listed(
        self, abs_path: str, files: Sequence[str], generation: int
    ) -> ReindexPass:
        """Re-index *files* in order, as a pass of *abs_path*'s event.

        The pass stops between two files once a newer event of *abs_path*
        exists. A pass that wrote at least one file wires the requirement
        graph and recomputes the test scopes before it returns or raises,
        unless it was superseded, in which case the newer event's pass does
        so.
        """
        written: List[str] = []
        superseded = False
        try:
            for f in files:
                outcome = self._reindex_one(f, abs_path, generation)
                if outcome is _FileOutcome.SUPERSEDED:
                    superseded = True
                    break
                if outcome in (_FileOutcome.WRITTEN, _FileOutcome.WRITTEN_UNCHANGED):
                    written.append(f)
        finally:
            if written and not superseded:
                self._wire_requirement_graph()
                self._compute_test_scopes(dirty_files={abs_path, *files})
        return ReindexPass(superseded=superseded, written=tuple(written))

    def reindex_file_with_dependents(
        self, filepath: str, generation: int
    ) -> ReindexPass:
        """Re-index a file and all files that transitively depend on it.

        The file's own step, then its includers' step, as one pass.

        Args:
            filepath: The file the event named.
            generation: The generation :meth:`next_reindex_generation` gave
                the event.

        Returns:
            What the pass did, with every file it wrote.

        Raises:
            TimeoutError: The parser lock stayed busy for the whole wait.
        """
        own = self.reindex_own_file(filepath, generation)
        if own.superseded:
            return own
        rest = self.reindex_includers(filepath, generation)
        return ReindexPass(
            superseded=rest.superseded, written=own.written + rest.written
        )

    def _transitive_includers(self, abs_path: str) -> List[str]:
        """Return every file that includes *abs_path*, nearest first.

        Breadth-first over the include graph, each level in sorted order, so
        a pass visits the same files in the same order every time.
        """
        ordered: List[str] = []
        seen = {abs_path}
        queue = [abs_path]
        while queue:
            current = queue.pop(0)
            for dep in sorted(self._include_graph.get_included_by(current)):
                if dep not in seen:
                    seen.add(dep)
                    ordered.append(dep)
                    queue.append(dep)
        return ordered

    def _reindex_one(
        self, filepath: str, event_file: str, generation: int
    ) -> _FileOutcome:
        """Re-index one file of a pass, unless the pass may no longer write it.

        The file is parsed before any of its rows is touched, so a parse that
        loses the parser lock leaves the previous rows in place. Two things
        are checked in the same step as the write. One is that *generation* is
        still the newest for *event_file*. The other is that the index does
        not already hold a later read of this file: another file's pass can
        re-index the same file, and of two parses the one that read the disk
        later is the one to keep, whichever is written first. Reading the file
        and taking its place in that order are one step for the same reason.
        The write also puts the content read on record as what the index last
        read from the file, after comparing it with the record it replaces.

        Args:
            filepath: The file to re-index.
            event_file: The file whose event started the pass.
            generation: That event's generation.

        Returns:
            What happened to the file.

        Raises:
            TimeoutError: The parser lock stayed busy for the whole wait.
        """
        with self._reindex_lock:
            if self._reindex_generations.get(event_file) != generation:
                return _FileOutcome.SUPERSEDED
            self._read_clock += 1
            reading = self._read_clock
            source = self._read_for_index(filepath)

        parsed = None if source is None else self._parse_for_index(filepath, source)

        with self._reindex_lock:
            if self._reindex_generations.get(event_file) != generation:
                return _FileOutcome.SUPERSEDED
            if self._indexed_read.get(filepath, 0) > reading:
                return _FileOutcome.KEPT
            self._write_parsed_file(filepath, parsed)
            self._indexed_read[filepath] = reading
            if parsed is None:
                self._indexed_content_hash.pop(filepath, None)
                self._last_read_hash.pop(filepath, None)
                return _FileOutcome.WRITTEN
            self._indexed_content_hash[filepath] = parsed.content_hash
            last_read = self._last_read_hash.get(filepath)
            self._last_read_hash[filepath] = parsed.content_hash
        if last_read == parsed.content_hash:
            return _FileOutcome.WRITTEN_UNCHANGED
        return _FileOutcome.WRITTEN

    def _remove_file_symbols(self, filepath: str) -> None:
        """Remove all symbols from *filepath* from the symbol table."""
        with self._table_lock:
            self._symbol_table.remove_file(filepath)

    # ------------------------------------------------------------------
    # Scope-aware queries
    # ------------------------------------------------------------------

    def get_endpoint_mirrors_for_file(self, filepath: str) -> List[str]:
        """Return sorted endpoint mirror test files whose scope includes *filepath*.

        An endpoint mirror test is a test entry point or a verification
        harness whose transitive include closure contains *filepath*.
        """
        abs_path = os.path.abspath(filepath)
        return sorted(self._requirement_graph.get_tests_for_file(abs_path))

    def get_scope_files_for_file(self, filepath: str) -> set:
        """Return the union of all include closures that contain *filepath*.

        For shared modules, this returns the full set of files visible from
        any endpoint mirror test that includes this file.  For test entry
        points, returns the test's own include closure.
        """
        abs_path = os.path.abspath(filepath)
        mirrors = self._requirement_graph.get_tests_for_file(abs_path)
        if not mirrors:
            # Orphan file -- fall back to forward-only scope.
            result = {abs_path}
            result |= self._include_graph.get_transitive_includes(abs_path)
            return result

        scope_files: set = set()
        for test_file in mirrors:
            scope = self._requirement_graph.get_test_scope(test_file)
            if scope is not None:
                scope_files |= scope.include_closure
        return scope_files

    def get_symbols_in_scope(self, filepath: str) -> List[IvySymbol]:
        """Return symbols visible from *filepath*'s endpoint mirror scope.

        Uses the mirror-scope-aware algorithm:
        1. Find all endpoint mirror tests whose scope includes *filepath*.
        2. Union their include closures.
        3. Return symbols from all files in the union, file by file in sorted
           path order, so every process walks them in the same order.

        Falls back to forward-only traversal for orphan files (not in any
        test scope).  Results are cached per filepath and invalidated when
        ``_compute_test_scopes`` runs.
        """
        abs_path = os.path.abspath(filepath)

        # Check cache first
        cached = self._mirror_scope_cache.get(abs_path)
        if cached is not None:
            return list(cached)

        scope_files = self.get_scope_files_for_file(abs_path)

        symbols: List[IvySymbol] = []
        for f in sorted(scope_files):
            symbols.extend(self._symbol_table.symbols_in_file(f))

        # Cache the result
        self._mirror_scope_cache[abs_path] = symbols
        return list(symbols)

    # ------------------------------------------------------------------
    # Requirement graph
    # ------------------------------------------------------------------

    def _extract_file_requirements(
        self, filepath: str, result: Any, source: str
    ) -> bool:
        """Extract requirements from a single file and put them in the graph.

        The file's new rows replace its old ones in one hold of the graph's
        lock. A failed extraction leaves the old rows in place.

        Returns:
            Whether the new rows replaced the old.
        """
        try:
            ast = result.ast if (result.success and result.ast is not None) else None
            reqs, writes = extract_requirements(source, filepath, ast=ast)
            self._requirement_graph.add_file_requirements(filepath, reqs, writes)
        except Exception:
            logger.warning(
                "Requirement extraction failed for %s", filepath, exc_info=True
            )
            return False
        return True

    def _extract_file_exports_imports(
        self, filepath: str, result: Any, source: str
    ) -> None:
        """Extract export/import declarations and store in the index."""
        try:
            if result.success and result.ast is not None:
                info = extract_exports_imports_full(result.ast, filepath, source)
            else:
                info = extract_exports_imports_light(source, filepath)
            with self._exports_lock:
                self._file_export_imports[filepath] = info
        except Exception:
            logger.warning(
                "Export/import extraction failed for %s",
                filepath,
                exc_info=True,
            )

    @timed_calls("wire_requirement_graph", phase="graph", channel="index")
    def _wire_requirement_graph(self) -> None:
        """Wire requirement graph: populate nodes, then rebuild the wiring edges.

        Both are done in one hold of the graph's lock (``wire_symbols``), so a
        reader never sees the edges cleared.
        """
        self._requirement_graph.wire_symbols(
            self._symbol_table.all_symbols(), self._include_graph
        )

    def _load_requirement_manifests(self) -> None:
        """Load RFC requirement manifests from the workspace and add to the graph."""
        from ivy_lsp.core.semantic.rfc_annotations import (
            find_manifests,
            load_requirement_manifest,
        )

        for path in find_manifests(
            self._workspace_root, exclude_paths=self._resolver.exclude_paths
        ):
            for req in load_requirement_manifest(path).values():
                self._requirement_graph.add_rfc_requirement(req)

    def _wire_coverage_edges(self) -> None:
        """Wire COVERS edges from requirement RFC tags to RFC requirements."""
        self._requirement_graph.wire_coverage_edges()

    def holds_export_row(self, filepath: str) -> bool:
        """Return whether the index holds an export/import row for *filepath*.

        A row with no exports counts: the question is whether the index has
        read the file's declarations, not what they are.

        Args:
            filepath: The file to ask about.

        Returns:
            True when the file has a row.
        """
        abs_path = os.path.abspath(filepath)
        with self._exports_lock:
            return abs_path in self._file_export_imports

    def is_file_placed_as_test(
        self, filepath: str, *, real_protocol_dirs: Optional[List[str]] = None
    ) -> bool:
        """Return whether *filepath* is placed and named as a test.

        Read by :func:`placed_as_test_in_workspace` in this indexer's
        workspace.

        Args:
            filepath: The file to ask about.
            real_protocol_dirs: What :func:`real_protocol_directories` returned,
                for a caller asking about many files in one pass; listed afresh
                when omitted.

        Returns:
            True when the file's path is placed as a test.
        """
        return placed_as_test_in_workspace(
            self._workspace_root, filepath, real_protocol_dirs=real_protocol_dirs
        )

    def _compute_test_scopes(self, dirty_files: Optional[set] = None) -> None:
        """Make the registered test scopes and mirrors exactly what the rows give.

        Every file with an export/import row is judged by ``scope_kind``: a
        file placed as a test whose include closure has exports is a test
        entry point, and an unplaced file with export lines of its own is a
        verification harness. Placement is read on the file's path relative
        to its protocol directory; a file under no protocol directory is read
        relative to the workspace root. Each scope also gets a mirror.

        The scopes this recompute produced are all that stay registered: a
        test gone from the rows, or no longer a test entry point or a
        verification harness, loses its scope, and a file its test's includes
        no longer reach in the include graph no longer maps to that test. The
        scopes are built first and swapped in one hold of the requirement
        graph's lock, then the mirrors in one hold of the registry's, so a
        reader never sees either half replaced. Recomputes run one at a time,
        from reading the rows to both swaps, so the last to swap is the last
        to have read.

        Args:
            dirty_files: If provided, only the mirror-scope cache entries of
                the files a changed scope touches are cleared: the files of
                every test whose scope came, went or changed, old and new, and
                of the dirty files' tests. If None, the whole cache is cleared
                (full rebuild).
        """
        graph = self._requirement_graph
        with self._scope_recompute_lock:
            real_protocol_dirs = real_protocol_directories(self._workspace_root)
            scopes: Dict[str, TestScope] = {}
            mirrors: List[Mirror] = []
            with self._exports_lock:
                export_rows = dict(self._file_export_imports)
            for filepath, info in export_rows.items():
                closure = {filepath}
                closure |= self._include_graph.get_transitive_includes(filepath)
                closure_rows = [export_rows[f] for f in closure if f in export_rows]
                placed = placed_as_test_in_workspace(
                    self._workspace_root,
                    filepath,
                    real_protocol_dirs=real_protocol_dirs,
                )
                kind = scope_kind(placed, info, closure_rows)
                if kind is None:
                    continue

                all_exports: list = []
                all_imports: list = []
                for f_info in closure_rows:
                    all_exports.extend(f_info.exports)
                    all_imports.extend(f_info.imports)

                frozen_closure = frozenset(closure)
                scope = TestScope(
                    test_file=filepath,
                    include_closure=frozen_closure,
                    exported_actions=frozenset(all_exports),
                    imported_actions=frozenset(all_imports),
                    tester_role=detect_test_role(frozen_closure),
                    kind=kind,
                )
                scopes[filepath] = scope
                tester_role = scope.tester_role
                try:
                    role = MirrorRole(tester_role)
                except ValueError:
                    role = MirrorRole.UNKNOWN
                mirror = Mirror(
                    id=MirrorId.from_test_file(filepath, protocol="unknown"),
                    entry_file=filepath,
                    include_closure=frozen_closure,
                    exported_actions=frozenset(all_exports),
                    imported_actions=frozenset(all_imports),
                    role=role,
                )
                mirrors.append(mirror)

            def clear_mirror_scope_cache(old: Dict[str, TestScope]) -> None:
                """Clear the cache entries the swap made stale, in its hold."""
                if dirty_files is None:
                    self._mirror_scope_cache.clear()
                    return
                affected_files: set = set()
                for test_file in old.keys() | scopes.keys():
                    before, after = old.get(test_file), scopes.get(test_file)
                    if before == after:
                        continue
                    for changed in (before, after):
                        if changed is not None:
                            affected_files |= changed.include_closure
                # The new map: a dirty file's symbols are in every scope that
                # holds it now.
                for df in dirty_files:
                    for tf in graph.get_tests_for_file(df):
                        affected_files |= scopes[tf].include_closure
                for f in affected_files:
                    self._mirror_scope_cache.pop(f, None)

            graph.replace_test_scopes(scopes.values(), clear_mirror_scope_cache)
            self._mirror_registry.replace_all(mirrors)

        # Build partitioned staging if there are basename collisions.
        if self._resolver.collision_map:
            test_closures = {
                scope.test_file: scope.include_closure
                for _, scope in graph.iter_test_scopes()
            }
            self._resolver.build_partitioned_staging(test_closures)
